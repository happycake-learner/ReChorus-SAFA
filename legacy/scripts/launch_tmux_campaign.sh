#!/usr/bin/env bash
set -euo pipefail

# Dynamically detect all currently idle GPUs (<10% util and <500 MiB memory used)
IDLE_GPUS=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits \
  | awk -F',' '$2 < 10 && $3 < 500 {gsub(/ /,"",$1); printf "%s%s", (n++?",":""), $1}')

if [ -z "$IDLE_GPUS" ]; then
  echo "ERROR: No idle GPUs detected!" >&2
  nvidia-smi
  exit 1
fi

DOUBLE_GPUS="${IDLE_GPUS},${IDLE_GPUS}"
FIRST_GPU=$(echo "$IDLE_GPUS" | cut -d',' -f1)
echo "DETECTED_IDLE_GPUS=${IDLE_GPUS} (double=${DOUBLE_GPUS}, diag_gpu=${FIRST_GPU})"

cat << EOF > ~/projects/safa-rechorus/run_tmux_campaign.sh
#!/usr/bin/env bash
set -euo pipefail
PY=~/miniforge3/envs/safa-rec/bin/python
ROOT=~/projects/safa-rechorus/ReChorus
cd "\$ROOT"
echo "=== CAMPAIGN START \$(date) | IDLE_GPUS=${IDLE_GPUS} ==="

echo "--- PHASE 1: ML_1M_Seq Main (3 seeds) + Ablations on GPUs ${IDLE_GPUS} ---"
\$PY scripts/run_parallel_gpus.py --gpus "${IDLE_GPUS}" --suites "ml1m_main,ml1m_ablation"

echo "--- PHASE 2: Grocery Main (3 seeds) + Ablations + Sensitivity on GPUs ${DOUBLE_GPUS} (2x/GPU) ---"
\$PY scripts/run_parallel_gpus.py --gpus "${DOUBLE_GPUS}" --suites "grocery_main,grocery_ablation,grocery_sens"

echo "--- PHASE 3: Mechanistic Diagnostics (Noise, Geometry, Internals, Subgroups) on GPU ${FIRST_GPU} ---"
CUDA_VISIBLE_DEVICES=${FIRST_GPU} \$PY scripts/run_diagnostics.py --dataset both --seed 2024

echo "=== CAMPAIGN COMPLETE \$(date) ==="
EOF
chmod +x ~/projects/safa-rechorus/run_tmux_campaign.sh

tmux kill-session -t safa_exp 2>/dev/null || true
tmux new-session -d -s safa_exp "bash ~/projects/safa-rechorus/run_tmux_campaign.sh 2>&1 | tee ~/projects/safa-rechorus/campaign.log"
sleep 8
tmux ls
cat ~/projects/safa-rechorus/campaign.log
echo "--- GPU CHECK ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
