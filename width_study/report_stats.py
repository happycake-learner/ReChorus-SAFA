"""Recalculate training effort and the lag-49 coefficient of the learned 100-point filter."""
from pathlib import Path
import csv
import json
import torch

here = Path(__file__).resolve().parent
results = here.parent / 'results'
summary = here / 'summary'
summary.mkdir(exist_ok=True)
runs = [json.loads(f.read_text(encoding='utf8')) for f in sorted((results/'runs').glob('*.json'))]
assert len(runs) == 105 and all(r['protocol']=='prefix-v1' for r in runs)
totals = dict(runs=len(runs), epochs=sum(r['epochs_run'] for r in runs),
              single_gpu_hours_including_validation=sum(r['total_train_sec'] for r in runs)/3600,
              epoch_training_hours=sum(sum(e['train_sec'] for e in r['history']) for r in runs)/3600)
print(totals)
(summary/'training_cost.json').write_text(json.dumps(totals, indent=2)+'\n',encoding='utf8')
rows = []
for ds in ['grocery','ml1m']:
    for seed in [2024,2025,2026]:
        state = torch.load(results/'checkpoints'/f'{ds}_SAFAPlus_s{seed}.pt', map_location='cpu', weights_only=True)
        for name in sorted(state):
            if not name.endswith('omega_logit'):
                continue
            block = name.removesuffix('omega_logit')
            grid = state[block+'u_grid'].double()
            cutoff = state[name].double().sigmoid()
            kappa = state[block+'log_kappa'].double().exp().clamp(1,40)
            mask = torch.sigmoid(kappa*(cutoff-grid))
            assert mask.numel()==51
            response = torch.fft.irfft(mask.flatten(),n=100)
            rows.append(dict(dataset=ds,seed=seed,layer=block.rstrip('.'),cutoff=cutoff.item(),
                             kappa=kappa.item(),h1=response[1].item(),h49=response[49].item()))
assert len(rows)==12
with (summary/'kernel_lag.csv').open('w',encoding='utf8',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('Low-pass impulse response at lag 49, before adding the mean:',
      min(r['h49'] for r in rows),max(r['h49'] for r in rows))
