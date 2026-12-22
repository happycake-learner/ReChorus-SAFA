"""Check every integer width and benchmark only the lowpass step, in isolation."""
import torch,sys,time,statistics,json,platform
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'src'))
from width_filter import kernel
torch.manual_seed(2024)
torch.set_num_threads(1)
def reference(x,k):
    z=torch.fft.rfft(x,n=50,dim=1,norm='ortho')
    z[:,k:]=0
    return torch.fft.irfft(z,n=50,dim=1,norm='ortho')[:,:x.shape[1]]
def bench(f):
    for _ in range(10): f()
    times=[]
    for _ in range(11):
        start=time.perf_counter()
        for j in range(20):f()
        times.append((time.perf_counter()-start)*50)
    return statistics.median(times)
info=dict(torch=str(torch.__version__),cpu=platform.processor(),threads=1,tests=[],ms=[])
with torch.inference_mode():
    for k in (5,7):
        K=kernel(50,k)
        errs=[]
        for n in range(1,51):
            x=torch.randn(8,n,64,dtype=torch.float64)
            y=K[:n,:n] @ x
            err=(reference(x,k)-y).abs().max().item()
            errs.append(err)
            assert err<1e-12
        info['tests'].append(dict(k=k,num_widths=50,max_error=max(errs)))
    for n in [16,32,50]:
        x=torch.randn(128,n,64)
        A=K.float()[:n,:n].contiguous()
        info['ms'].append(dict(width=n,fft50=bench(lambda:reference(x,7)),matrix=bench(lambda:A @ x)))
print(info)
(here/'kernel_test.json').write_text(json.dumps(info,indent=2),encoding='utf8')
