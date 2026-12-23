"""Run after exports. Each GPU evaluates half the same ordered test subset."""
import csv, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .core import Model, data
from .analysis import write
import json


def main(out):
    r = int(os.environ['LOCAL_RANK'])
    repeats = int(os.getenv('TIMING_REPEATS','1'))
    assert repeats>=1
    if 'TIMING_CORES' in os.environ:
        cpu = int(os.environ['TIMING_CORES'].split(',')[r])
        if cpu not in os.sched_getaffinity(0):
            raise RuntimeError('Timing core outside CPU allocation')
        torch.set_num_threads(1)
        os.sched_setaffinity(0,{cpu})
    torch.cuda.set_device(r)
    cfg = json.loads((out/'config.json').read_text())
    m = Model(cfg,out).cuda().eval()
    m.load_state_dict(torch.load(out/('final.pt' if cfg.get('full_train') else 'best.pt'),map_location='cpu',weights_only=True))
    ds = data(out.name,out,cfg,'test')
    ids = np.random.default_rng(1024).permutation(len(ds))[:400][r::2]
    dl = DataLoader(Subset(ds,ids),batch_size=1,num_workers=4)
    rows = [] if cfg.get('full_train') else list(csv.DictReader((out/'E3.csv').open()))
    modes = [('B',None,None),('Bp',None,None)]
    modes.extend((row['method'],float(row['param']),float(row['threshold'] or 0))
                 for row in rows if row['method']!='fixed' or int(row['param'])<=20)

    groups = {}
    prefix = 'latency'
    if os.environ.get('SUITE')=='E5':
        prefix = 'sharing_latency'
        modes = [('B',None,None),('Bp',None,None)]
        for g in [1,2,4,8,16,32,cfg[out.name]['classes']]:
            with np.load(out/f'groups_{g}.npz') as a:
                groups[g] = torch.as_tensor(a['centers'][a['ids']],device='cuda',dtype=torch.float32)
            modes.append(('static',g,None))

    def forward(x,mode,param,t):
        v = m.features(x)
        s = (v @ m.text.T).transpose(1,2).float()*m.scale
        if mode=='static':
            return (s*groups[param]).sum(-1)
        if mode=='B':
            return m.fuse(v,s)[0]
        z = s.mean(-1)
        if mode=='Bp':
            return z
        if mode=='fixed':
            k = int(param)
        else:
            p = z.double().softmax(1)
            if mode=='entropy':
                k = 1 if -(p*p.clamp_min(1e-300).log()).sum().item()<t else 10
            else:
                threshold = param if mode=='top_p' else t
                k = 1+int((p.sort(descending=True).values.cumsum(1)<threshold).sum().item())
                k = min(k,z.shape[1] if mode=='APS' else 20)
        cand = z.argsort(descending=True,stable=True)[:,:k]
        b = m.fuse(v,s,cand)[0]
        return cand.gather(1,b.argmax(1,keepdim=True))

    samples = [[x.cuda() for x in batch[:3]] for batch in dl]
    result = []
    trials = []
    rng = np.random.default_rng(1024+r)
    for i in range(repeats):
        if repeats>1:
            rng.shuffle(modes)
        trials.extend((i+1,*row) for row in modes)
    with torch.no_grad(), torch.autocast('cuda',torch.bfloat16):
        for trial,mode,p,t in trials:
            for x in samples[:50]:
                forward(x,mode,p,t)
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for x in samples:
                t0 = time.perf_counter()
                forward(x,mode,p,t)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-t0)*1000)
            result.append(dict(trial=trial,method=mode,param=p,rank=r,p50_ms=np.median(times),
                               p95_ms=np.percentile(times,95),mean_ms=np.mean(times),
                               extra_MiB=(torch.cuda.max_memory_allocated()-baseline)/2**20))
            print(result[-1])
    if repeats>1:
        prefix='repeat_'+prefix
    write(out,f'{prefix}_{r}.csv',result)


if __name__=='__main__':
    main(Path(sys.argv[1]))
