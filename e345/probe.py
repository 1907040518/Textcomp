import os,json
from pathlib import Path
import torch, torch.distributed as dist
from .core import Model,data,prepare
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F

r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
dist.init_process_group('nccl')
assert dist.get_world_size()==2
cfg=json.loads(Path('e345/config.json').read_text())
out=Path(os.environ['RUN'])
if not r:
    for d in ['hmdb51','ucf101']:
        (out/d).mkdir(parents=True,exist_ok=True)
        prepare(d,out/d,cfg)
dist.barrier()
out=out/'hmdb51'
train=data('hmdb51',out,cfg,'fit')
batch=train[r]
print('sample',r,batch[-1], [i.shape for i in batch[:3]])
model=DDP(Model(cfg,out).cuda(),device_ids=[r])
opt=torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True)
for n in ([cfg["videos_per_rank"]*cfg["views"]] if os.getenv("FULL_BATCH") else [8,32,64,96,128,160,192,224,256]):
    torch.cuda.reset_peak_memory_stats()
    for j in range(2):
        opt.zero_grad(set_to_none=True)
        x=[a.cuda().unsqueeze(0).expand(n,-1,-1,-1,-1).contiguous() for a in batch[:3]]
        with torch.autocast('cuda',torch.bfloat16):
            z=model(x)[0]
            loss=F.cross_entropy(z,torch.full((n,),batch[3],device='cuda'),label_smoothing=.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        del x,z
    torch.cuda.synchronize()
    total=torch.cuda.get_device_properties(r).total_memory
    peak=torch.tensor(torch.cuda.max_memory_allocated()/total,device='cuda')
    dist.all_reduce(peak,op=dist.ReduceOp.MAX)
    print('rank',r,'batch',n,'loss',loss.item(),'peak GiB',torch.cuda.max_memory_allocated()/2**30,'fraction',peak.item())
    if peak.item()>=.82 or peak.item()*((n+32)/n)>.93:
        break
dist.destroy_process_group()
