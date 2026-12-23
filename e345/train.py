import os, sys, time, math, json, random, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler, Subset
from .core import Model, data, prepare


def save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def main():
    d = sys.argv[1]
    r = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(r)
    dist.init_process_group('nccl',device_id=torch.device('cuda',r))
    world = dist.get_world_size()
    assert world in (2,6)
    replicas = world//2
    cfg = json.loads(Path('e345/config.json').read_text())
    out = Path(os.environ['RUN'])/d
    seed = cfg['seed']
    assert cfg['videos_per_rank'] % replicas == 0
    bs = cfg['videos_per_rank']//replicas
    workers = cfg['workers']//replicas
    views = cfg['views']
    epochs = cfg[d]['epochs']
    if r==0:
        out.mkdir(parents=True,exist_ok=True)
        prepare(d,out,cfg)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
    dist.barrier()
    torch.manual_seed(seed)
    model = Model(cfg,out).cuda()
    ddp = DDP(model,device_ids=[r])
    train = data(d,out,cfg,'fit')
    dev = data(d,out,cfg,'dev')
    sampler = DistributedSampler(train,num_replicas=2,rank=r//replicas,seed=seed)
    cpus = sorted(os.sched_getaffinity(0))
    def worker_init(i):
        # Restore each loader worker to a different CPU within our inherited allocation.
        os.sched_setaffinity(0,{cpus[(r*workers+i)%len(cpus)]})
    def loader(ds,batch,**kw):
        return DataLoader(ds,batch_size=batch,num_workers=workers,pin_memory=True,
                          prefetch_factor=2,worker_init_fn=worker_init,**kw)
    class Repeat:
        def __iter__(self):
            for idx in list(sampler)[r%replicas::replicas]:
                yield from [idx]*views
        def __len__(self):
            return len(range(r%replicas,len(sampler),replicas))*views
    train_dl = loader(train,views,sampler=Repeat())
    def batches():
        pending = []
        for item in train_dl:
            pending.append([x.cuda(non_blocking=True) for x in item[:4]])
            if len(pending)==bs:
                yield [torch.cat(col) for col in zip(*pending)]
                pending.clear()
        if pending:
            yield [torch.cat(col) for col in zip(*pending)]
    def shard(ds):
        return loader(Subset(ds,range(r,len(ds),world)),32)
    dev_dl = shard(dev)
    groups = [dict(params=[p for k,p in model.named_parameters()
                           if p.requires_grad and k.startswith('enc.')==backbone],lr=lr)
              for backbone,lr in [(True,cfg[d]['lr']),(False,cfg['head_lr'])]]
    opt = torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'],fused=True)
    steps = math.ceil(len(train_dl)/bs)
    warm = cfg['warmup']*steps
    def factor(i):
        if i<warm:
            return (i+1)/warm
        return .5*(1+math.cos(math.pi*(i-warm)/(epochs*steps-warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt,factor)
    best,start = -1.,0
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if (out/'last.pt').exists():
        ck = torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert ck['config']==cfg
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        best,start = ck['best'],ck['epoch']
        del ck
    def unpack(batch):
        return [t.cuda(non_blocking=True) for t in batch[:3]],batch[3].cuda(non_blocking=True)
    @torch.no_grad()
    def evaluate(dl,part=None):
        model.eval()
        counts = torch.zeros(2,device='cuda')
        rows = []
        for batch in dl:
            x,y = unpack(batch)
            with torch.autocast('cuda',torch.bfloat16):
                b,s,w,v = model(x)
            counts[0] += (b.argmax(1)==y).sum()
            counts[1] += len(y)
            if part:
                rows.append((batch[4],y.cpu(),b.cpu(),s.cpu(),w.cpu(),v.cpu()))
        dist.all_reduce(counts)
        if part:
            keys = ['ids','labels','B','scores','weights','features']
            arrays = {key:np.concatenate(col) for key,col in zip(keys,zip(*rows))}
            arrays['Bp'] = arrays['scores'].mean(-1)
            np.savez(out/f'{part}_{r}.npz',**arrays)
        return (counts[0]/counts[1]).item()
    metrics = out/'metrics.csv'
    if not r:
        if world==6:
            metrics = out/'metrics6.csv'
            (out/'ddp6.json').write_text(json.dumps(dict(start_epoch=start+1,
                devices=os.environ['CUDA_VISIBLE_DEVICES'], videos_per_rank=bs,
                workers=workers,views=views,revision=revision)))
        print('revision',revision,'params',sum(p.numel() for p in model.parameters()),
              'steps',steps,'per_gpu',bs,'views',views,'resume',start)
        if not start or not metrics.exists():
            metrics.write_text('epoch,loss,dev_top1,best,seconds,'+
                               ','.join(f'peak_GiB_{i}' for i in range(world))+'\n')
    for e in range(start,epochs):
        torch.manual_seed(seed+100*e+r)
        random.seed(seed+100*e+r)
        np.random.seed(seed+100*e+r)
        sampler.set_epoch(e)
        ddp.train()
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        totals = torch.zeros(2,device='cuda')
        for j,batch in enumerate(batches()):
            x,y = unpack(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                b = ddp(x)[0]
                loss = F.cross_entropy(b,y,label_smoothing=cfg['smoothing'])
            # Keep the same global tail batch even if local counts differ.
            if j+1==steps and replicas>1:
                tail = 2*len(sampler) - j*world*bs
                (loss*(world*len(y)/(tail*views))).backward()
            else:
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            totals[0] += loss.detach()*len(y)
            totals[1] += len(y)
            if j%5==0:
                print('rank',r,'epoch',e+1,'step',j+1,'loss',round(loss.item(),4),
                      'grad',round(norm.item(),3),'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2),
                      'elapsed',round(time.time()-t0,2))
            del x,y,b,loss
        dist.all_reduce(totals)
        acc = evaluate(dev_dl)
        peak = torch.zeros(world,device='cuda')
        peak[r] = torch.cuda.max_memory_allocated()/2**30
        dist.all_reduce(peak)
        if not r:
            if acc>best:
                best = acc
                save(model.state_dict(),out/'best.pt')
            save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                      epoch=e+1,best=best,config=cfg,revision=revision),out/'last.pt')
            row = [e+1,(totals[0]/totals[1]).item(),acc,best,time.time()-t0,*peak.tolist()]
            print('metrics',row)
            with metrics.open('a') as f:
                print(*row,sep=',',file=f)
        dist.barrier()
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
    if not r:
        (out/'world.txt').write_text(str(world))
        np.save(out/'text.npy',model.text.cpu().numpy())
    for part in ['fit','dev','cal','test']:
        ds = data(d,out,cfg,part)
        if part=='fit':
            ds.test_mode=True
            ds.transform=dev.transform
        print(part,evaluate(shard(ds),part))
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    main()
