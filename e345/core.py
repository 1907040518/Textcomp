import csv, json, random
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import clip
from Coviar.transforms import get_compress_augmentation
from datasets.video3 import Video_dataset
from sklearn.model_selection import train_test_split

cv2.setNumThreads(0)


def prepare(d, out, cfg):
    base = Path('lists') / d
    def read(split):
        return (base / f'{split}_rgb_split_1.txt').read_text().splitlines()
    train, test = read('train'), read('val')
    labels = lambda rows: [int(x.split()[-1]) for x in rows]
    def split(rows, fraction):
        return train_test_split(rows, test_size=fraction, random_state=cfg['seed'],
                                stratify=labels(rows))
    if cfg.get('full_train'):
        splits = dict(fit=train,test=test)
    else:
        rest, cal = split(train, .10)
        fit, dev = split(rest, 1/9)
        splits = dict(fit=fit, dev=dev, cal=cal, test=test)
    ids = [x.split()[0] for x in train + test]
    assert len(set(ids)) == len(ids)
    root = Path(cfg[d]['root']).expanduser()
    for i in ids:
        if not (root / (i+'.mp4')).is_file():
            raise FileNotFoundError(i)
    for name, rows in splits.items():
        assert set(labels(rows)) == set(range(cfg[d]['classes']))
        (out / (name+'.txt')).write_text('\n'.join(rows)+'\n')
        print(name, len(rows))
    attrs = json.loads(Path(f'attributes/{d}_attributes.json').read_text())['attributes']
    attrs = {k.lower().replace(' ',''): v for k,v in attrs.items()}
    rows = list(csv.DictReader(next(base.glob('*labels.csv')).open()))
    prompts = []
    for i,row in enumerate(rows):
        assert int(row['id']) == i
        name = row['name']
        words = attrs[name.lower().replace(' ','')][:16]
        assert len(words) == 16
        prompts.append('a video of a person doing '+name+'. '+', '.join(words))
    assert len(prompts) == cfg[d]['classes']
    (out/'prompts.json').write_text(json.dumps(prompts,indent=2))


def data(d, out, cfg, part):
    training = part == 'fit'
    def transform(m):
        args = SimpleNamespace(data=SimpleNamespace(input_size=cfg['size'], modality=m))
        return get_compress_augmentation(training, args)
    transforms = {m:transform("residual" if m=="iframe" else m) for m in ('iframe','mv','residual')}
    return Video_dataset(str(Path(cfg[d]['root']).expanduser()), str(out/(part+'.txt')),
                         None, num_segments=cfg['segments'], modality='residual',
                         test_mode=not training, transform=transforms, accumulate=True,
                         indexed_aligned=True)


class Model(nn.Module):
    def __init__(self, cfg, out):
        super().__init__()
        m, _ = clip.load(str(Path(cfg['clip']).expanduser()), device='cpu', jit=False,
                         T=cfg['segments'], residual_layers_to_use=[0,1], mvs_layers_to_use=[0,1])
        with torch.no_grad():
            tokens = clip.tokenize(json.loads((out/'prompts.json').read_text()), truncate=True)
            m.cuda().eval()
            text = m.encode_text(tokens.cuda())[0].float()
            self.register_buffer('text', F.normalize(text))
            self.register_buffer('scale', m.logit_scale.detach().exp().clamp(max=100))
        self.enc = nn.ModuleList([m.visual, m.mvs_encoder, m.residual_encoder])
        state = m.visual.state_dict()
        for enc in self.enc[1:]:
            enc.load_state_dict({k:state[k.replace('transformer_blocks.', 'transformer.resblocks.')]
                                for k in enc.state_dict() if not k.startswith('conv_2to3')},strict=False)
        self.enc[2].conv_2to3.requires_grad_(False)
        h = text.shape[-1]
        self.pos = nn.Parameter(torch.randn(3,cfg['segments'],h)*.01)
        self.temporal = nn.ModuleList([nn.TransformerEncoderLayer(
            h,8,4*h,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
            for _ in range(3)])
        self.visual = nn.Linear(3*h,128)
        self.semantic = nn.Linear(h,128)
        self.router = nn.Sequential(nn.GELU(),nn.Linear(128,3))

    def features(self,x):
        z = []
        for i, (enc, temporal, frames) in enumerate(zip(self.enc,self.temporal,x)):
            v = enc(frames.flatten(0,1)).reshape(*frames.shape[:2],-1)
            z.append(F.normalize(temporal(v+self.pos[i]).float().mean(1)))
        return torch.stack(z,1)

    def fuse(self,v,s,cand=None):
        t = self.text if cand is None else self.text[cand]
        w = self.router(self.visual(v.flatten(1))[:,None]+self.semantic(t)).float().softmax(-1)
        if cand is not None:
            s = s.gather(1,cand[:,:,None].expand(-1,-1,3))
        return (s*w).sum(-1), w

    def forward(self,x):
        v = self.features(x)
        s = (v @ self.text.T).transpose(1,2).float()*self.scale
        b,w = self.fuse(v,s)
        return b,s,w,v
