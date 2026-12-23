import tempfile
from pathlib import Path
import numpy as np
from .analysis import analyze


def smoke():
    rng = np.random.default_rng(1024)
    for c in [51,101]:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for part in ['fit','dev','cal','test']:
                ids = np.array([f'{part}/{i}.mp4' for i in range(121)])
                y = np.arange(len(ids))%c
                (out/f'{part}.txt').write_text(''.join(f'{k[:-4]} 80 {l}\n' for k,l in zip(ids,y)))
                for r in range(2):
                    s = rng.normal(size=(len(y[r::2]),c,3))
                    w = rng.dirichlet([1,1,1],size=s.shape[:2])
                    np.savez(out/f'{part}_{r}.npz',ids=ids[r::2],labels=y[r::2],
                             B=(s*w).sum(-1),Bp=s.mean(-1),scores=s,weights=w)
            analyze(out)
            assert len((out/'E3.csv').read_text().splitlines())==25
            assert len((out/'E5.csv').read_text().splitlines())==9


if __name__=='__main__':
    smoke()
