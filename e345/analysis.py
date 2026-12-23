"""Offline E3-E5. Only fit is used for group centers and only cal for APS."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def read(out, part):
    shards = [np.load(out/f'{part}_{i}.npz') for i in range(2)]
    a = {k:np.concatenate([s[k] for s in shards]) for k in shards[0]}
    manifest = {x.split()[0]+'.mp4':int(x.split()[-1])
                for x in (out/f'{part}.txt').read_text().splitlines()}
    ids = ['/'.join(x.split('/')[-2:]) for x in a['ids']]
    assert len(ids)==len(set(ids))==len(manifest)
    assert all(manifest[k]==y for k,y in zip(ids,a['labels']))
    assert np.isfinite(a['B']).all() and np.isfinite(a['Bp']).all()
    np.testing.assert_allclose(a['weights'].sum(-1),1,atol=1e-5)
    np.testing.assert_allclose((a['weights']*a['scores']).sum(-1),a['B'],atol=1e-4)
    np.testing.assert_allclose(a['scores'].mean(-1),a['Bp'],atol=1e-4)
    return a


def write(out,name,rows):
    with (out/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rank(a):
    p = softmax(a['Bp'].astype('float64'),axis=1)
    order = np.argsort(-p,axis=1,kind='stable')
    mass = np.take_along_axis(p,order,1).cumsum(1)
    mass[:,-1] = 1.
    pos = (order==a['labels'][:,None]).argmax(1)
    return order,mass,pos,-(p*np.log(p.clip(1e-300))).sum(1)


def analyze(out):
    if (out/'config.json').is_file() and json.loads((out/'config.json').read_text()).get('full_train'):
        return full_analysis(out)
    fit,dev,cal,test = [read(out,s) for s in ['fit','dev','cal','test']]
    assert len(set.union(*(set(a['ids']) for a in (fit,dev,cal,test)))) == sum(
        len(a['ids']) for a in (fit,dev,cal,test))
    y = test['labels']
    b = test['B']
    n,c = b.shape
    def acc(z):
        top = np.argsort(-z,axis=1,kind='stable')[:,:5]
        return dict(top1=float((top[:,0]==y).mean()),top5=float((top==y[:,None]).any(1).mean()))
    write(out,'E4.csv',[dict(model=k,**acc(test[k])) for k in ['B','Bp']])
    order,mass,pos,h = rank(test)
    _,cm,cp,_ = rank(cal)
    aps = cm[np.arange(len(cp)),cp]
    rows = []
    sizes = {}
    def evaluate(name,param,k,threshold=''):
        k = np.broadcast_to(k,(n,))
        keep = np.arange(c)[None,:]<k[:,None]
        z = np.where(keep,np.take_along_axis(b,order,1),-np.inf)
        pick = order[np.arange(n),z.argmax(1)]
        sizes[f'{name}_{param}'] = k
        rows.append(dict(method=name,param=param,threshold=threshold,coverage=(pos<k).mean(),
                         mean_k=k.mean(),p95_k=np.percentile(k,95),max_k=k.max(),
                         top1=(pick==y).mean(),misses=(pos>=k).sum()))
    for k in [1,2,3,5,10,15,20,c]:
        evaluate('fixed',k,k)
    assert abs(rows[-1]['top1']-acc(b)['top1'])<1e-10 or (b==b.max(1,keepdims=True)).sum()>n
    for p in [.70,.80,.90,.95,.99]:
        evaluate('top_p',p,np.clip(1+(mass<p).sum(1),1,20))
    for q in [.25,.5,.75]:
        t = np.quantile(rank(dev)[3],q)
        evaluate('entropy',q,np.where(h<t,1,10),t)
    for eps in [.1,.05,.02,.01]:
        i = int(np.ceil((len(aps)+1)*(1-eps)))
        t = np.sort(aps)[i-1] if i<=len(aps) else 1.
        k = np.minimum(c,1+(mass<t).sum(1))
        evaluate('APS',eps,k,t)
        evaluate('APS_cap20',eps,k.clip(1,20),t)
    write(out,'E3.csv',rows)
    np.savez(out/'candidates.npz',ids=test['ids'],truth_rank=pos+1,**sizes)
    sharing(out,fit,test,acc,b,n,c)


def full_analysis(out):
    fit,test = [read(out,s) for s in ['fit','test']]
    assert not set(fit['ids']).intersection(test['ids'])
    y = test['labels']
    b = test['B']
    n,c = b.shape
    def acc(z):
        top = np.argsort(-z,axis=1,kind='stable')[:,:5]
        return dict(top1=float((top[:,0]==y).mean()),top5=float((top==y[:,None]).any(1).mean()))
    write(out,'E4.csv',[dict(model=k,**acc(test[k])) for k in ['B','Bp']])
    sharing(out,fit,test,acc,b,n,c)


def sharing(out,fit,test,acc,b,n,c):
    w = fit['weights'].mean(0,dtype=np.float64)
    np.save(out/'W.npy',w)
    sv = np.linalg.svd(w-w.mean(0),compute_uv=False)
    energy = sv**2 / max((sv**2).sum(),1e-30)
    (out/'svd.json').write_text(json.dumps(dict(singular=sv.tolist(),energy=energy.tolist(),
        effective_rank=float(np.exp(-np.sum(energy*np.log(energy.clip(1e-30))))) if sv[0]>0 else 0)))
    rows = [dict(group='dynamic',silhouette='',variance='',**acc(b))]
    for g in [1,2,4,8,16,32,c]:
        if g==c:
            ids = np.arange(c)
            centers = w
        else:
            km = KMeans(n_clusters=g,n_init=20,random_state=1024).fit(w)
            ids,centers = km.labels_,km.cluster_centers_
        approx = centers[ids]
        sil = silhouette_score(w,ids) if 1<len(set(ids))<c else ''
        z = (test['scores']*approx).sum(-1)
        rows.append(dict(group=g,silhouette=sil,variance=((w-approx)**2).sum(1).mean(),**acc(z)))
        np.savez(out/f'groups_{g}.npz',ids=ids,centers=centers)
    write(out,'E5.csv',rows)
    print('Verified sharing',out,n,c)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
