"""Tests the hair model through the app's own code on people it has not seen."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
import numpy as np, torch
from multiprocessing import Pool
from habitwatch import train,net,clips,public
FOLDS=[('P01','t1','t5','t9'),('P02','t2','t6','t10'),('P03','t3','t7','t11'),('P04','t4','t8','t12')]
def one(f):
    torch.set_num_threads(3); torch.manual_seed(f); out=('public-'+p for p in FOLDS[f]); out=set(out)
    m=train.hair_model(without=out)
    res=[]
    for k,p,s,v,z in (d for d in public.load() if d[1] in out):
        zone,nails=train.rules_fire('hair',z),train.rules_fire('nails',z)
        res.append((('photo ' if 'photo' in s else 'points ')+k,p,zone and not nails,'hair' in m.add_hair(({'hair'} if zone else set())|({'nails'} if nails else set()),m.hair_chance(v))))
    m.save(__import__('pathlib').Path(os.path.expanduser(f'~/.cache/habit-watch-data/fold{f}.npz')))
    return res
if __name__=='__main__':
    with Pool(4) as p: R=[r for q in p.map(one,range(4)) for r in q]
    K,P,Z,N=(np.array(c) for c in zip(*R))
    for k in sorted(set(K)): m=K==k; print(f'{k:16} n={m.sum():5} new app {np.mean([N[m&(P==p)].mean() for p in set(P[m])]):.1%}')
    m=np.char.endswith(K,'hair')&Z; print(f'pulls in the hair zone: {m.sum()}, cancelled by the model: {(~N[m]).mean():.1%}; per person',{str(p)[7:]:f'{(~N[m&(P==p)]).mean():.0%} of {(m&(P==p)).sum()}' for p in sorted(set(P[m]))})
    m=~np.char.endswith(K,'hair')&Z; print(f'harmless in the hair zone: {m.sum()}, cancelled by the model: {(~N[m]).mean():.1%}')
