import sys,os,re,zipfile
sys.path.insert(0,os.path.abspath(__file__+'/../../..'))
import numpy as np, os
from multiprocessing import Pool
from habitwatch import public,clips
S=os.path.expanduser('~/.cache/habit-watch-data/landmarks/'); D=os.path.expanduser('~/.cache/habit-watch-data/')
def secs(t):                                   # "00:36", "9" (seconds) or "5.4" = 5 min 40 s
    t=t.strip()
    if ':' in t: return public.seconds(t)
    if '.' in t: m,s=t.split('.'); return int(m)*60+int(s.ljust(2,'0'))
    return None
def times(txt):
    rows=[r.split(',') for r in txt.replace('\r','').split('\n')[1:] if r.count(',')>=2]
    nodots=all('.' not in r[0]+r[1] and ':' not in r[0]+r[1] for r in rows)
    out=[]
    for a,b,l in (r[:3] for r in rows):
        f=(lambda t: float(t)) if nodots else (lambda t: secs(t) if secs(t) is not None else 60*float(t))
        k=public.KINDS.get(l.strip().lower().replace('_',' '))
        if k: out.append((f(a),f(b),k))
    return out
def one(j):
    f,n,a,who,sid,seed=j
    x,zone,_=public.read(zipfile.ZipFile(f),n,a); sp=times(zipfile.ZipFile(f).read(a).decode('utf-8-sig','replace'))
    bad=[s for s in sp if s[1]<s[0] or s[1]>len(x)/12+15]
    return who,sid,len(x)/12,len(sp),bad,public.cut(x,zone,sp,np.random.default_rng(seed))
if __name__=='__main__':
    who={'a1':'P01','g2':'P04','h1':'P02','k2':'P03','k3':'P03'}; jobs=[]
    for f in ('bfrb-landmark-a1','bfrb-landmark-g2','bfrb-landmark-h1','bfrb-landmark-k2','bfrb-landmarks-k3'):
        ns=zipfile.ZipFile(S+f+'.zip').namelist()
        for n in ns:
            if n.endswith('features.csv'):
                sid=int(re.search(r'[sS](\d+)_f',n.split('/')[-1]).group(1))
                a=[k for k in ns if 'annot' in k and int(re.search(r'S(\d+)_',k).group(1))==sid][0]
                jobs.append((S+f+'.zip',n,a,who[f[-2:]],f'new_{f[-2:]}_S{sid}',1000+len(jobs)))
    R=[]
    with Pool(3) as p:
        for w,s,l,k,bad,c in p.imap(one,jobs):
            print(s,w,f'{l:.0f}s spans {k} odd {bad}',{q:sum(r[0]==q for r in c) for q in ('hair','scratch','work')}); R+=[(q,w,s,x,z) for q,x,z in c]
    np.savez_compressed(D+'new_landmarks.npz',kind=[r[0] for r in R],person=[r[1] for r in R],session=[r[2] for r in R],x=np.stack([r[3] for r in R])[:,:,:clips.SEEN].astype(np.float16),zones=np.stack([r[4] for r in R]))
    print('clips',len(R))
