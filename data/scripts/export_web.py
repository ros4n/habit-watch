"""Writes the hair model and the replay for web/, plus test answers:  .venv/bin/python data/scripts/export_web.py /tmp/  then
node tests/web_parity.mjs /tmp/golden.json"""
import sys,os,re,zipfile,json
ROOT=os.path.abspath(__file__+'/../../..'); sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,'data','scripts'))
import numpy as np
from habitwatch import public,clips,net,zones
import newlm
W=os.path.join(ROOT,'web',''); T=sys.argv[1].rstrip('/')+'/'
hair=net.Net.load(net.HAIR)
# model weights: one flat float32 file, order given in the json
order=['c1.weight','c1.bias','c2.weight','c2.bias','out.weight','out.bias']
np.concatenate([m[k].astype('<f4').ravel() for m in hair.members for k in order]).tofile(W+'models/hair.bin')
# replay
z=zipfile.ZipFile(newlm.S+'bfrb-landmark-g2.zip'); ns=z.namelist()
n=[n for n in ns if n.endswith('P04_S02_features.csv')][0]; a=[k for k in ns if 'annot' in k and int(re.search(r'S(\d+)_',k).group(1))==2][0]
x,zone,_=public.read(z,n,a); sp=newlm.times(z.read(a).decode('utf-8-sig','replace'))
s=int(444*12); e=s+int(35*12); v=x[s:e]
keep=[0,*range(1,43),64,*range(65,107),128,129]
fr=np.round(v[:,keep]*1000).astype(int).tolist()
lab=[{'hair':1,'scratch':2}.get(next((k for p,q,k in sp if p*12<=i<q*12),None),0) for i in range(s,e)]
json.dump({'fps':12,'frames':fr,'labels':lab},open(W+'models/replay.json','w'),separators=(',',':'))
print('replay',len(fr),'label runs',[(k,sum(1 for _ in g)) for k,g in __import__('itertools').groupby(lab)])
ch=[hair.hair_chance(v[i-24:i]) if i>=24 else None for i in range(1,len(v)+1)]
# golden cases for the browser port
rng=np.random.default_rng(0); d=np.load(public.PATH); pick=rng.choice(len(d['x']),60,replace=False)
X=np.zeros((60,24,clips.SIZE),np.float32); X[:,:,:clips.SEEN]=d['x'][pick]
faces=[]
for i in range(200):
    p=rng.normal(0,1,(478,2))
    th=np.linspace(0,2*np.pi,len(zones.OVAL),endpoint=False); u=rng.uniform(40,120); c=rng.uniform(150,450,2); r=rng.uniform(-.5,.5)
    R=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]]); put=lambda q:(R@np.array(q))*u+c
    p=p*3+c
    for k,t in zip(zones.OVAL,th): p[k]=put([.75*np.sin(t),.32-.97*np.cos(t)])
    for k,q in {33:(-.5,0),133:(-.2,0),263:(.5,0),362:(.2,0),105:(-.35,-.25),334:(.35,-.25),61:(-.25,.75),291:(.25,.75),13:(0,.72),14:(0,.78)}.items(): p[k]=put(q)
    f=zones.Face.from_points(p)
    hs=[]
    for _ in range(rng.integers(0,3)):
        aim=rng.uniform([-1.6,-2.2],[1.6,1.2]); h=np.array([put(aim+q) for q in rng.normal(0,.22,(21,2))])
        if rng.random()<.1: h[9]=h[0]+u*2.5
        hs.append(h)
    faces.append({'p':np.round(p,4).tolist(),'h':[np.round(h,4).tolist() for h in hs]})
    f=zones.Face.from_points(np.array(faces[-1]['p'])); hh=[np.array(h) for h in faces[-1]['h']]
    faces[-1].update(z=zones.hand_zones(f,hh),e=clips.encode(f,hh)[:130].astype(float).tolist())
json.dump({'x':X[:,:,:130].astype(float).round(6).tolist(),'chance':[hair.hair_chance(np.pad(np.round(q[:,:130].astype(float),6),((0,0),(0,13))).astype(np.float32)) for q in X],
           'replay':ch,'faces':faces},open(T+'golden.json','w'))
from collections import Counter; print(Counter(q for f in faces for q in f['z']))
