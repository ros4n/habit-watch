import sys,re,zipfile,collections,os
sys.path.insert(0,os.path.abspath(__file__+'/../../..'))
import numpy as np, cv2
from multiprocessing import Pool
D=os.path.expanduser('~/.cache/habit-watch-data/')
def groups():
    g=collections.defaultdict(list)
    for n in zipfile.ZipFile(D+'tricho.zip').namelist():
        if n.lower().endswith('.jpg'):
            s,i=re.match(r'(.*)_(\d+)\.jpg$',n.split('/')[-1]).groups(); g[s].append((int(i),n))
    return g
def one(j):
    cv2.setNumThreads(1)
    from habitwatch.detector import Detector
    from habitwatch import clips
    from habitwatch.zones import hand_zones
    s,items=j; z=zipfile.ZipFile(D+'tricho.zip'); d=Detector(); X=[];B=[];Y=[];I=[];N=[]
    for i,n in sorted(items):
        im=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
        f,h=d.process(im,i/3+1)
        X.append(clips.encode(f,h,d.depths,d.shapes)); B.append(clips.zone_bits({q for q in (hand_zones(f,h,1.0) if f else []) if q}))
        Y.append('/pulling/' in n); I.append(i); N.append(len(h))
    d.close(); return s,np.stack(X),np.array(B,np.uint8),np.array(Y),np.array(I),np.array(N)
if __name__=='__main__':
    g=groups(); out={}
    with Pool(5) as p:
        for s,x,b,y,i,n in p.imap_unordered(one,sorted(g.items(),key=lambda t:-len(t[1])),1):
            out.update({f'{s}|x':x,f'{s}|b':b,f'{s}|y':y,f'{s}|i':i})
            print(s,len(x),'pull',y.sum(),'face',f'{(x[:,129]!=0).mean():.0%}','hand when pulling',f'{(n[y]>0).mean() if y.any() else 0:.0%}','dups',len(i)-len(set(i)),flush=True)
    np.savez_compressed(D+'tricho_points.npz',**out)
