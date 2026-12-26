import sys,os; sys.path.insert(0,os.path.abspath(__file__+'/../../..'))
import numpy as np
from habitwatch import clips,public,net
D=os.path.expanduser('~/.cache/habit-watch-data/')
PATH_OLD=public.PATH.with_name('public_hair.old.npz')   # the first 90 sessions
WHO={'05-03 14-21':'t1','05-03 14-24':'t1','05-03 14-54':'t2','05-03 14-57':'t2','05-03 15-07':'t3','05-03 15-11':'t3','05-03 15-59':'t4','05-03 16-03':'t4',
 '05-04 10-50':'t5','05-04 10-54':'t5','05-04 11-05':'t6','05-04 11-08':'t6','05-04 11-15':'t7','05-04 11-19':'t7','05-04 11-28':'t8','05-04 11-31':'t8',
 '05-04 11-39':'t9','05-04 11-42':'t9','05-04 11-51':'t10','05-04 11-55':'t10','05-09':'t11','v1':'t12'}   # both 05-09 recordings stay together to be safe
def who(s): return next(v for k,v in WHO.items() if k in s or s.startswith(k))
def photos(fps=3.0,step=2):
    """2-second clips from the 3-per-second photos; steps in between are filled in when the hand is seen on both sides."""
    d=np.load(D+'tricho_points.npz'); out=[]
    for s in sorted({k.split('|')[0] for k in d.files}):
        x,b,y,i=(d[f'{s}|{k}'] for k in 'xbyi')
        for e in range(7,len(i),step):
            j=np.arange(e-7,e+1)
            if i[e]-i[e-7]>9: continue
            t=i[j]/fps; want=t[-1]-(clips.FRAMES-1-np.arange(clips.FRAMES))/clips.RATE
            r=np.clip(np.searchsorted(t,want),1,7); l=r-1; f=np.clip((want-t[l])/(t[r]-t[l]),0,1)[:,None].astype(np.float32)
            a,c=x[j][l],x[j][r]; near=np.where(f<.5,a,c); mix=a*(1-f)+c*f; v=near.copy()
            for h in (0,1):
                k=slice(h*clips.HAND,(h+1)*clips.HAND); far=np.linalg.norm(a[:,k][:,1:3]-c[:,k][:,1:3],axis=1)
                ok=(a[:,h*clips.HAND]==1)&(c[:,h*clips.HAND]==1)&(far<2.5); v[ok,k]=mix[ok,k]     # not across a left/right swap
            v[:,clips.MOUTH_AT:clips.SEEN]=mix[:,clips.MOUTH_AT:clips.SEEN]
            used=j[t>=want[0]-.17]; m=y[used].mean()
            if 0<m<1: continue
            z=np.where(f[:,0]<.5,b[j][l],b[j][r]); hand=(v[:,0]==1).mean()>=.5
            tips=np.stack([clips.tips(v,h) for h in (0,1)]); there=np.stack([v[:,0]==1,v[:,clips.HAND]==1])
            head=(((tips-np.array([0,-.35]))/np.array([1.6,2.0]))**2).sum(-1).min(-1)<=1
            onhead=((head&there).any(0)).mean()>=.5
            kind='hair' if m==1 else ('hand_at_head' if onhead else 'hand_elsewhere' if hand else 'no_hand')
            if m==1 and not hand: kind='hair_unseen'
            out.append((kind,who(s),s,v,z))
    return out
def landmarks(path):
    d=np.load(path); x=np.zeros((len(d['x']),clips.FRAMES,clips.SIZE),np.float32); x[:,:,:clips.SEEN]=d['x']
    return list(zip(map(str,d['kind']),map(str,d['person']),map(str,d['session']),x,d['zones']))
def everything():
    rows=[('photo',*r) for r in photos()]+[('old',*r) for r in landmarks(PATH_OLD)]+[('new',*r) for r in landmarks(D+'new_landmarks.npz')]
    c=lambda k:np.array([r[k] for r in rows]); X=net.plain(np.stack([r[4] for r in rows])); Z=np.stack([r[5] for r in rows])
    return c(0),c(1),c(2),c(3),X,Z
