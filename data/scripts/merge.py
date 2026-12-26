"""Builds data/public_hair.npz. Run extract.py and newlm.py first (they read ~/.cache/habit-watch-data)."""
import numpy as np
from hairdata import photos, landmarks, D, PATH_OLD, public, clips
AS={'hair':'hair','hand_at_head':'scratch','hand_elsewhere':'work','no_hand':'work'}
rows=[(AS[k],p,'photo_'+s.replace(' ','_'),x,z) for k,p,s,x,z in photos() if k in AS]+landmarks(PATH_OLD)+landmarks(D+'new_landmarks.npz')
np.savez_compressed(public.PATH,kind=[r[0] for r in rows],person=[r[1] for r in rows],session=[r[2] for r in rows],
    x=np.stack([r[3] for r in rows])[:,:,:clips.SEEN].astype(np.float16),zones=np.stack([r[4] for r in rows]).astype(np.uint8))
print('saved',len(rows),'clips,',len({r[1] for r in rows}),'people')
