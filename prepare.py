"""Build view-disjoint patch classification data from REAL sparse-view GS renders.
Targets are photometric error proxies, NOT human artifact annotations.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

def tokens(rgb):
    gray=rgb.mean(-1)
    dy,dx=np.gradient(gray)
    lap=np.abs(np.roll(gray,1,0)+np.roll(gray,-1,0)+np.roll(gray,1,1)+np.roll(gray,-1,1)-4*gray)
    a=np.concatenate([rgb,rgb**2,np.sqrt(dx*dx+dy*dy)[...,None],lap[...,None]],-1)
    # 8x8 patches, 4x4 local tokens per patch, 8 descriptors per token.
    a=a.reshape(8,4,8,8,4,8,8).mean((2,5)).transpose(0,2,1,3,4).reshape(64,16,8)
    a[:,:,3:6]=np.sqrt(np.maximum(a[:,:,3:6]-a[:,:,:3]**2,0))
    return a.astype('float32')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('data')); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    xs=[]; meta=[]; hashes={}
    conditions=[f'{s}-{n:02}' for s in ['clean','clutter'] for n in [3,6,12]]
    # Partition physical camera IDs, shared across ALL reconstruction conditions.
    permutation=np.random.default_rng(20261213).permutation(16).tolist()
    split={v:('train' if i<8 else 'val' if i<12 else 'test') for i,v in enumerate(permutation)}
    for condition in conditions:
        base=a.root/'runs'/condition/'test/ours_10000'
        files=sorted((base/'renders').glob('*.png'))
        assert len(files)==16, (condition,len(files))
        for view,f in enumerate(files):
            g=base/'gt'/f.name
            for path in (f,g): hashes[str(path.relative_to(a.root))]=hashlib.sha256(path.read_bytes()).hexdigest()
            im=np.asarray(Image.open(f).convert('RGB').resize((256,256),Image.Resampling.LANCZOS),dtype=np.float32)/255
            gt=np.asarray(Image.open(g).convert('RGB').resize((256,256),Image.Resampling.LANCZOS),dtype=np.float32)/255
            err=np.abs(im-gt).mean(-1).reshape(8,32,8,32).mean((1,3)).reshape(-1)
            xs.append(tokens(im))
            for k in range(64): meta.append(dict(id=len(meta),view=view,condition=condition,patch=k,split=split[view],error=float(err[k]),render=str(f),reference=str(g)))
    x=np.concatenate(xs)
    threshold=float(np.median([m['error'] for m in meta if m['split']=='train']))
    y=np.array([m['error']>threshold for m in meta],dtype='float32')
    np.savez_compressed(a.out/'patches.npz',x=x,y=y,split=np.array([m['split'] for m in meta]),view=np.array([m['view'] for m in meta]))
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2))
    manifest=dict(target='mean absolute RGB error > 0.22 after 256x256 Lanczos resize',threshold_basis='rounded training error median 0.21886; pilot 0.08 was degenerate; no model experiments run before freeze',label_source='photometric_proxy',human_labels=0,conditions=conditions,view_permutation=permutation,counts={s:sum(m['split']==s for m in meta) for s in ['train','val','test']},positive_rate={s:float(y[np.array([m['split']==s for m in meta])].mean()) for s in ['train','val','test']},sources_sha256=hashes)
    manifest.update(target='high photometric error on real FSGS renders',threshold=threshold,threshold_basis='training-only median, frozen before detector training',reconstruction='FSGS 10000 iterations, existing real sparse-view reconstructions')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps({k:v for k,v in manifest.items() if k!='sources_sha256'},indent=2))
if __name__=='__main__': main()
