import json,argparse
from pathlib import Path
import numpy as np
from model_base import Detector,digest
import torch
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();z=np.load('data/patches.npz');train=set(np.flatnonzero(z['split']=='train'));rows=[]
torch.set_num_threads(2)
for method in ['rl','frozen','fixed','supervised']:
 rows+=json.loads((a.root/f'{method}-summary.json').read_text())
 for seed in [11,22,33,44,55]:
  d=a.root/f'{method}_{seed}';trace=json.loads((d/'trace.json').read_text());startup=json.loads((d/'startup_ids.json').read_text());protected=set(startup['anchors']+startup['guard']);assert len(protected)==256 and protected<=train
  assert len(trace)==18
  for i,r in enumerate(trace):
   assert set(r['pseudo_ids'])<=train-protected
   cv=r['candidate_feedback'];before=trace[i-1]['committed_feedback'] if i else json.loads((d/'result.json').read_text())['initial_feedback'];initial=json.loads((d/'result.json').read_text())['initial_feedback']
   score=lambda v:v['consistency']+.1*(v['prevalence']-initial['prevalence'])**2
   assert abs(r['reward']-100*(score(before)-score(cv)))<1e-10
   expected=score(cv)<score(before)-1e-8 and cv['guard_bce']<=initial['guard_bce']+.05 and .05<cv['positive_fraction']<.95
   assert r['accepted']==expected and r['committed']==(r['candidate'] if expected else r['parent'])
   if not expected:assert r['teacher_after']==r['teacher_parent']
   if i:assert trace[i-1]['committed']==r['parent'] and trace[i-1]['teacher_after']==r['teacher_parent']
   if method=='frozen':assert r['policy_after']==r['policy_parent']==trace[0]['policy_parent']
  c=torch.load(d/'final.pt',map_location='cpu',weights_only=False);m=Detector();m.load_state_dict(c['model']);assert digest(m)==trace[-1]['committed']
  if method=='rl':assert any(t['policy_parent']!=t['policy_after'] for t in trace)
for r in rows:assert r['new_oracle_queries']==0 and r['startup_proxy_labels']==256
(a.root/'summary.json').write_text(json.dumps(rows,indent=2));(a.root/'audit.txt').write_text('PASS: startup-only proxy labels; pseudo IDs train-only and exclude anchor/guard; reward and gate recomputation; detector/teacher ancestry; frozen-policy constancy; RL policy changes; final model hashes.\n')
print((a.root/'audit.txt').read_text())
