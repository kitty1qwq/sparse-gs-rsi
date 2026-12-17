"""Model-decided EMA self-training. Only 256 startup proxy labels are exposed.
Validation labels are never read by the controller. Test labels are read once,
after the whole run, solely to report performance and pseudo-label quality.
"""
import argparse,copy,json,os,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model_base import Detector,digest,metrics,predict

ACTIONS=[dict(name='conservative',threshold=.8,noise=.02,lr=.0004),dict(name='balanced',threshold=.7,noise=.04,lr=.0008),dict(name='exploratory',threshold=.6,noise=.06,lr=.0012)]
def run(data,out,method,seed,rounds=18,steps=40,device='cuda'):
 out.mkdir(parents=True,exist_ok=False);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
 z=np.load(data);train=np.flatnonzero(z['split']=='train');val=np.flatnonzero(z['split']=='val');test=np.flatnonzero(z['split']=='test')
 chosen=rng.choice(train,256,replace=False);anchors=chosen[:192];guard=chosen[192:];pool=np.setdiff1d(train,chosen)
 # Only these 256 values enter learning/control memory. All other y stay in z.
 ya=torch.tensor(z['y'][anchors],device=device);yg=torch.tensor(z['y'][guard],device=device)
 x=torch.tensor(z['x'],device=device);mean=x[train].mean((0,1),keepdim=True);std=x[train].std((0,1),keepdim=True).clamp_min(.01);x=(x-mean)/std
 model=Detector().to(device);opt=torch.optim.Adam(model.parameters(),lr=.0008)
 for _ in range(80):
  b=rng.integers(0,len(anchors),128);opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(x[anchors[b]]),ya[b]);loss.backward();opt.step()
 initial=copy.deepcopy(model);teacher=copy.deepcopy(model);policy=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,3)).to(device);popt=torch.optim.Adam(policy.parameters(),lr=.02)
 # Fixed validation perturbation removes reward noise caused by changing probes.
 g=torch.Generator(device=device);g.manual_seed(9000+seed);vx=x[val];vnoise=torch.randn(vx.shape,generator=g,device=device)*.03
 @torch.no_grad()
 def evaluate(m):
  m.eval();p=m(vx).sigmoid();q=m(vx+vnoise).sigmoid();a=nn.functional.binary_cross_entropy_with_logits(m(x[guard]),yg).item()
  return dict(consistency=float(((p-q)**2).mean()),prevalence=float(p.mean()),positive_fraction=float((p>=.5).float().mean()),guard_bce=a)
 start=evaluate(model);prior=start['prevalence']
 def score(v):return v['consistency']+.1*(v['prevalence']-prior)**2
 stateval=start;baseline=0.;last=0.;history=[];pseudo_uses=0;anchor_uses=0
 for r in range(rounds):
  if (out.parent/'STOP').exists():break
  parent=digest(model);tp=digest(teacher);pp=digest(policy)
  state=torch.tensor([r/rounds,stateval['consistency']*100,stateval['prevalence'],last,stateval['guard_bce']],device=device)
  dist=torch.distributions.Categorical(logits=policy(state));action=int(dist.sample()) if method in ['rl','frozen'] else 1;cfg=ACTIONS[action]
  with torch.no_grad():
   teacher.eval();soft=torch.tensor(predict(teacher,x,pool),device=device);confidence=torch.maximum(soft,1-soft);eligible=torch.nonzero(confidence>=cfg['threshold'],as_tuple=True)[0].cpu().numpy()
  child=copy.deepcopy(model);opt=torch.optim.Adam(child.parameters(),lr=cfg['lr']);used=[];unsup=0
  for _ in range(steps):
   child.train();bi=rng.integers(0,len(anchors),32);opt.zero_grad();sup=nn.functional.binary_cross_entropy_with_logits(child(x[anchors[bi]]),ya[bi]);loss=sup
   if method!='supervised' and len(eligible):
    ui=rng.choice(eligible,96,replace=True);ids=pool[ui];noisy=x[ids]+torch.randn_like(x[ids])*cfg['noise'];strong=child(noisy);weak=child(x[ids]);un=nn.functional.binary_cross_entropy_with_logits(strong,soft[ui].detach())+1000*((strong.sigmoid()-weak.sigmoid())**2).mean();loss=.25*sup+.75*un;used.extend(ids.tolist());unsup+=96
   loss.backward();nn.utils.clip_grad_norm_(child.parameters(),1);opt.step();anchor_uses+=32
  cv=evaluate(child);reward=100*(score(stateval)-score(cv))
  accepted=score(cv)<score(stateval)-1e-8 and cv['guard_bce']<=start['guard_bce']+.05 and .05<cv['positive_fraction']<.95
  if method=='rl':
   popt.zero_grad();ploss=-(reward-baseline)*dist.log_prob(torch.tensor(action,device=device))-.01*dist.entropy();ploss.backward();popt.step()
  baseline=.8*baseline+.2*reward;last=reward
  if accepted:
   model=child;stateval=cv
   with torch.no_grad():
    for t,p in zip(teacher.parameters(),model.parameters()):t.mul_(.9).add_(p,alpha=.1)
  pseudo_uses+=unsup
  history.append(dict(round=r+1,action=action,configuration=cfg,policy_probs=dist.probs.detach().cpu().tolist(),reward=reward,accepted=accepted,parent=parent,candidate=digest(child),committed=digest(model),teacher_parent=tp,teacher_after=digest(teacher),policy_parent=pp,policy_after=digest(policy),candidate_feedback=cv,committed_feedback=stateval.copy(),eligible=len(eligible),pseudo_uses=unsup,pseudo_ids=used))
  (out/'trace.json').write_text(json.dumps(history,indent=2));print(method,seed,r+1,accepted,round(reward,5),len(eligible),flush=True)
 # Evaluation is outside the controller and cannot affect the completed run.
 yp=z['y'][test];pf=predict(model,x,test);pi=predict(initial,x,test)
 result=dict(method=method,seed=seed,initial_test=metrics(yp,pi),final_test=metrics(yp,pf),accepted=sum(t['accepted'] for t in history),startup_proxy_labels=256,new_oracle_queries=0,supervised_example_uses=anchor_uses,pseudo_example_uses=pseudo_uses,pseudo_fraction=pseudo_uses/max(1,pseudo_uses+anchor_uses),updates=80+len(history)*steps,initial_feedback=start,final_feedback=stateval)
 torch.save(dict(model=model.state_dict(),teacher=teacher.state_dict(),policy=policy.state_dict(),mean=mean.cpu(),std=std.cpu()),out/'final.pt')
 (out/'result.json').write_text(json.dumps(result,indent=2));(out/'startup_ids.json').write_text(json.dumps(dict(anchors=anchors.tolist(),guard=guard.tolist()),indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['rl','frozen','fixed','supervised'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,default=Path('data/patches.npz'));p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55]);a=p.parse_args()
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);a.out.mkdir(parents=True,exist_ok=True)
 rows=[run(a.data,a.out/f'{a.method}_{s}',a.method,s) for s in a.seeds];(a.out/f'{a.method}-summary.json').write_text(json.dumps(rows,indent=2))
