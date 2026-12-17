"""Evidence audit plus reward-term counterfactual on the observed trajectory."""
import json,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model_base import Detector,digest
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
seed=11;root=Path('aligned');trace=json.loads((root/'rl_11/trace.json').read_text());res=json.loads((root/'rl_11/result.json').read_text())
torch.manual_seed(seed);Detector();policy=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,3)).cuda()
assert digest(policy)==trace[0]['policy_parent'],'Initial policy could not be reconstructed'
counter=copy.deepcopy(policy);opt=torch.optim.Adam(policy.parameters(),lr=.02);co=torch.optim.Adam(counter.parameters(),lr=.02)
last=0.;baseline=0.;current=res['initial_feedback'];records=[]
for i,t in enumerate(trace):
 state=torch.tensor([i/18,current['consistency']*100,current['prevalence'],last,current['guard_bce']],device='cuda');action=torch.tensor(t['action'],device='cuda')
 dist=torch.distributions.Categorical(logits=policy(state));_=dist.probs  # sample() populates this lazy cache in training; preserve graph construction order
 opt.zero_grad();loss=-(t['reward']-baseline)*dist.log_prob(action)-.01*dist.entropy();loss.backward();opt.step()
 # Preserve observed state/actions, remove reward advantage only; this isolates
 # policy-parameter sensitivity, NOT a new on-policy performance experiment.
 cd=torch.distributions.Categorical(logits=counter(state));co.zero_grad();closs=-.01*cd.entropy();closs.backward();co.step()
 assert digest(policy)==t['policy_after'],f'Policy replay diverged at round {i+1}'
 baseline=.8*baseline+.2*t['reward'];last=t['reward'];current=t['committed_feedback']
 with torch.no_grad():
  gap=float(sum(((a-b)**2).sum() for a,b in zip(policy.parameters(),counter.parameters())).sqrt())
  probability_gap=float((policy(state).softmax(-1)-counter(state).softmax(-1)).abs().sum())
 records.append(dict(round=i+1,policy_hash_matches=True,reward_removed_parameter_l2=gap,observed_state_probability_l1=probability_gap))
assert records[-1]['reward_removed_parameter_l2']>1e-8
assert max(r['observed_state_probability_l1'] for r in records)>1e-6
c=torch.load(root/'rl_11/final.pt',map_location='cuda',weights_only=False)
assert all(torch.equal(v,c['policy'][k]) for k,v in policy.state_dict().items())
out=dict(status='passed',seed=11,rounds=18,policy_replay='exact hash match in all rounds',reward_effect='removing reward advantage changes policy weights on the observed state/action trajectory',counterfactual_scope='sensitivity test only; does not estimate counterfactual test AP',records=records)
Path('mechanism-claim-verification.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
