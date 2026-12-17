"""Poison inaccessible labels: learning/control trajectories must not change."""
import tempfile,json,unittest
from pathlib import Path
import numpy as np
import torch
from run import run
class Boundary(unittest.TestCase):
 def test_unexposed_labels_cannot_change_decisions(self):
  torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
  z=np.load('data/patches.npz');arrays={k:z[k].copy() for k in z.files};train=np.flatnonzero(arrays['split']=='train');startup=np.random.default_rng(11).choice(train,256,replace=False);hidden=np.setdiff1d(np.arange(len(arrays['y'])),startup)
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);np.savez(p/'original.npz',**arrays);arrays['y'][hidden]=1-arrays['y'][hidden];np.savez(p/'poison.npz',**arrays)
   a=run(p/'original.npz',p/'a','rl',11,rounds=1,steps=1,device='cpu');b=run(p/'poison.npz',p/'b','rl',11,rounds=1,steps=1,device='cpu')
   self.assertEqual(json.loads((p/'a/trace.json').read_text()),json.loads((p/'b/trace.json').read_text()))
   self.assertEqual(a['new_oracle_queries'],0);self.assertEqual(b['new_oracle_queries'],0)
if __name__=='__main__':unittest.main()
