"""Compare a fresh same-environment reproduction against released numeric traces."""
import argparse, json
from pathlib import Path
import numpy as np

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,float): assert np.isclose(a,b,atol=1e-7,rtol=1e-6),(a,b)
    else: assert a==b,(a,b)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('original',type=Path); p.add_argument('reproduced',type=Path); a=p.parse_args()
    original=json.loads((a.original/'summary.json').read_text()); reproduced=json.loads((a.reproduced/'summary.json').read_text())
    # First-run result schema preceded the explicit supervision metadata field.
    # This default adds provenance only; no measurement or decision is changed.
    for row in original+reproduced: row.setdefault('supervision','photometric_proxy_only')
    compare(original,reproduced)
    for trace in a.original.glob('*/trace.json'): compare(json.loads(trace.read_text()),json.loads((a.reproduced/trace.parent.name/'trace.json').read_text()))
    print('PASS: all results, query selections, rewards, acceptance decisions and model/policy hashes reproduced')
