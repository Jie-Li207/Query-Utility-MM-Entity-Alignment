"""One process per training run, complete-run checkpoints, no reselection after test metrics."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import argparse,json,subprocess,sys,time,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
from ladder_train import R,W,OUT,plan,tag,prefix,read
from export_frozen import jobs
from confirmatory_data import DATASETS
if __name__=='__main__':
    available={(ds,s) for ds,s,_ in jobs()}
    plans={ds:plan(ds) for ds in DATASETS}
    items=[]
    for ds in DATASETS:
        # Three matched seeds are the ladder minimum across all cells.
        for seed in range(3):
            for n in dict.fromkeys(plans[ds]['actual']):
                if n!=128 or (ds,seed) not in available:
                    items.append((ds,seed,n))
    for ds in DATASETS:
        for seed in range(3,5):
            items.append((ds,seed,128))
    if '--five' in sys.argv:
        items=[(ds,s,n) for ds in DATASETS for s in (3,4) for n in dict.fromkeys(plans[ds]['actual']) if n!=128]
    for ds,s,n in items:
        stem=prefix(ds,n,s)
        a=OUT/'raw'/(stem+'_train.json')
        if a.exists() and read(a).get('complete'):continue
        print('START',stem,flush=True)
        with (W/(stem+'.log')).open('a',encoding='utf8') as f:
            p=subprocess.run([sys.executable,'-B','-u',str(HERE/'ladder_train.py'),ds,str(s),str(n)],stdout=f,stderr=subprocess.STDOUT)
        print('STOP',stem,p.returncode,flush=True)
        if p.returncode: sys.exit(p.returncode)

    (W/('five_finished' if '--five' in sys.argv else 'required_finished')).write_text('complete',encoding='utf8')

