import os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from idle_guard import IdleGuard
guard=IdleGuard(root,Path(os.environ.get('PYNVML_PATH',str(Path(sys.prefix)/'Lib'/'site-packages'/'pynvml.py'))))
for ds,n in [('FBDB15K/norm',11050),('FBYG15K/norm',9236),('DBP15K/zh_en',6973),('DBP15K/fr_en',2392)]:
    for seed in range(3):
        if not (root/'raw'/f"{ds.replace('/','_')}_s{seed}_n{n}.json").exists():
            guard.run([sys.executable,'-B','-u',str(root/'code/scale.py'),'--graph',ds,'--seed',str(seed),'--sizes','large','--guarded'])
            finished=root/'raw'/f"{ds.replace('/','_')}_s{seed}_n{n}.json"
            finished.with_suffix('.pending').replace(finished)
