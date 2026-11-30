"""Prepare the upstream DBP name inputs; use the DESAlign feature builder without modifications."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

from pathlib import Path
import json,hashlib,zipfile,logging,shutil,sys,gc,os
import numpy as np
from ladder_train import R,W,OUT,put
from src.data import load_word_char_features
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
from paths import WORK, reference
SHA=reference('glove_archive')
root=WORK/'name_inputs'
def main():
    zpath=root/'glove_mirror.zip'
    digest=hashlib.file_digest(zpath.open('rb'),'sha256').hexdigest()
    assert digest==SHA
    emb=root/'embedding';emb.mkdir(exist_ok=True)
    txt=emb/'glove.6B.300d.txt'
    with zipfile.ZipFile(zpath) as z:
        if not txt.exists():
            with txt.with_suffix('.tmp').open('wb') as target,z.open(txt.name) as source:
                shutil.copyfileobj(source,target,4*1024*1024)
            txt.with_suffix('.tmp').replace(txt)
        assert txt.stat().st_size==z.getinfo(txt.name).file_size
    names=root/'DBP15K'/'translated_ent_name';names.mkdir(parents=True,exist_ok=True)
    log=OUT/'optional_names'/'raw';log.mkdir(parents=True,exist_ok=True)
    source_sha=hashlib.file_digest(txt.open('rb'),'sha256').hexdigest()
    for graph in ('zh_en','fr_en'):
        doc=root/f'dbp_{graph}.json'
        shutil.copyfile(doc,names/doc.name)
        print('PREPARE',graph,flush=True)
        value=json.loads(doc.read_text(encoding='utf8'));n=len(value)
        assert sorted(i for i,ws in value)==list(range(n))
        # The upstream script caches its first constructed features. Fix its OOV RNG
        # independently of model/mask seeds and reuse the same arrays in all runs.
        np.random.seed(42)
        with threadpool_limits(2):
            e,c=load_word_char_features(n,str(txt),SimpleNamespace(data_path=str(root),data_split=graph),logging.getLogger())
        assert e.shape==(n,300) and c.shape[0]==n
        record=dict(graph=graph,feature_seed=42,name_sha256=hashlib.sha256(e.tobytes()).hexdigest(),
                    char_sha256=hashlib.sha256(c.tobytes()).hexdigest(),name_file_sha256=hashlib.file_digest(doc.open('rb'),'sha256').hexdigest(),
                    glove_zip_sha256=digest,glove_member_sha256=source_sha,n=n,name_dim=e.shape[1],char_dim=c.shape[1],
                    glovesource='https://huggingface.co/stanfordnlp/glove/blob/1db2080b2d94def6e5b0386a523102f9d8849e9d/glove.6B.zip')
        put(log/f'{graph}_features.json',record);del e,c;gc.collect()
if __name__=='__main__':main()
