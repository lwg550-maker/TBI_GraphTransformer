"""Local files and trusted, read-only data entry points."""
from pathlib import Path
import hashlib, json, csv
def checked(file):
    p=Path(file).absolute()
    for component in (*reversed(p.parents),p):
        if component.is_symlink() or component.is_junction():
            raise ValueError("Link rejected")
    if not p.is_file():
        raise FileNotFoundError(p)
    return p
def sha(p):
    with checked(p).open("rb") as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
def source(db,role):
    base=Path.cwd().parent/(db+'_cohort')
    assert db in ("eicu","mimic")
    manifest=checked(base/'analysis_manifest.json')
    assert sha(manifest) in checked('研究计划.md').read_text(encoding='utf8')
    m=json.loads(manifest.read_bytes())
    path=m['analysis_inputs'][db][role]
    assert '..' not in Path(path).parts and not Path(path).is_absolute()
    f=checked(base/path)
    assert sha(f)==m['sha256'][path]
    return f

import os,sys,tempfile
os.environ.update({key:str(Path.cwd()) for key in ('TMPDIR','TEMP','TMP','TORCH_HOME','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER')})
tempfile.tempdir=str(Path.cwd())

ROOT=Path(__file__).absolute().parent
if not __debug__ or Path.cwd()!=ROOT or Path(__file__).parent.absolute()!=ROOT:
    raise RuntimeError("Run in sources/study with Python -I -B, assertions enabled")
checked(__file__)
os.environ.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1")
def folder(name):
    p=Path(name)
    assert not p.is_absolute() and '..' not in p.parts
    for v in [*reversed(p.parents),p]:
        if v.is_junction() or v.is_symlink():raise ValueError("workspace link")
    p.mkdir(parents=True,exist_ok=True)
    return p
def dump(file,obj):
    with Path(file).open('w',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
def rows(path):
    with checked(path).open(encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream)
def packets(path):
    with checked(path).open(encoding='utf-8-sig') as stream:
        for line in stream:yield json.loads(line)
def key(e):
    return e['concept'],e['occurred_s'],e['recorded_s'],e['value']
def emit(fp,obj):
    fp.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
def vitals():
    from zipfile import ZipFile
    with ZipFile(checked('Transformer.zip')) as z:
        return {a.split(':')[1]:a for a in json.loads(z.read('references/periodic/manifest.json'))['sampled_concepts']}
