"""Bundle course outputs, without the private directory, raw corpora, environment or active logs."""
from pathlib import Path
import hashlib,zipfile
base=Path(__file__).resolve().parents[1]
dest=base.parent/'output'/'Part3_课程复现包.zip'
dest.parent.mkdir(exist_ok=True)
files=[]
for d in ('part3','scripts','tests','docs','examples','results'):
    for f in (base/d).rglob('*'):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.log','.pyc','.tmp','.pid'):
            continue
        if f.name=='key.json':
            continue
        files.append(f)
files += [base/f for f in ['README.md','requirements.txt','requirements-demo.txt','启动演示.cmd','.gitattributes','.gitignore']]
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    hashes=[]
    for f in sorted(files):
        rel=f.relative_to(base).as_posix()
        z.write(f,base.name+'/'+rel)
        hashes.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+rel)
    z.writestr(base.name+'/SHA256SUMS.txt','\n'.join(hashes)+'\n')
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    print('verified',len(z.namelist()),dest,dest.stat().st_size)
