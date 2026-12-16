"""Build and check a local course archive of the SFT and GRPO experiments."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json

base=Path(__file__).resolve().parents[1]
dest=base.parent/'output'/'Part3_SFT_GRPO.zip'
dest.parent.mkdir(exist_ok=True)
patterns=('part3/*.py','scripts/*.py','scripts/*.html','scripts/*.json','scripts/*.sh','scripts/*.ps1',
          'docs/*.md','examples/*.json*','tests/*.py','results/rl_v[12]/*.json*',
          'results/rl_v[12]/*.html','results/rl_v[12]/[DE]/adapter_config.json',
          'results/rl_v[12]/[DE]/adapter_model.safetensors',
          'results/rl_v[12]/[DE]/README.md','results/多轮策略后训练.html','results/rl_selection.json',
          'README.md','requirements*.txt','.gitignore','.gitattributes')
files={p for pattern in patterns for p in base.glob(pattern) if p.is_file()}
prefix=base.name+'/'
manifest=[]
for folder in ('rl_v1','rl_v2'):
    result=base/'results'/folder
    verify=json.loads((result/'verified.json').read_text('utf8'))
    for group in ('D','E'):
        weights=result/group/'adapter_model.safetensors'
        assert weights in files and sha256(weights.read_bytes()).hexdigest()==verify['checksums'][group]
    assert verify['sampled_paths']==1536 and verify['updates']==48
assert base/'results'/'rl_v2'/'E_reload.json' in files
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=1) as archive:
    for path in sorted(files):
        rel=path.relative_to(base).as_posix()
        archive.write(path,prefix+rel)
        manifest.append(sha256(path.read_bytes()).hexdigest()+'  '+rel)
    archive.writestr(prefix+'SHA256SUMS.txt','\n'.join(manifest)+'\n')
with ZipFile(dest) as archive:
    assert archive.testzip() is None
    assert len(archive.namelist())==len(files)+1
    for row in manifest:
        key,name=row.split('  ',1)
        assert sha256(archive.read(prefix+name)).hexdigest()==key
    print('Verified',len(files),'files',dest,dest.stat().st_size)
