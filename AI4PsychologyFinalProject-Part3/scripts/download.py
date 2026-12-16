"""Fetch public corpora and verify against the byte-level manifest of this run."""
import hashlib, json, urllib.request
from pathlib import Path
Path('raw').mkdir(exist_ok=True)
checks=json.loads(Path('scripts/sha256.json').read_text(encoding='utf8'))
for name,want in checks.items():
    repo='thu-coai/Emotional-Support-Conversation' if name=='ESConv.json' else 'chuyq/MESC'
    dest=Path('raw')/name
    buf=dest.read_bytes() if dest.exists() else urllib.request.urlopen(f'https://raw.githubusercontent.com/{repo}/main/{name}',timeout=90).read()
    if hashlib.sha256(buf).hexdigest()!=want:
        raise ValueError('数据已更新或不完整，请检查 SHA256 '+name)
    if not dest.exists():
        dest.write_bytes(buf)
    print('OK',name)
