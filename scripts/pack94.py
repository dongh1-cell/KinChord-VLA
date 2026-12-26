"""Create offline, allow-listed tune94 deployment archives. Run from the project root."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

OUT = Path('outputs/tune94')
SPLITS = {'feedback92': 2400, 'smooth93': 2400, 'recovery93': 720}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dataset_paths(name):
    root = Path('datasets') / ('alicia_m_' + name)
    manifest = root / 'manifest.json'
    rows = json.loads(manifest.read_bytes())['episodes']
    if len(rows) != SPLITS[name]:
        raise ValueError(name)
    yield manifest
    if name != 'recovery93':
        yield root / 'protocol.json'
        yield root / 'loads/index.json'
    for row in rows:
        key = row['source_id'] if name == 'recovery93' else row['id']
        if not key.replace('_', '').isalnum():
            raise ValueError(key)
        for directory, field in [('episodes', 'sha256'), ('loads', 'load_sha256')]:
            path = root / directory / (key + '.npz')
            if sha(path) != row[field]:
                raise ValueError(path)
            yield path


def paths(name):
    if name in SPLITS:
        yield from dataset_paths(name)
    elif name == 'resources':
        yield Path('datasets/m1_reference/norm_stats.json')
        yield Path('.cache/paligemma_tokenizer.model')
        yield from Path('.cache/alicia').rglob('*.STL')
        yield from Path('.cache/alicia').rglob('*.xml')
        yield Path('outputs/study93/augmented/best.msgpack')
    elif name == 'code':
        yield from Path('route_a').glob('*.py')
        yield Path('route_a/assets.sha256.json')
        yield from Path('vendor/openpi/src').rglob('*.py')
        yield from Path('scripts').glob('*94.sh')
        yield from Path('scripts').glob('*94.py')


def pack(name):
    selected = sorted(paths(name))
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(name)
    dest = OUT / (name + '.tar')
    tmp = dest.with_suffix('.tmp')
    with tarfile.open(tmp, 'w', format=tarfile.USTAR_FORMAT) as tar:
        for path in selected:
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(Path.cwd()):
                raise ValueError(path)
            info = tarfile.TarInfo(path.as_posix())
            info.mode = 0o600
            info.size = path.stat().st_size
            with path.open('rb') as f:
                tar.addfile(info, f)
    tmp.replace(dest)
    signature = sha(dest)
    dest.with_suffix('.sha256').write_text(signature + '  ' + dest.name + '\n', encoding='ascii', newline='\n')
    print(name, len(selected), dest.stat().st_size, signature, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('assets', nargs='+', choices=[*SPLITS, 'resources', 'code'])
    OUT.mkdir(parents=True, exist_ok=True)
    for item in p.parse_args().assets:
        pack(item)
