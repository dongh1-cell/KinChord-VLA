"""Construct a private reboot-safe workspace from verified persistent tar archives."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safe_cache(cache):
    cache.mkdir(mode=0o700, exist_ok=True)
    st = cache.lstat()
    if cache.is_symlink() or not cache.is_dir() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(cache)


def unpack(artifacts, name, cache):
    src = artifacts / (name + '.tar')
    signature, filename = (artifacts / (name + '.sha256')).read_text().split()
    if filename != src.name or sha(src) != signature:
        raise ValueError('Transfer mismatch: ' + name)
    dest = cache / (name + '-' + signature)
    if dest.exists():
        if dest.is_symlink() or (dest / '.complete').read_text() != signature:
            raise ValueError('Damaged cache: ' + name)
        return dest, signature
    if shutil.disk_usage(cache).free < src.stat().st_size + 4 * 2**30:
        raise OSError('Insufficient shared memory for staging')
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp) / 'staged'
        folder.mkdir(mode=0o700)
        with tarfile.open(src, 'r:') as tar:
            for info in tar:
                p = folder / info.name
                if not info.isfile() or not p.resolve().is_relative_to(folder) or p.exists():
                    raise ValueError('Unexpected tar member ' + info.name)
                p.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(info) as incoming, p.open('xb') as out:
                    shutil.copyfileobj(incoming, out)
                if p.stat().st_size != info.size:
                    raise ValueError(p)
        (folder / '.complete').write_text(signature)
        folder.rename(dest)
    return dest, signature


def link(parent, name, target):
    target = target.resolve(strict=True)
    location = parent / name
    location.parent.mkdir(exist_ok=True, parents=True)
    if location.is_symlink() and location.resolve() == target:
        return
    location.symlink_to(target)


def stage(root, env):
    os.umask(0o077)
    cache = Path('/dev/shm') / ('kinchord94-' + str(os.getuid()) + '-' +
                               hashlib.sha256(os.fsencode(root)).hexdigest()[:12])
    safe_cache(cache)
    archives = {}
    folders = {}
    for name in ('resources', 'feedback92', 'smooth93', 'recovery93', 'code'):
        folders[name], archives[name] = unpack(root / 'artifacts', name, cache)
    work = folders['code']
    for filename in ('stage94.py', 'tune94.sh'):
        if sha(work / 'scripts' / filename) != sha(root / filename):
            raise ValueError('Bootstrap mismatch: ' + filename)
    for name in ('feedback92', 'smooth93', 'recovery93'):
        relative = 'datasets/alicia_m_' + name
        link(work, relative, folders[name] / relative)
    for name in ('datasets/m1_reference', '.cache/alicia', '.cache/paligemma_tokenizer.model',
                 'outputs/study93/augmented'):
        link(work, name, folders['resources'] / name)
    link(work, '.venv', env)
    link(work, 'weights', root.parent / 'weights')
    link(work, 'pretrained/physics01', root.parent / 'physics01/base01')
    for name in ('home', 'tmp', 'cuda', 'jax'):
        (work / '.cache' / name).mkdir(exist_ok=True)
    receipt = dict(archives=archives, workspace=str(work))
    tmp = root / 'staged.tmp'
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.replace(root / 'staged.json')
    return work


if __name__ == '__main__':
    print(stage(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2])))
