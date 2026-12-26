"""Pin F against the offline four-card preflight, locally on the 5090."""
from pathlib import Path
import json,base64,google_crc32c,hashlib,os
read=lambda p:json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,reason):
    if not ok:raise RuntimeError(str(reason))
def save(p,d):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
OLD='pretrained/physics01/best.msgpack'
NEW='checkpoints/retain97/best.msgpack'
PHYS={'old':OLD,'new':NEW}
REF=read('original94.json')
HASH={OLD:REF['weights']['physics'],NEW:'08fc03e08132e9a9ffacc37d9003d45425dabec8c1f3cab89a1bd07687477f1b','outputs/study93/augmented/best.msgpack':REF['weights']['extra'],'weights/pi05_base/params/_METADATA':REF['weights']['base'],'.cache/paligemma_tokenizer.model':REF['weights']['tokenizer'],'datasets/alicia_m_recovery93/manifest.json':'5f746beb9e0d823e5ba9fe7d86c3661fb8282f110229e9c9b38a985862f75467','datasets/alicia_m_smooth93/manifest.json':REF['data']['smooth93']['manifest']}
def quick():
    for p,d in HASH.items():
        require(digest(p)==d,p)
def main():
    quick()
    files=[r for r in read('weights/pi05_base.manifest.json') if r['name'].startswith('checkpoints/pi05_base/params/')]
    require(len(files)==20 and sum(int(r['size']) for r in files)==REF['weights']['bytes'],'base')
    for r in files:
        p=Path('weights')/r['name'].removeprefix('checkpoints/')
        require(p.stat().st_size==int(r['size']),p)
        h=google_crc32c.Checksum()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        require(base64.b64encode(h.digest()).decode()==r['crc32c'],p)
    print('20 base files checked',flush=True)
    from route_a.preflight94 import inspect_data
    from route_a.queue94 import profile
    x,_=inspect_data('smooth93',True)
    require(x==REF['data']['recovery93'],'changed schedule')
    require(profile('F',4)==REF['plans']['4']['F'],'F plan')
    for r in read('datasets/alicia_m_smooth93/manifest.json')['episodes']:
        for folder,key in [('episodes','sha256'),('loads','load_sha256')]:
            p=Path('datasets/alicia_m_smooth93')/folder/(r['id']+'.npz')
            require(digest(p)==r[key],p)
    save('logs/verified.json',dict(files=HASH,plan=profile('F',4),dataset=x,base_crc=20))
    print('VERIFIED FULL F',flush=True)
if __name__=='__main__':main()
