"""Portable byte verification only; never trains or evaluates. Python standard library."""
import argparse,hashlib,json,zipfile,time
from pathlib import Path

def verify(path):
    start=time.monotonic()
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('MANIFEST.json'))
        assert len(z.namelist())==len(set(z.namelist())),'duplicate ZIP entries'
        expected={r['archive_path'] for r in manifest['files']}|{'MANIFEST.json','SHA256SUMS.txt'}
        assert set(z.namelist())==expected,'unexpected/missing archive entries'
        for i,r in enumerate(manifest['files'],1):
            h=hashlib.sha256();size=0
            with z.open(r['archive_path']) as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b);size+=len(b)
            assert h.hexdigest()==r['sha256'] and size==r['bytes'],r['archive_path']
        declared=z.read('SHA256SUMS.txt').decode('utf8')
        assert declared==''.join(r['sha256']+'  '+r['archive_path']+'\n' for r in manifest['files'])
    return {'pass':True,'verified_payload_files':len(manifest['files']),'seconds':time.monotonic()-start,'archive':str(Path(path).resolve())}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('zip_path',type=Path);a=ap.parse_args();print(json.dumps(verify(a.zip_path),indent=2))
