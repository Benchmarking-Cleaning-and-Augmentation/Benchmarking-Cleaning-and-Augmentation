"""Restore ordered binary parts and verify every SHA-256 (Python standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',required=True)
    p.add_argument('--parts-dir',type=Path,default=Path('.'))
    p.add_argument('--inventory',type=Path,default=Path(__file__).with_name('downloads.json'))
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    groups=json.loads(args.inventory.read_text())
    item=next((x for x in groups if x['group']==args.group),None)
    if item is None:p.error('Unknown group. Available: '+', '.join(x['group'] for x in groups))
    target=args.out or args.parts_dir/item['file']
    if target.exists():p.error(f'Refusing to overwrite existing file: {target}')
    tmp=target.with_name(target.name+'.restoring')
    total=hashlib.sha256();size=0
    try:
        with tmp.open('xb') as dst:
            for part in item['parts']:
                source=args.parts_dir/part['file']
                assert source.stat().st_size==part['bytes'],f'Size mismatch: {source}'
                h=hashlib.sha256()
                with source.open('rb') as f:
                    while chunk:=f.read(1024*1024):
                        h.update(chunk);total.update(chunk);size+=len(chunk);dst.write(chunk)
                assert h.hexdigest()==part['sha256'],f'SHA-256 mismatch: {source}'
        assert size==item['bytes'],'Restored size mismatch'
        assert total.hexdigest()==item['sha256'],'Restored SHA-256 mismatch'
        tmp.rename(target)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    print(f'OK {target}\nbytes={size}\nsha256={total.hexdigest()}')


if __name__=='__main__':main()
