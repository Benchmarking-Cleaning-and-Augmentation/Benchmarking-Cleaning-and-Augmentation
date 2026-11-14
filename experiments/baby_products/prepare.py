"""Download official splits and preserve the exact per-branch method sources."""
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get('BABY_EXPERIMENT_DIR', str(ROOT/'runs/baby_products'))).resolve()
RAW = ROOT/'data/raw/amazon/baby_products_last_out'
DATA = ROOT/'data/amazon_baby_products'
URL = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/last_out_w_his'


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'valid', 'test']:
        path = RAW/f'Baby_Products.{split}.csv.gz'
        if not path.exists():
            part = path.with_suffix(path.suffix+'.part')
            subprocess.run(['curl', '--fail', '--location', '--connect-timeout', '20',
                            '--max-time', '600', '--output', str(part), f'{URL}/{path.name}'], check=True)
            with gzip.open(part, 'rb') as f:
                while f.read(1024*1024): pass
            part.replace(path)
    if not (DATA/'meta.json').exists():
        subprocess.run([sys.executable, str(ROOT/'src/prepare_presplit.py'),
                        '--train', str(RAW/'Baby_Products.train.csv.gz'),
                        '--valid', str(RAW/'Baby_Products.valid.csv.gz'),
                        '--test', str(RAW/'Baby_Products.test.csv.gz'),
                        '--out', str(DATA)], check=True, cwd=ROOT)
    sources = json.loads(Path(__file__).with_name('sources.json').read_text())
    for branch, commit in sources.items():
        dest = BASE/'code'/branch.replace('/', '_')
        marker = dest/'COMMIT'
        if marker.exists():
            if marker.read_text().strip() != commit:
                raise RuntimeError(f'Source revision mismatch: {dest}')
            continue
        if subprocess.run(['git', 'cat-file', '-e', commit], cwd=ROOT, capture_output=True).returncode:
            subprocess.run(['git', 'fetch', 'origin', commit], cwd=ROOT, check=True)
        archive = subprocess.check_output(['git', 'archive', commit, 'src', 'config', 'run_grid.py', 'README.md'], cwd=ROOT)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(dest, filter='data')
        marker.write_text(commit+'\n')
    print(f'Data: {DATA}\nExperiment outputs: {BASE}')


if __name__ == '__main__':
    main()
