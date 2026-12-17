import argparse
import os
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=Path, default=Path(os.environ.get('MATH_MEME_DATASET_ZIP', ROOT / 'data/archive.zip')))
args = parser.parse_args()
with zipfile.ZipFile(args.dataset) as archive:
    images = sorted(n for n in archive.namelist() if re.fullmatch(r'math_meme_\d+\.jpg', n))
    assert images, 'No math_meme_*.jpg images in the archive'
    sample = images[0]
    result = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '11'], input=archive.read(sample), capture_output=True, check=True)
print('images:', len(images))
print('sample:', sample)
print('OCR characters:', len(result.stdout.decode('utf-8', errors='replace').strip()))
