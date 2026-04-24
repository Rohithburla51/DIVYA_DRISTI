import numpy as np
from pathlib import Path
from PIL import Image

mask_dir = Path(r'C:\svamitva_ps1\augmented\masks')
files = list(mask_dir.glob('*.png'))[:500]
all_classes = set()
for f in files:
    m = np.array(Image.open(f))
    all_classes.update(np.unique(m).tolist())
print('Classes found in masks:', sorted(all_classes))
