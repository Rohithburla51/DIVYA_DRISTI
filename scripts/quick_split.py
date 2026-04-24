import random
from pathlib import Path

patch_dir = Path(r'C:\svamitva_ps1\patches\images')
stems = [f.stem for f in sorted(patch_dir.glob('*.png'))]
random.shuffle(stems)
split = int(0.8 * len(stems))
Path(r'C:\svamitva_ps1\splits').mkdir(exist_ok=True)
open(r'C:\svamitva_ps1\splits\train.txt','w').write('\n'.join(stems[:split]))
open(r'C:\svamitva_ps1\splits\val.txt','w').write('\n'.join(stems[split:]))
print(f'Train: {split:,}  Val: {len(stems)-split:,}  Total: {len(stems):,}')
