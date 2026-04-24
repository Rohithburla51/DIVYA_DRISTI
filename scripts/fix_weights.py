import numpy as np
from pathlib import Path
from PIL import Image
import json, time

BASE = Path(r'C:\svamitva_ps1')
MSK_DIR = BASE / 'patches' / 'masks'
TRAIN_TXT = BASE / 'splits' / 'train.txt'
NUM_CLASSES = 11

stems = open(TRAIN_TXT).read().splitlines()
print(f'Scanning {len(stems):,} masks...')
freq = np.zeros(NUM_CLASSES, dtype=np.int64)
done = 0
for i,s in enumerate(stems):
    p = MSK_DIR / f'{s}.png'
    if not p.exists(): continue
    m = np.clip(np.array(Image.open(p)), 0, NUM_CLASSES-1)
    for c in range(NUM_CLASSES): freq[c] += int(np.sum(m==c))
    done += 1
    if (i+1)%10000==0: print(f'  {i+1:,}/{len(stems):,}...')
total = int(freq.sum())
print(f'Done: {done:,} masks, {total:,} pixels')
for c in range(NUM_CLASSES): print(f'  [{c}] {freq[c]:,}  {100*freq[c]/total:.4f}%')
present = freq > 0
fn = np.where(present, freq/total, 0.0)
med = float(np.median(fn[present]))
w = np.where(present, med/np.where(present,fn,1.0), 0.0)
CLASS_NAMES = {0:'background',1:'building',2:'road',3:'waterbody',4:'bridge',5:'tree',6:'vehicle',7:'drain',8:'open_land',9:'structure',10:'boundary'}
out = {'num_classes':NUM_CLASSES,'class_names':CLASS_NAMES,'recommended':'median_frequency','weights':{'median_frequency':w.tolist()}}
json.dump(out, open(BASE/'class_weights.json','w'), indent=2)
print('Saved class_weights.json')
print('Weights:', w.tolist())
