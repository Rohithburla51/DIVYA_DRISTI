import random
from pathlib import Path

base  = Path(r"C:\svamitva_ps1\splits")
train = open(base / "train.txt").read().splitlines()
val   = open(base / "val.txt").read().splitlines()

random.shuffle(train)
random.shuffle(val)

train = train[:40000]
val   = val[:8000]

open(base / "train.txt", "w").write("\n".join(train))
open(base / "val.txt",   "w").write("\n".join(val))

print(f"Train: {len(train):,}  Val: {len(val):,}")
print("Done — splits updated.")
