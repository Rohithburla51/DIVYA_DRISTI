import rasterio
import numpy as np

cog = r"C:\svamitva_ps1\outputs\cog\KARTARPUR_AMRITSAR_37842_ORTHO_cog.tif"
names = ["background","building","road","water","bridge","tree","vehicle","drain","open_land","structure","boundary"]

with rasterio.open(cog) as src:
    d = src.read(1)
    vals, counts = np.unique(d, return_counts=True)
    for v, c in zip(vals, counts):
        print(f"  class {v:2d} ({names[v]:<12}): {c:>10,} px  ({c/d.size*100:.2f}%)")