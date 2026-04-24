import numpy as np
import rasterio
import geopandas as gpd
from pathlib import Path
from rasterio.transform import array_bounds

print('=== TIF BOUNDS + CRS ===')
tif_dir = Path(r'C:\svamitva_ps1\Training_dataSet_2')
for f in list(tif_dir.glob('*.tif'))[:1]:
    src = rasterio.open(f)
    print('TIF:', f.name)
    print('CRS:', src.crs)
    print('Bounds:', src.bounds)
    print('Shape:', src.width, src.height)
    src.close()

print()
print('=== SHP BOUNDS + CRS ===')
shp_dir = Path(r'C:\svamitva_ps1\reprojected_shp')
for f in list(shp_dir.glob('*.shp')):
    gdf = gpd.read_file(f)
    if len(gdf) > 0:
        print(f.name, '| rows:', len(gdf), '| crs:', gdf.crs, '| bounds:', gdf.total_bounds.tolist())
    else:
        print(f.name, '| EMPTY')

print()
print('=== SHP COLUMNS (check class field) ===')
for f in list(shp_dir.glob('*.shp'))[:3]:
    gdf = gpd.read_file(f)
    print(f.name, '| cols:', gdf.columns.tolist())
    if len(gdf) > 0:
        print('  sample row:', gdf.iloc[0].to_dict())
