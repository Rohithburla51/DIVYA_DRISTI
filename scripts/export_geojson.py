import geopandas as gpd
from pathlib import Path
import json

GPKG_DIR  = Path(r"C:\svamitva_ps1\outputs\gpkg")
OUT_DIR   = Path(r"C:\svamitva_ps1\outputs\geojson")
OUT_DIR.mkdir(exist_ok=True)

LAYERS = ["building", "road", "waterbody", "structure"]

for gpkg in sorted(GPKG_DIR.glob("*.gpkg")):
    stem = gpkg.stem
    out  = {}
    for layer in LAYERS:
        try:
            gdf = gpd.read_file(gpkg, layer=layer)
            gdf = gdf.to_crs("EPSG:4326")          # always WGS84 for browser
            gdf = gdf[gdf.geometry.notnull()]
            # simplify to reduce file size for browser
            gdf["geometry"] = gdf.geometry.simplify(0.0000005)
            out[layer] = json.loads(gdf.to_json())
            print(f"  {stem} / {layer}: {len(gdf)} polygons")
        except Exception as e:
            out[layer] = {"type":"FeatureCollection","features":[]}
            print(f"  {stem} / {layer}: skipped ({e})")

    out_path = OUT_DIR / f"{stem}.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved: {out_path.name}\n")

print("Done. GeoJSON files ready.")