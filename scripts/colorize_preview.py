import rasterio
import numpy as np
from PIL import Image
from pathlib import Path

COG_DIR     = Path(r"C:\svamitva_ps1\outputs\cog")
PREVIEW_DIR = Path(r"C:\svamitva_ps1\outputs\previews")
PREVIEW_DIR.mkdir(exist_ok=True)

# class ID -> RGB color
COLORS = {
    0:  (30,  30,  30),   # background  -- dark grey
    1:  (255, 60,  60),   # building    -- red
    2:  (255, 220, 0),    # road        -- yellow
    3:  (0,   120, 255),  # water       -- blue
    4:  (255, 140, 0),    # bridge      -- orange
    5:  (0,   180, 0),    # tree        -- green
    6:  (200, 0,   200),  # vehicle     -- purple
    7:  (0,   220, 220),  # drain       -- cyan
    8:  (180, 180, 100),  # open_land   -- khaki
    9:  (255, 0,   150),  # structure   -- pink
    10: (255, 255, 255),  # boundary    -- white
}

for cog_path in sorted(COG_DIR.glob("*_cog.tif")):
    print(f"Processing {cog_path.name} ...")
    with rasterio.open(cog_path) as src:
        pred = src.read(1)

    # downsample 8x for preview (so 30k x 30k becomes ~4k x 4k)
    pred_small = pred[::8, ::8]
    H, W = pred_small.shape

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id, color in COLORS.items():
        mask = pred_small == cls_id
        rgb[mask] = color

    out_path = PREVIEW_DIR / (cog_path.stem.replace("_cog", "_preview") + ".png")
    Image.fromarray(rgb).save(out_path)
    print(f"  Saved: {out_path.name}")

print(f"\nAll previews saved to: {PREVIEW_DIR}")