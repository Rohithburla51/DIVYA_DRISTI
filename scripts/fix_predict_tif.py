# fix_predict_tif.py  -- patches 07_export_outputs.py to use chunked writing
from pathlib import Path

script = Path(r"C:\svamitva_ps1\scripts\07_export_outputs.py")
text = script.read_text(encoding="utf-8")

# Find and replace the predict_tif function with a chunked version
old_marker = "def predict_tif("
new_func = '''def predict_tif(model, tif_path, pred_path):
    """
    Reads tif_path in CHUNK_SIZE x CHUNK_SIZE windows.
    Each chunk is predicted independently and written directly to pred_path.
    Never allocates full-TIF arrays -- RAM stays under 2 GB.
    """
    with rasterio.open(tif_path) as src:
        full_h  = src.height
        full_w  = src.width
        src_crs = src.crs
        profile = src.profile.copy()

    log.info(f"  size=({full_w}x{full_h}) crs={src_crs}")

    out_profile = profile.copy()
    out_profile.update(
        count=1, dtype="uint8",
        compress="deflate",
        tiled=True, blockxsize=256, blockysize=256,
        interleave="band",
        nodata=255,
    )
    out_profile.pop("photometric", None)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    y_starts = list(range(0, full_h, CHUNK_SIZE))
    x_starts = list(range(0, full_w, CHUNK_SIZE))
    total    = len(y_starts) * len(x_starts)
    log.info(f"  Chunks: {total}  ({len(x_starts)} cols x {len(y_starts)} rows)")

    t0 = time.time()
    done = 0

    with rasterio.open(tif_path) as src, \\
         rasterio.open(pred_path, "w", **out_profile) as dst:

        for y0 in y_starts:
            for x0 in x_starts:
                y1 = min(y0 + CHUNK_SIZE, full_h)
                x1 = min(x0 + CHUNK_SIZE, full_w)
                cw, ch = x1 - x0, y1 - y0

                win  = Window(col_off=x0, row_off=y0, width=cw, height=ch)
                data = src.read(window=win)

                if data.shape[0] >= 3:
                    rgb = data[:3]
                else:
                    rgb = np.concatenate([data[0:1]] * 3, axis=0)

                if rgb.dtype != np.uint8:
                    rgb = to_uint8(rgb)

                rgb_hwc = rgb.transpose(1, 2, 0)
                pred    = predict_chunk(model, rgb_hwc)   # HxW uint8

                dst.write(pred[np.newaxis, :, :], window=win)

                done += 1
                if done % 5 == 0 or done == total:
                    elapsed = time.time() - t0
                    log.info(f"    chunk [{done}/{total}] {done/total*100:.1f}%  {elapsed:.0f}s elapsed")

    log.info(f"  Prediction raster: {pred_path}")

'''

# Find the start of the old predict_tif function and replace until next def
lines = text.split('\n')
start_idx = None
for i, line in enumerate(lines):
    if line.strip().startswith('def predict_tif('):
        start_idx = i
        break

if start_idx is None:
    print("ERROR: could not find 'def predict_tif(' in script")
    exit(1)

# find next top-level def after predict_tif
end_idx = None
for i in range(start_idx + 1, len(lines)):
    if lines[i].startswith('def ') or lines[i].startswith('class '):
        end_idx = i
        break

if end_idx is None:
    print("ERROR: could not find end of predict_tif function")
    exit(1)

print(f"Replacing lines {start_idx}–{end_idx} (old predict_tif)")
new_lines = lines[:start_idx] + new_func.split('\n') + lines[end_idx:]
script.write_text('\n'.join(new_lines), encoding="utf-8")
print("Done. predict_tif now writes chunk-by-chunk -- no full-TIF RAM allocation.")