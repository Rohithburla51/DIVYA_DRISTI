from pathlib import Path
p = Path(r'C:\svamitva_ps1\PB_training_dataSet_shp_file')
print('All files:')
for f in sorted(p.iterdir()):
    print(' ', f.name)
