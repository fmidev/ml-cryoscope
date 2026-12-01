import os, sys, glob
import pandas as pd

# merge SNOWCAP inputs (training or validation): SNOWCAP swe/sde + static features + reanalysis
# usage: python merge-snowcap-inputs.py training | validation

TAG = sys.argv[1] if len(sys.argv) > 1 else ''
if TAG not in ('training', 'validation'):
    raise SystemExit('usage: python merge-snowcap-inputs.py training | validation')

path = f'/home/ubuntu/data/cryoscope/snowmodel/{TAG}_inputs/'

# SWE and snow depth from SNOWCAP (Scandinavia swe already in mm from the fetch)
snowcap_input = f'{path}SNOWCAP_swe_sde_scandi_alps_{TAG}.csv'
df_merged = pd.read_csv(snowcap_input, dtype={'latitude': str, 'longitude': str})
# rows without any target are dropped
df_merged = df_merged.dropna(subset=['swe', 'sde'], how='all')
df_merged['utctime'] = pd.to_datetime(df_merged['utctime'])
print(df_merged)

# static features: DTM_height, DTM_slope, DTM_aspect, fch_2021, tpi, dtw, dto
dem_name = 'snowcap-dem-20000.txt' if TAG == 'training' else 'snowcap-dem-validation-20000.txt'
dem_input = f'{path}{dem_name}' if os.path.exists(f'{path}{dem_name}') else f'{path}dem/{dem_name}'
df_dem = pd.read_csv(dem_input, dtype={'latitude': str, 'longitude': str})
df_merged = pd.merge(df_merged, df_dem, on=['latitude', 'longitude'], how='inner')
print(df_merged)
print('static features added from', dem_input)

'''# reanalysis: one file per feature and location batch, batches stacked first
# names: <product>_<feature>_snowcap_scandi_alps_<Y>-<X>_<start>-<end>_daily.csv
files = sorted(glob.glob(f'{path}reanalysis/*_snowcap_scandi_alps_*_daily.csv'))
features = {}
for f in files:
    product, feat = os.path.basename(f).split('_')[:2]
    features.setdefault((product, feat), []).append(f)

for (product, feat), batch_files in features.items():
    df_feat = pd.concat([pd.read_csv(f, dtype={'latitude': str, 'longitude': str}) for f in batch_files],
                        ignore_index=True)
    df_feat['utctime'] = pd.to_datetime(df_feat['utctime'])
    n_before = len(df_merged)
    df_merged = pd.merge(df_merged, df_feat, on=['utctime', 'latitude', 'longitude'], how='inner')
    print(f'{product} {feat}: {len(batch_files)} batch files, rows {n_before} -> {len(df_merged)}')

print(df_merged)
print(df_merged.columns.tolist())

out = f'{path}snowcap_inputs_scandi_alps_{TAG}.csv.gz'
df_merged.to_csv(out, index=False)
print('saved to', out)
'''