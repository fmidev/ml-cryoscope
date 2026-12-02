import os, sys, glob
import pandas as pd
import numpy as np

# merge SNOWCAP inputs (training or validation): SNOWCAP swe/sde + static features + tcf + reanalysis
# usage: python merge-snowcap-inputs.py training | validation
# output: <TAG>_inputs/snowcap_xgb_<TAG>_input.csv.gz
# column names are written as the model uses them (SWE, height, slope, aspect; reanalysis features keep their fetch names)

TAG = sys.argv[1] if len(sys.argv) > 1 else ''
if TAG not in ('training', 'validation'):
    raise SystemExit('usage: python merge-snowcap-inputs.py training | validation')

path = f'/home/ubuntu/data/cryoscope/snowmodel/{TAG}_inputs/'
keys = ['utctime', 'latitude', 'longitude']

# SWE and snow depth from SNOWCAP
# SWE in mm (fixed scandinavia swe from m -> mm in ts-snowcap.py)
# sde in m
snowcap_input = f'{path}SNOWCAP_swe_sde_scandi_alps_{TAG}.csv'
df_merged = pd.read_csv(snowcap_input, dtype={'latitude': str, 'longitude': str})
df_merged = df_merged.rename(columns={'swe': 'SWE'})
# rows without any target are dropped
df_merged = df_merged.dropna(subset=['SWE', 'sde'], how='all')
# change negative SWE values to 0.0 
df_merged['SWE'] = df_merged['SWE'].clip(lower=0.0)
df_merged['sde'] = df_merged['sde'].clip(lower=0.0)
df_merged = df_merged.rename(columns={'sde': 'SDE'}) # easier to separate from reanalysis features
df_merged['utctime'] = pd.to_datetime(df_merged['utctime'])
print(df_merged)

# static features: height, slope, aspect (DTM_* in the dem file), fch_2021, tpi, dtw, dto
dem_name = 'snowcap-dem-20000.txt' if TAG == 'training' else 'snowcap-dem-validation-20000.txt'
dem_input = f'{path}{dem_name}' if os.path.exists(f'{path}{dem_name}') else f'{path}dem/{dem_name}'
df_dem = pd.read_csv(dem_input, dtype={'latitude': str, 'longitude': str})
df_dem = df_dem.rename(columns={'DTM_height': 'height', 'DTM_slope': 'slope', 'DTM_aspect': 'aspect'})
# turn nan codes to actual nan values
df_dem = df_dem.replace([-9999, -99999, -999], np.nan)
df_merged = pd.merge(df_merged, df_dem, on=['latitude', 'longitude'], how='inner')
print(df_merged)
print('static features added from', dem_input)

# TCF tree cover fraction (scandi and alps concatenated beforehand)
# years outside the TCF years reuse the nearest TCF year (years > 2021 reuse 2021)
tcf_input = f'{path}snow_scandi_alps_tcf_{TAG}.csv.gz'
df_tcf = pd.read_csv(tcf_input)
df_tcf['latitude'] = df_tcf['latitude'].round(6).astype(str)
df_tcf['longitude'] = df_tcf['longitude'].round(6).astype(str)
df_tcf = df_tcf.replace([-9999, -99999, -999], np.nan)
df_tcf = df_tcf.rename(columns={'year': 'year_tcf'})

df_merged['year_tcf'] = df_merged['utctime'].dt.year.clip(lower=df_tcf['year_tcf'].min(), upper=df_tcf['year_tcf'].max())
# left merge: all swe/sde rows kept, tcf is nan where there is no tcf value
df_merged = pd.merge(df_merged, df_tcf, on=['year_tcf', 'latitude', 'longitude'], how='left').drop(columns='year_tcf')
print(df_merged)
print(f'tcf added from {tcf_input}')

# reanalysis features
reanalysis_path = f'{path}reanalysis/'
reanalysis = [('ERA5+L', 'e'), ('ERA5+L', 'ro'), ('ERA5+L', 'rsn'), ('ERA5+L', 'sd'), ('ERA5+L', 'sf'),
              ('ERA5+L', 'slhf'), ('ERA5+L', 'sshf'), ('ERA5+L', 'ssr'), ('ERA5+L', 'stl1'), ('ERA5+L', 'str'),
              ('ERA5+L', 't2'), ('ERA5+L', 'tmax'), ('ERA5+L', 'tp'),
              ('ERA5', 't500'), ('ERA5', 't700'), ('ERA5', 't850')]

for product, feat in reanalysis:
    f = f'{reanalysis_path}{product}_{feat}_snowcap_scandi_alps_0-20000_20150830-20240901_daily.csv.gz'
    df_feat = pd.read_csv(f, dtype={feat: np.float32})
    df_feat['utctime'] = pd.to_datetime(df_feat['utctime'])
    # server coordinates can have float noise, round like the tcf keys
    df_feat['latitude'] = df_feat['latitude'].round(6).astype(str)
    df_feat['longitude'] = df_feat['longitude'].round(6).astype(str)
    n_dup = df_feat.duplicated(keys).sum()
    if n_dup:
        print(f'WARNING: {product} {feat}: {n_dup} duplicate rows, first kept')
        df_feat = df_feat.drop_duplicates(keys)
    n_before = len(df_merged)
    df_merged = pd.merge(df_merged, df_feat, on=keys, how='left')
    print(df_merged)
    del df_feat
    print(f'{product} {feat}: rows {n_before} -> {len(df_merged)}, nan fraction {df_merged[feat].isna().mean():.3f}')

print(df_merged)
print(df_merged.columns.tolist())

out = f'{path}snowcap_xgb_{TAG}_input.csv.gz'
df_merged.to_csv(out, index=False)
print('saved to', out)