import os,optuna,time,warnings,sys,json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import xgboost as xgb
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
warnings.filterwarnings("ignore")
# XGBoost + Optuna tuning, always on the full input set given (one model per input file)
#
# Target is either:
#   'SWE' for snow water equivalent (mm)
#   'sde' for snow depth (m)
# Input file is either: 
#   Snowcap only 20 000 locations (Fenno-Scandinavia and Alps)
#   Snowcap + CLMS ~30 000 locations, where CLMS locations are ECAD&EOBS station locations   
#
# Objective: reg:tweedie (log link -> predictions always > 0, handles many zeros)
# split by SNOW SEASON (1 Sep - 31 Aug), label = start year: 2018 -> 2018-09-01..2019-08-31 (winter 2018/19)
# MULTI-OBJECTIVE tuning: minimize valid RMSE AND maximize valid KGE (KGE penalizes too small variability -> high values)
# optuna returns a Pareto front instead of one best trial; final trial is picked with RMSE_TOL below
#
#  use always new optuna tag, an old single-objective study with the same name must not be loaded

startTime = time.time()

variant='cryoscope'
optuna_tag=sys.argv[1]

TARGET='SWE'           # 'SWE' or 'sde'
INPUT='snowcap'        # 'snowcap' or 'snowcap_clms'

data_dir='/home/ubuntu/data/cryoscope/snowmodel/'
mod_dir=f'{data_dir}models'
res_dir=f'{data_dir}results'
optuna_dir='/home/ubuntu/data/ML/' # optuna storage
os.makedirs(mod_dir,exist_ok=True)
os.makedirs(res_dir,exist_ok=True)
os.chdir(optuna_dir)

N_TRIALS=50            # number of optuna trials
N_ESTIMATORS_CAP=1500  # fixed upper bound; early stopping picks the real count
EARLY_STOP=50
SEED=99
VERBOSE_ROUNDS=100     # xgboost prints valid RMSE every this many boosting rounds (0/False to silence)
OBJECTIVE='reg:tweedie'
RMSE_TOL=0.05          # final trial: highest KGE on the Pareto front with RMSE at most 5 % above the front's best RMSE
print('optuna version:',optuna.__version__)  # multi-objective TPE needs optuna >= 3.0
DROP_LATLON=True       # latitude / longitude are read (per-location lag, duplicate check) but are no features
DROP_TIME=True         # no day of year features (doy_sin, doy_cos): the model learns the season from the weather, not the calendar

tgt=TARGET.lower()     # 'swe' / 'sde' in file and study names
unit='mm' if TARGET=='SWE' else 'm'
nosnow_thr=0.1 if TARGET=='SWE' else 0.0001   # "practically zero" prediction: 0.1 mm SWE / 0.1 mm snow depth
name=f'{tgt}_{variant}_{optuna_tag}'           # used in all output file names


# Kling-Gupta efficiency: correlation, variability ratio and bias ratio in one score (1 = perfect)
def kge(o,p):
    o=np.asarray(o,dtype=np.float64).ravel(); p=np.asarray(p,dtype=np.float64).ravel()
    r=np.corrcoef(o,p)[0,1]; a=p.std()/o.std(); b=p.mean()/o.mean()
    return 1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)

# Read in training data (made by merge-snowcap-inputs.py, column names already as the model uses them)
input_files={'snowcap':f'',
             'snowcap_clms':f''}
input_file=input_files[INPUT]

cols_used=['utctime','latitude','longitude',
           'SWE','sde', # snowcap target data (SWE mm, sde m)
           'height','slope','aspect','tcf','tpi','dtw','dto', # static dem and land cover features
           'tp','sf','slhf','str','ssr','sshf','e','ro', # accumulated reanalysis features
           'rsn','stl1','t2','tmax','sd', # instant reanalysis features (sd m of water equivalent)
           't500','t700','t850' # instant pressure level reanalysis features 
           ]

# usecols as a filter so a missing column is reported by the assert instead of a read_csv error
df_input=pd.read_csv(input_file,usecols=lambda c: c in cols_used)
missing=set(cols_used)-set(df_input.columns)
assert not missing, f'columns missing from {input_file}: {sorted(missing)}'

# day of year cosine and sine as columns, only when time features are used (DROP_TIME=False)
df_input['utctime'] = pd.to_datetime(df_input['utctime'])
if not DROP_TIME:
    df_input['doy_cos'] = np.cos(2 * np.pi * df_input['utctime'].dt.dayofyear / 365.25)
    df_input['doy_sin'] = np.sin(2 * np.pi * df_input['utctime'].dt.dayofyear / 365.25)

# lag feature at the SAME location, computed on the continuous series BEFORE the snow-season split:
#   sd_lag1: previous day's sd; NaN if that day is missing
df_input['date']=df_input['utctime'].dt.normalize()
df_input=df_input.sort_values(['latitude','longitude','date']).reset_index(drop=True)
loc=df_input.groupby(['latitude','longitude'],sort=False)
prev_sde=loc['sd'].shift(1)
prev_date=loc['date'].shift(1)
df_input['sd_lag1']=prev_sde.where(df_input['date']-prev_date==pd.Timedelta(days=1))
df_input=df_input.drop(columns='date')
del loc,prev_sde,prev_date
print('duplicate location-days:',int(df_input.duplicated(['latitude','longitude','utctime']).sum()))
print('sd_lag1 NaN fraction:',round(float(df_input['sd_lag1'].isna().mean()),4))

# rows without the chosen target are dropped AFTER the lag (the merge keeps rows where only SWE or only sde exists)
n_before=len(df_input)
df_input=df_input.dropna(subset=[TARGET]).reset_index(drop=True)
print(f'rows with {TARGET}: {n_before} -> {len(df_input)}')

# snow season: Sep-Dec belong to that year's season, Jan-Aug to the previous year's season
SNOW_START_MONTH=9
yr=df_input['utctime'].dt.year; mo=df_input['utctime'].dt.month
df_input['season']=np.where(mo>=SNOW_START_MONTH,yr,yr-1)
# cast every float column to float32 to cut memory; utctime untouched
f32cols=df_input.select_dtypes(include='float').columns
df_input[f32cols]=df_input[f32cols].astype(np.float32)
prin