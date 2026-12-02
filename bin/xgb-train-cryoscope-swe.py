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
#   'SDE' for snow depth (m)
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

TARGET='SWE'           # 'SWE' or 'SDE'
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
HEATMAP_SEASON=2021    # validation season for the time-ordered SHAP heatmaps (2021 = high-snow winter 2021/22)
HEATMAP_TOP=15         # features shown in the SHAP heatmaps
MONTHLY_TOP=10         # features shown in the SHAP importance by month plot

tgt=TARGET.lower()     # 'swe' / 'sde' in file and study names
unit='mm' if TARGET=='SWE' else 'm'
nosnow_thr=0.1 if TARGET=='SWE' else 0.0001   # "practically zero" prediction: 0.1 mm SWE / 0.1 mm snow depth
name=f'{tgt}_{variant}_{optuna_tag}'           # used in all output file names


# Kling-Gupta efficiency: correlation, variability ratio and bias ratio in one score (1 = perfect)
def kge(o,p):
    o=np.asarray(o,dtype=np.float64).ravel(); p=np.asarray(p,dtype=np.float64).ravel()
    r=np.corrcoef(o,p)[0,1]; a=p.std()/o.std(); b=p.mean()/o.mean()
    return 1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)

# Read in training data (merge-snowcap-inputs.py)
input_files={'snowcap':f'{data_dir}training_inputs/snowcap_xgb_training_input.csv.gz',
             'snowcap_clms':f''}
input_file=input_files[INPUT]
cols_used=['utctime','latitude','longitude',
           'SWE','SDE', # snowcap target data (SWE mm, SDE m)
           'height','slope','aspect','tcf','tpi','dtw','dto', # static dem and land cover features
           'tp','sf','slhf','str','ssr','sshf','e','ro', # accumulated reanalysis features
           'rsn','stl1','t2','tmax','sd', # instant reanalysis features (sd m of water equivalent)
           't500','t700','t850' # instant pressure level reanalysis features 
           ]
df_input=pd.read_csv(input_file,usecols=cols_used)

# day of year cosine and sine as columns
df_input['utctime'] = pd.to_datetime(df_input['utctime'])
if not DROP_TIME:
    df_input['doy_cos'] = np.cos(2 * np.pi * df_input['utctime'].dt.dayofyear / 365.25)
    df_input['doy_sin'] = np.sin(2 * np.pi * df_input['utctime'].dt.dayofyear / 365.25)

# lag feature at the SAME location, computed on the continuous series BEFORE the snow-season split:
#   sd_lag1: previous day's sd; NaN if that day is missing
df_input['date']=df_input['utctime'].dt.normalize()
df_input=df_input.sort_values(['latitude','longitude','date']).reset_index(drop=True)
loc=df_input.groupby(['latitude','longitude'],sort=False)
prev_sd=loc['sd'].shift(1)
prev_date=loc['date'].shift(1)
df_input['sd_lag1']=prev_sd.where(df_input['date']-prev_date==pd.Timedelta(days=1))
df_input=df_input.drop(columns='date')
del loc,prev_sd,prev_date
print('duplicate location-days:',int(df_input.duplicated(['latitude','longitude','utctime']).sum()))
print('sd_lag1 NaN fraction:',round(float(df_input['sd_lag1'].isna().mean()),4))

# rows where the chosen target is missing are dropped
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
print(df_input)

# split by snow season: valid_s is validation, every other season is training
# 2018 = low-snow winter 2018/19, 2021 = high-snow winter 2021/22 -> tuning sees both ends
valid_s=[2018,2021]

target=[TARGET]
predictors_drop=['utctime','season','SWE','SDE']

if DROP_LATLON:
    predictors_drop+=['latitude','longitude']
features=[c for c in df_input.columns if c not in target and c not in predictors_drop]
print(str(len(features))+' features | target:',TARGET,'| input:',INPUT,'| split by snow season, valid:',valid_s,'| time features:','no' if DROP_TIME else 'doy_sin, doy_cos')
print('features:',features)
assert not DROP_LATLON or not {'latitude','longitude'}&set(features), 'latitude / longitude still in features'
assert not DROP_TIME or not {'doy_sin','doy_cos'}&set(features), 'doy_sin / doy_cos still in features'
assert not {'SWE','SDE'}&set(features), 'a snow target is in features'

# Optuna objective
# returns TWO values: valid RMSE (minimize) and valid KGE (maximize)
def objective(trial):
    param = {
        "objective":OBJECTIVE,
        "tweedie_variance_power":trial.suggest_float("tweedie_variance_power", 1.1, 1.9),
        "eval_metric":"rmse",
        "tree_method":"hist",
        "n_estimators":N_ESTIMATORS_CAP,
        "early_stopping_rounds":EARLY_STOP,
        "num_parallel_tree":1,   # fixed: final retrain uses 1, so tune with 1 too
        "max_depth":trial.suggest_int("max_depth", 3, 8),
        "min_child_weight":trial.suggest_int("min_child_weight", 1, 30),
        "gamma":trial.suggest_float("gamma", 0.0, 5.0),
        "subsample":trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "learning_rate":trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
        "reg_alpha":trial.suggest_float("reg_alpha", 1e-9, 1.0, log=True),
        "reg_lambda":trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        "n_jobs":64,
        "random_state":SEED,
    }
    print(f'  [{variant}/{tgt}/{INPUT}] starting trial {trial.number} ...')
    eval_set=[(features_valid,target_valid)]
    xgbr=xgb.XGBRegressor(**param)
    xgbr.fit(features_train,target_train,eval_set=eval_set,verbose=VERBOSE_ROUNDS)
    preds=xgbr.predict(features_valid)
    # Tweedie (log link) can overflow to inf/NaN; a NaN return marks the trial failed and the study continues
    if not np.isfinite(preds).all():
        print(f'  [{variant}/{tgt}/{INPUT}] trial {trial.number}: non-finite predictions, marked failed')
        return float('nan'), float('nan')
    rmse=np.sqrt(mean_squared_error(target_valid,preds))
    k=kge(target_valid.to_numpy(),preds)
    trial.set_user_attr('best_iteration',int(xgbr.best_iteration))
    trial.set_user_attr('std_ratio',float(np.std(preds)/np.std(target_valid.to_numpy()))) # < 1 = too flat, high values underestimated
    print(f'  [{variant}/{tgt}/{INPUT}] trial {trial.number} done: valid RMSE={rmse:.4f}, KGE={k:.4f}, best_iter={xgbr.best_iteration}'
          + ('  <-- near n_estimators cap' if xgbr.best_iteration>=N_ESTIMATORS_CAP-EARLY_STOP else ''))
    return rmse, k


print('\n'+'='*70)
print('variant:',variant,'| target:',TARGET,'| input:',INPUT,'| objective:',OBJECTIVE)

# split to validation and train by snow season
vm=df_input['season'].isin(valid_s).to_numpy()
train_set=df_input[~vm].reset_index(drop=True)
valid_set=df_input[vm].reset_index(drop=True)
if len(train_set)==0 or len(valid_set)==0:
    raise SystemExit('empty train or valid split, check valid_s against the seasons in the input')
train_seasons=sorted(train_set['season'].unique().tolist())
print('  train seasons:',train_seasons,'| valid seasons:',valid_s)

# target/features (these globals are what objective() reads); tune on the FULL df
target_train=train_set[target]
features_train=train_set[features].astype(np.float32)
target_valid=valid_set[target]
features_valid=valid_set[features].astype(np.float32)
print('  train rows',len(features_train),' valid rows',len(features_valid),'(tuning on full train)')

# ---- EDA on train / valid ----
print('  --- EDA: train vs valid ---')
yt=train_set[TARGET].to_numpy(); yv=valid_set[TARGET].to_numpy()
print(f'  {TARGET} stats ({unit})      train        valid')
for nm,fn in [('mean',np.mean),('median',np.median),('p95',lambda a:np.percentile(a,95)),('max',np.max)]:
    print(f'    {nm:<8} {fn(yt):12.3f} {fn(yv):12.3f}')
print(f'    frac0    {(yt==0).mean():12.3f} {(yv==0).mean():12.3f}')
print(f'    snowon   {yt[yt>0].mean():12.3f} {yv[yv>0].mean():12.3f}')
print(f'    valid {TARGET} max {yv.max():.3f} vs train {TARGET} max {yt.max():.3f}'
      + ('  <-- valid exceeds train range' if yv.max()>yt.max() else ''))
print('    months train:', sorted(train_set['utctime'].dt.month.unique().tolist()))
print('    months valid:', sorted(valid_set['utctime'].dt.month.unique().tolist()))
na=features_train.isna().mean().sort_values(ascending=False)
print('    top-5 NaN-fraction features (train):', na.head(5).round(3).to_dict())

plt.figure(figsize=(7,4))
plt.hist(yt[yt>0],bins=60,alpha=0.5,density=True,label='train')
plt.hist(yv[yv>0],bins=60,alpha=0.5,density=True,label='valid')
plt.yscale('log'); plt.xlabel(f'{TARGET} {unit} (snow-on only)'); plt.ylabel('density (log)')
plt.legend(); plt.title(f'{TARGET} distribution {variant} {INPUT}, train vs valid'); plt.tight_layout()
plt.savefig(f'{res_dir}/eda_hist_{name}.png',dpi=120); plt.close()

mth_t=train_set.groupby(train_set['utctime'].dt.month)[TARGET].mean()
mth_v=valid_set.groupby(valid_set['utctime'].dt.month)[TARGET].mean()
plt.figure(figsize=(7,4))
plt.plot(mth_t.index,mth_t.values,'-o',label='train')
plt.plot(mth_v.index,mth_v.values,'-o',label='valid')
plt.xlabel('month'); plt.ylabel(f'mean {TARGET} {unit}'); plt.legend()
plt.title(f'seasonal cycle {variant} {INPUT}, train vs valid'); plt.tight_layout()
plt.savefig(f'{res_dir}/eda_seasonal_{name}.png',dpi=120); plt.close()

# ---- run study (multi-objective: RMSE down, KGE up) ----
study_name=f'xgb-{tgt}-{variant}-{optuna_tag}'
study = optuna.create_study(storage="sqlite:///MLexperiments.sqlite3",
                            study_name=study_name,
                            directions=["minimize","maximize"],load_if_exists=True,
                            sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS, timeout=432000)

print('  finished trials:', len(study.trials))
# Pareto front: trials where no other trial has both lower RMSE and higher KGE
pareto=sorted(study.best_trials,key=lambda t:t.values[0])
if not pareto:
    raise SystemExit('no completed trials')
print('  Pareto front (trial, valid RMSE, valid KGE, std ratio):')
for t in pareto:
    print(f'     {t.number:4d}  {t.values[0]:10.4f}  {t.values[1]:8.4f}  {t.user_attrs.get("std_ratio",np.nan):6.3f}')
pd.DataFrame([{'trial':t.number,'valid_rmse':t.values[0],'valid_kge':t.values[1],
               'std_ratio':t.user_attrs.get('std_ratio',np.nan),'best_iteration':t.user_attrs.get('best_iteration'),**t.params}
              for t in pareto]).to_csv(f'{res_dir}/optuna_pareto_{name}.csv',index=False)

# pick final trial: highest KGE among Pareto trials with RMSE <= best RMSE * (1+RMSE_TOL)
rmse_min=pareto[0].values[0]
ok=[t for t in pareto if t.values[0]<=rmse_min*(1+RMSE_TOL)]
trial=max(ok,key=lambda t:t.values[1])
print(f'  chosen trial {trial.number}: valid RMSE={trial.values[0]:.4f} (front best {rmse_min:.4f}), KGE={trial.values[1]:.4f}  (RMSE_TOL={RMSE_TOL})')
print('  best params:')
for key, value in trial.params.items():
    print('     {}: {}'.format(key, value))

# ---- optuna plots: Pareto front + history of both objectives ----
done=[t for t in study.trials if t.values is not None]
t_num=[t.number for t in done]; t_rmse=[t.values[0] for t in done]; t_kge=[t.values[1] for t in done]
fig,axs=plt.subplots(1,2,figsize=(16,5))
ax=axs[0]
ax.scatter(t_rmse,t_kge,s=15,alpha=0.5,label='trials')
ax.plot([t.values[0] for t in pareto],[t.values[1] for t in pareto],'r-o',ms=4,lw=1,label='Pareto front')
ax.scatter([trial.values[0]],[trial.values[1]],s=120,facecolors='none',edgecolors='k',lw=2,label=f'chosen (trial {trial.number})')
ax.axvline(rmse_min*(1+RMSE_TOL),color='gray',ls=':',lw=1,label=f'RMSE_TOL {RMSE_TOL}')
ax.set_xlabel('valid RMSE'); ax.set_ylabel('valid KGE'); ax.set_title(f'Pareto front ({TARGET} {variant} {INPUT}, {optuna_tag})')
ax.legend(); ax.grid(True,alpha=0.3)
ax=axs[1]
ax.scatter(t_num,t_rmse,s=15,alpha=0.6,color='tab:blue',label='valid RMSE')
ax.plot(t_num,pd.Series(t_rmse).cummin(),color='tab:blue',lw=1.5)
ax.set_xlabel('trial number'); ax.set_ylabel('valid RMSE',color='tab:blue')
ax2=ax.twinx()
ax2.scatter(t_num,t_kge,s=15,alpha=0.6,color='tab:orange',label='valid KGE')
ax2.plot(t_num,pd.Series(t_kge).cummax(),color='tab:orange',lw=1.5)
ax2.set_ylabel('valid KGE',color='tab:orange')
ax.set_title(f'Optuna optimization history ({TARGET} {variant} {INPUT}, {optuna_tag}); lines = best so far')
ax.grid(True,alpha=0.3); plt.tight_layout()
hist_file=f'{res_dir}/optuna_history_{name}'
plt.savefig(hist_file+'.png',dpi=200); plt.savefig(hist_file+'.svg'); plt.close()
print('  optuna Pareto + history ->',hist_file+'.png/.svg')

# ---- retrain final model with the chosen params on the training seasons ----
best=dict(trial.params)   # includes tweedie_variance_power
best.update({"objective":OBJECTIVE,"eval_metric":"rmse","tree_method":"hist",
             "num_parallel_tree":1,"n_estimators":N_ESTIMATORS_CAP,
             "early_stopping_rounds":EARLY_STOP,"n_jobs":64,"random_state":SEED})
final_model=xgb.XGBRegressor(**best)
final_model.fit(features_train,target_train,eval_set=[(features_valid,target_valid)],verbose=VERBOSE_ROUNDS)
best_iter=int(final_model.best_iteration)
print('  best_iteration (actual trees used):',best_iter)
if best_iter>=N_ESTIMATORS_CAP-EARLY_STOP:
    print('  WARNING: best_iteration near N_ESTIMATORS_CAP, consider raising the cap')

# ---- metrics on valid (optimistic: valid drove tuning + early stopping) ----
pred=final_model.predict(features_valid)
yv=valid_set[TARGET].to_numpy()
rmse_all=np.sqrt(mean_squared_error(yv,pred)); mae_all=mean_absolute_error(yv,pred)
bias=float(np.mean(pred-yv)); r2_all=r2_score(yv,pred); kge_all=kge(yv,pred)
mask=yv>0
rmse_snow=np.sqrt(mean_squared_error(yv[mask],pred[mask])); mae_snow=mean_absolute_error(yv[mask],pred[mask])
r2_snow=r2_score(yv[mask],pred[mask])
frac_small_nosnow=float((pred[~mask]<nosnow_thr).mean()) if (~mask).any() else float('nan')
print(f'  VALID  RMSE={rmse_all:.3f}  MAE={mae_all:.3f}  bias={bias:.3f}  R2={r2_all:.3f}  KGE={kge_all:.3f}  (all rows, {unit})')
print(f'  VALID  RMSE={rmse_snow:.3f}  MAE={mae_snow:.3f}  R2={r2_snow:.3f}          (snow-on rows only)')
print(f'  VALID  frac pred<{nosnow_thr}{unit} where obs=0: {frac_small_nosnow:.3f}')

# obs vs pred scatter
n=min(30000,len(yv)); idx=np.random.RandomState(SEED).choice(len(yv),n,replace=False)
plt.figure(figsize=(5,5))
plt.scatter(yv[idx],pred[idx],s=3,alpha=0.3)
lim=max(yv.max(),pred.max())
plt.plot([0,lim],[0,lim],'k--',lw=1)
plt.xlabel(f'observed {TARGET} {unit}'); plt.ylabel(f'predicted {TARGET} {unit}')
plt.title(f'valid obs vs pred ({variant} {INPUT}, {optuna_tag})'); plt.tight_layout()
plt.savefig(f'{res_dir}/valid_scatter_{name}.png',dpi=120); plt.close()

# ---- save model + hyperparameters + context ----
model_path=f'{mod_dir}/mdl_{name}.json'
final_model.save_model(model_path)
print('  saved model ->',model_path)

hp_out=dict(trial.params)   # includes tweedie_variance_power
hp_out.update({"objective":OBJECTIVE,"eval_metric":"rmse","tree_method":"hist",
               "num_parallel_tree":1,"variant":variant,"target":TARGET,"unit":unit,"input":INPUT,
               "n_estimators_earlystop":best_iter,
               "n_features":len(features),"features":features,"drop_latlon":DROP_LATLON,"drop_time":DROP_TIME,
               "split_by":"snowseason","snow_start_month":SNOW_START_MONTH,
               "train_seasons":train_seasons,"valid_seasons":valid_s,
               "tuning":"multi-objective (min valid RMSE, max valid KGE)","rmse_tol":RMSE_TOL,
               "n_trials":N_TRIALS,
               "chosen_trial":trial.number,"chosen_trial_rmse":trial.values[0],"chosen_trial_kge":trial.values[1],
               "pareto_size":len(pareto),
               "valid_rmse_all":float(rmse_all),"valid_mae_all":float(mae_all),"valid_r2_all":float(r2_all),
               "valid_kge_all":float(kge_all),
               "valid_bias":bias,"valid_rmse_snowon":float(rmse_snow),
               "valid_mae_snowon":float(mae_snow),"valid_r2_snowon":float(r2_snow),
               "valid_frac_pred_small_obs0":frac_small_nosnow,"nosnow_thr":nosnow_thr,
               "input_file":os.path.basename(input_file),
               "study_name":study_name})
hp_path=f'{mod_dir}/hyperparams_{name}.json'
with open(hp_path,'w') as f:
    json.dump(hp_out,f,indent=2)
print('  saved hyperparams ->',hp_path)

# built-in gain importance
gain=final_model.get_booster().get_score(importance_type='gain')
pd.DataFrame([(k,gain.get(k,0.0)) for k in features],columns=['feature','gain']
            ).sort_values('gain',ascending=False
            ).to_csv(f'{res_dir}/gain_importance_{name}.csv',index=False)

# ---- SHAP (TreeExplainer) on a sample of valid ----
# NOTE: with reg:tweedie (log link) SHAP values are in log(target) margin units, not mm / m;
# contributions combine multiplicatively on the target scale
ns=min(20000,len(features_valid))
shap_X=features_valid.sample(n=ns,random_state=SEED)
explainer=shap.TreeExplainer(final_model)
shap_values=explainer.shap_values(shap_X)

shap.summary_plot(shap_values,shap_X,max_display=25,show=False)
plt.title(f'SHAP (log-{TARGET} margin) {variant} {INPUT}')
plt.tight_layout(); plt.savefig(f'{res_dir}/shap_beeswarm_{name}.png',dpi=120); plt.close()

shap.summary_plot(shap_values,shap_X,plot_type='bar',max_display=25,show=False)
plt.title(f'mean |SHAP| (log-{TARGET} margin) {variant} {INPUT}')
plt.tight_layout(); plt.savefig(f'{res_dir}/shap_bar_{name}.png',dpi=120); plt.close()

shap_imp=pd.DataFrame({'feature':features,
                       'mean_abs_shap':np.abs(shap_values).mean(axis=0)}
                     ).sort_values('mean_abs_shap',ascending=False)
shap_imp.to_csv(f'{res_dir}/shap_importance_{name}.csv',index=False)

for feat in shap_imp['feature'].head(4):
    shap.dependence_plot(feat,shap_values,shap_X,show=False)
    plt.title(f'SHAP dependence (log-{TARGET} margin): {feat}')
    plt.tight_layout()
    plt.savefig(f'{res_dir}/shap_dep_{feat}_{name}.png',dpi=120); plt.close()

# ---- SHAP importance by month: how the drivers shift through the snow season (all validation samples) ----
# left: mean |SHAP| per month for the top features, right: share of the total |SHAP| per month (rest summed as 'other')
month_order=[9,10,11,12,1,2,3,4,5,6,7,8]
month_names=['Sep','Oct','Nov','Dec','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug']
abs_sv=pd.DataFrame(np.abs(shap_values),columns=features)
abs_sv['month']=valid_set.loc[shap_X.index,'utctime'].dt.month.to_numpy()
mon_imp=abs_sv.groupby('month')[features].mean().reindex(month_order)
mon_imp.insert(0,'n_samples',abs_sv.groupby('month').size().reindex(month_order).to_numpy())
mon_imp.to_csv(f'{res_dir}/shap_importance_by_month_{name}.csv')
top_m=shap_imp['feature'].head(MONTHLY_TOP).tolist()
x=np.arange(len(month_order))
colors=plt.cm.tab20(np.linspace(0,1,20))[:len(top_m)]
fig,axs=plt.subplots(1,2,figsize=(17,5.5))
ax=axs[0]
for f,c in zip(top_m,colors):
    ax.plot(x,mon_imp[f].to_numpy(),'-o',ms=3,color=c,label=f)
ax.set_xticks(x); ax.set_xticklabels(month_names); ax.set_ylabel(f'mean |SHAP| (log-{TARGET} margin)')
ax.set_title(f'SHAP importance by month, top {MONTHLY_TOP} ({variant} {INPUT})'); ax.grid(True,alpha=0.3)
ax=axs[1]
share=mon_imp[top_m].div(mon_imp[features].sum(axis=1),axis=0)
bottom=np.zeros(len(month_order))
for f,c in zip(top_m,colors):
    ax.bar(x,share[f].to_numpy(),bottom=bottom,color=c,label=f); bottom+=share[f].to_numpy()
ax.bar(x,1-bottom,bottom=bottom,color='lightgray',label='other')
ax.set_xticks(x); ax.set_xticklabels(month_names); ax.set_ylim(0,1); ax.set_ylabel('share of total |SHAP|')
ax.set_title(f'share of total |SHAP| by month ({variant} {INPUT})')
ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=8)
plt.tight_layout(); plt.savefig(f'{res_dir}/shap_by_month_{name}.png',dpi=150,bbox_inches='tight'); plt.close()
print('  SHAP importance by month ->',f'{res_dir}/shap_by_month_{name}.png')

# ---- SHAP heatmap, clustered: samples with similar explanations side by side (regimes) ----
expl=explainer(shap_X.iloc[:2000])
shap.plots.heatmap(expl,max_display=HEATMAP_TOP,show=False)
plt.title(f'SHAP heatmap (log-{TARGET} margin) {variant} {INPUT}')
plt.tight_layout(); plt.savefig(f'{res_dir}/shap_heatmap_{name}.png',dpi=120); plt.close()

# ---- SHAP heatmaps through one validation season, time-ordered, for representative locations ----
# per region (alps lat < 50, scandi lat >= 50) the locations whose season peak is closest to the median and the 90th percentile peak
# top panel: observed vs predicted, below: SHAP of the top features day by day
# colour scale clipped at the 98th percentile of |SHAP| so sd / sd_lag1 saturate instead of washing out the weather features
top_feats=shap_imp['feature'].head(HEATMAP_TOP).tolist()
top_idx=[features.index(f) for f in top_feats]
vs=valid_set[valid_set['season']==HEATMAP_SEASON]
peak=vs.groupby(['latitude','longitude'])[TARGET].max().reset_index()
peak['region']=np.where(peak['latitude']<50,'alps','scandi')
picks=[]
for region in ['scandi','alps']:
    sub=peak[(peak['region']==region)&(peak[TARGET]>0)]
    if sub.empty:
        continue
    for q,lab in [(0.5,'median'),(0.9,'p90')]:
        row=sub.iloc[(sub[TARGET]-sub[TARGET].quantile(q)).abs().argmin()]
        picks.append((region,lab,row['latitude'],row['longitude']))

for region,lab,lat,lon in picks:
    rows=vs[(vs['latitude']==lat)&(vs['longitude']==lon)].sort_values('utctime')
    sv=explainer.shap_values(features_valid.loc[rows.index])[:,top_idx].T
    vmax=np.nanpercentile(np.abs(sv),98)
    x=np.arange(len(rows))
    fig,(a1,a2)=plt.subplots(2,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[1,3]})
    a1.plot(x,rows[TARGET].to_numpy(),'k',lw=1.5,label='SNOWCAP')
    a1.plot(x,pred[rows.index],color='tab:red',lw=1.2,label='model')
    a1.set_ylabel(f'{TARGET} {unit}'); a1.legend(loc='upper left'); a1.grid(True,alpha=0.3)
    m=a2.pcolormesh(np.arange(len(rows)+1),np.arange(len(top_feats)+1),sv,cmap='RdBu_r',vmin=-vmax,vmax=vmax)
    a2.set_yticks(np.arange(len(top_feats))+0.5); a2.set_yticklabels(top_feats); a2.invert_yaxis()
    month_start=np.where(rows['utctime'].dt.day.to_numpy()==1)[0]
    a2.set_xticks(month_start); a2.set_xticklabels(rows['utctime'].dt.strftime('%b').to_numpy()[month_start])
    fig.colorbar(m,ax=[a1,a2],label=f'SHAP (log-{TARGET} margin), clipped at 98th pct',shrink=0.6)
    a1.set_title(f'{region} {lab} location ({lat:.3f}N {lon:.3f}E, {rows["height"].iloc[0]:.0f} m), season {HEATMAP_SEASON}/{HEATMAP_SEASON+1}, {variant} {INPUT}')
    plt.savefig(f'{res_dir}/shap_heatmap_season_{region}_{lab}_{name}.png',dpi=150,bbox_inches='tight'); plt.close()
    print(f'  SHAP season heatmap: {region} {lab} {lat:.3f}N {lon:.3f}E')
print('  SHAP + plots ->',f'{res_dir}/*_{name}.*')

executionTime=(time.time()-startTime)
print('\nTotal execution time in minutes: %.2f'%(executionTime/60))