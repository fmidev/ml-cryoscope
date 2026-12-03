import os,sys,json,time,glob,warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import xgboost as xgb
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
warnings.filterwarnings("ignore")
# Results from a SAVED model of xgb-train-cryoscope-swe.py, without retraining:
# loads models/mdl_<swe|sde>_cryoscope_<tag>.json and its hyperparams json, rebuilds the same tuning validation split
# (same input file, same preprocessing, same valid seasons) and draws the result figures again into results/
# with the same file names as the training script, so SnowLook shows the new versions.
#
# usage: python xgb-results-cryoscope.py <optuna_tag> [part ...]
#        parts: metrics scatter shap month heatmap season   (default: all)
#        e.g. python xgb-results-cryoscope.py SWE-snowcap season    only the time-ordered SHAP season heatmaps
#
# season heatmaps: days without snow (observed and predicted both below SNOW_THR) are grey, and the colour limit is the
# 98th percentile of |SHAP| on snow days only, so the snow-free months no longer set the scale (tweedie log link
# gives large negative SHAP values when pushing towards zero)

startTime=time.time()

if len(sys.argv)<2: raise SystemExit(__doc__ or 'usage: python xgb-results-cryoscope.py <optuna_tag> [metrics scatter shap month heatmap season]')
optuna_tag=sys.argv[1]
ALL_PARTS=['metrics','scatter','shap','month','heatmap','season']
parts=sys.argv[2:] or ALL_PARTS
bad=[p for p in parts if p not in ALL_PARTS]
if bad: raise SystemExit(f'unknown parts {bad}; parts: {ALL_PARTS}')

variant='cryoscope'
data_dir='/home/ubuntu/data/cryoscope/snowmodel/'
mod_dir=f'{data_dir}models'
res_dir=f'{data_dir}results'
inp_dir=f'{data_dir}training_inputs'
os.makedirs(res_dir,exist_ok=True)

SEED=99                # same as in training: same SHAP sample and same scatter sample
HEATMAP_SEASON=2021    # validation season for the time-ordered SHAP heatmaps (2021 = high-snow winter 2021/22)
HEATMAP_TOP=15         # features shown in the SHAP heatmaps
MONTHLY_TOP=10         # features shown in the SHAP importance by month plot
SNOW_THR={'SWE':1.0,'SDE':0.01}   # snow day in the season heatmaps: observed or predicted at least this (mm / m)
CLIP_PCT=98            # season heatmap colour limit: this percentile of |SHAP| on snow days

# ---- model and hyperparams ----
found=[t for t in ('swe','sde') if os.path.exists(f'{mod_dir}/mdl_{t}_{variant}_{optuna_tag}.json')]
if not found: raise SystemExit(f'no {mod_dir}/mdl_<swe|sde>_{variant}_{optuna_tag}.json')
if len(found)>1: raise SystemExit(f'tag {optuna_tag} exists for both {found}; give the SWE and SDE runs different tags')
tgt=found[0]
name=f'{tgt}_{variant}_{optuna_tag}'
with open(f'{mod_dir}/hyperparams_{name}.json') as f: hp=json.load(f)
model=xgb.XGBRegressor(); model.load_model(f'{mod_dir}/mdl_{name}.json')
features=list(model.get_booster().feature_names or hp['features'])
TARGET=hp.get('target',tgt.upper()); unit=hp.get('unit','mm' if TARGET=='SWE' else 'm')
INPUT=hp.get('input','snowcap'); valid_s=list(hp['valid_seasons'])
nosnow_thr=hp.get('nosnow_thr',0.1 if TARGET=='SWE' else 0.0001)
snow_thr=SNOW_THR[TARGET]
input_file=f"{inp_dir}/{hp['input_file']}"
print(f'model {name}: target {TARGET} ({unit}), input {INPUT}, {len(features)} features, valid seasons {valid_s}')
print('parts:',parts)

# ---- read and preprocess exactly as in training ----
lag=[f for f in features if f.endswith('_lag1')]
time_feats=[f for f in features if f in ('doy_sin','doy_cos')]
cols=sorted({'utctime','latitude','longitude',TARGET}|{f[:-5] if f.endswith('_lag1') else f for f in features if f not in time_feats})
df_input=pd.read_csv(input_file,usecols=cols)
df_input['utctime']=pd.to_datetime(df_input['utctime'])
if time_feats:
    df_input['doy_cos']=np.cos(2*np.pi*df_input['utctime'].dt.dayofyear/365.25)
    df_input['doy_sin']=np.sin(2*np.pi*df_input['utctime'].dt.dayofyear/365.25)
df_input['date']=df_input['utctime'].dt.normalize()
df_input=df_input.sort_values(['latitude','longitude','date']).reset_index(drop=True)
loc=df_input.groupby(['latitude','longitude'],sort=False)
prev_date=loc['date'].shift(1)
for f in lag:
    df_input[f]=loc[f[:-5]].shift(1).where(df_input['date']-prev_date==pd.Timedelta(days=1))
df_input=df_input.drop(columns='date')
del loc,prev_date
df_input=df_input.dropna(subset=[TARGET]).reset_index(drop=True)
yr=df_input['utctime'].dt.year; mo=df_input['utctime'].dt.month
df_input['season']=np.where(mo>=hp.get('snow_start_month',9),yr,yr-1)
f32cols=df_input.select_dtypes(include='float').columns
df_input[f32cols]=df_input[f32cols].astype(np.float32)
valid_set=df_input[df_input['season'].isin(valid_s).to_numpy()].reset_index(drop=True)
del df_input
features_valid=valid_set[features].astype(np.float32)
yv=valid_set[TARGET].to_numpy()
print('valid rows',len(valid_set))
pred=model.predict(features_valid)

# ---- metrics on valid (same as the training script prints; optimistic, valid drove tuning + early stopping) ----
if 'metrics' in parts:
    mask=yv>0
    print(f"  VALID  RMSE={np.sqrt(mean_squared_error(yv,pred)):.3f}  MAE={mean_absolute_error(yv,pred):.3f}  bias={float(np.mean(pred-yv)):.3f}  R2={r2_score(yv,pred):.3f}  (all rows, {unit})")
    print(f"  VALID  RMSE={np.sqrt(mean_squared_error(yv[mask],pred[mask])):.3f}  MAE={mean_absolute_error(yv[mask],pred[mask]):.3f}  R2={r2_score(yv[mask],pred[mask]):.3f}          (snow-on rows only)")
    print(f"  in hyperparams json: RMSE={hp.get('valid_rmse_all',np.nan):.3f}, KGE={hp.get('valid_kge_all',np.nan):.3f} (should match the line above)")

# ---- obs vs pred scatter ----
if 'scatter' in parts:
    n=min(30000,len(yv)); idx=np.random.RandomState(SEED).choice(len(yv),n,replace=False)
    plt.figure(figsize=(5,5))
    plt.scatter(yv[idx],pred[idx],s=3,alpha=0.3)
    lim=max(yv.max(),pred.max())
    plt.plot([0,lim],[0,lim],'k--',lw=1)
    plt.xlabel(f'observed {TARGET} {unit}'); plt.ylabel(f'predicted {TARGET} {unit}')
    plt.title(f'valid obs vs pred ({variant} {INPUT}, {optuna_tag})'); plt.tight_layout()
    plt.savefig(f'{res_dir}/valid_scatter_{name}.png',dpi=120); plt.close()
    print('  scatter ->',f'{res_dir}/valid_scatter_{name}.png')

# ---- SHAP on the same valid sample as training ----
need_shap=any(p in parts for p in ('shap','month','heatmap','season'))
if need_shap:
    ns=min(20000,len(features_valid))
    shap_X=features_valid.sample(n=ns,random_state=SEED)
    explainer=shap.TreeExplainer(model)
    shap_values=explainer.shap_values(shap_X)
    shap_imp=pd.DataFrame({'feature':features,'mean_abs_shap':np.abs(shap_values).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)

if 'shap' in parts:
    shap.summary_plot(shap_values,shap_X,max_display=25,show=False)
    plt.title(f'SHAP (log-{TARGET} margin) {variant} {INPUT}')
    plt.tight_layout(); plt.savefig(f'{res_dir}/shap_beeswarm_{name}.png',dpi=120); plt.close()
    shap.summary_plot(shap_values,shap_X,plot_type='bar',max_display=25,show=False)
    plt.title(f'mean |SHAP| (log-{TARGET} margin) {variant} {INPUT}')
    plt.tight_layout(); plt.savefig(f'{res_dir}/shap_bar_{name}.png',dpi=120); plt.close()
    shap_imp.to_csv(f'{res_dir}/shap_importance_{name}.csv',index=False)
    for feat in shap_imp['feature'].head(4):
        shap.dependence_plot(feat,shap_values,shap_X,show=False)
        plt.title(f'SHAP dependence (log-{TARGET} margin): {feat}')
        plt.tight_layout(); plt.savefig(f'{res_dir}/shap_dep_{feat}_{name}.png',dpi=120); plt.close()
    print('  SHAP beeswarm, bar, importance, dependence ->',res_dir)

# ---- SHAP importance by month ----
if 'month' in parts:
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

# ---- SHAP heatmap, clustered ----
if 'heatmap' in parts:
    expl=explainer(shap_X.iloc[:2000])
    shap.plots.heatmap(expl,max_display=HEATMAP_TOP,show=False)
    plt.title(f'SHAP heatmap (log-{TARGET} margin) {variant} {INPUT}')
    plt.tight_layout(); plt.savefig(f'{res_dir}/shap_heatmap_{name}.png',dpi=120); plt.close()
    print('  clustered SHAP heatmap ->',f'{res_dir}/shap_heatmap_{name}.png')

# ---- SHAP heatmaps through one validation season, time-ordered, snow-free days grey ----
# per region (alps lat < 50, scandi lat >= 50) the locations whose season peak is closest to the median and the 90th percentile peak
if 'season' in parts:
    top_feats=shap_imp['feature'].head(HEATMAP_TOP).tolist()
    top_idx=[features.index(f) for f in top_feats]
    vs=valid_set[valid_set['season']==HEATMAP_SEASON]
    if vs.empty: print(f'  no rows in season {HEATMAP_SEASON}, season heatmaps skipped')
    peak=vs.groupby(['latitude','longitude'])[TARGET].max().reset_index()
    peak['region']=np.where(peak['latitude']<50,'alps','scandi')
    picks=[]
    for region in ['scandi','alps']:
        sub=peak[(peak['region']==region)&(peak[TARGET]>0)]
        if sub.empty: continue
        for q,lab in [(0.5,'median'),(0.9,'p90')]:
            row=sub.iloc[(sub[TARGET]-sub[TARGET].quantile(q)).abs().argmin()]
            picks.append((region,lab,row['latitude'],row['longitude']))
    cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('lightgray')
    for region,lab,lat,lon in picks:
        rows=vs[(vs['latitude']==lat)&(vs['longitude']==lon)].sort_values('utctime')
        p=pred[rows.index]; o=rows[TARGET].to_numpy()
        snowday=(o>=snow_thr)|(p>=snow_thr)
        sv=explainer.shap_values(features_valid.loc[rows.index])[:,top_idx].T
        vmax=np.nanpercentile(np.abs(sv[:,snowday]),CLIP_PCT) if snowday.any() else np.nanpercentile(np.abs(sv),CLIP_PCT)
        svm=np.ma.masked_where(np.broadcast_to(~snowday,sv.shape),sv)
        x=np.arange(len(rows))
        fig,(a1,a2)=plt.subplots(2,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[1,3]})
        a1.plot(x,o,'k',lw=1.5,label='SNOWCAP')
        a1.plot(x,p,color='tab:red',lw=1.2,label='model')
        a1.set_ylabel(f'{TARGET} {unit}'); a1.legend(loc='upper left'); a1.grid(True,alpha=0.3)
        m=a2.pcolormesh(np.arange(len(rows)+1),np.arange(len(top_feats)+1),svm,cmap=cmap,vmin=-vmax,vmax=vmax)
        a2.set_yticks(np.arange(len(top_feats))+0.5); a2.set_yticklabels(top_feats); a2.invert_yaxis()
        month_start=np.where(rows['utctime'].dt.day.to_numpy()==1)[0]
        a2.set_xticks(month_start); a2.set_xticklabels(rows['utctime'].dt.strftime('%b').to_numpy()[month_start])
        fig.colorbar(m,ax=[a1,a2],label=f'SHAP (log-{TARGET} margin), clipped at {CLIP_PCT}th pct of snow days',shrink=0.6)
        a1.set_title(f'{region} {lab} location ({lat:.3f}N {lon:.3f}E, {rows["height"].iloc[0]:.0f} m), season {HEATMAP_SEASON}/{HEATMAP_SEASON+1}, {variant} {INPUT}'
                     +f'\ngrey: no snow (observed and predicted below {snow_thr:g} {unit})' if 'height' in rows else f'{region} {lab} location ({lat:.3f}N {lon:.3f}E), season {HEATMAP_SEASON}/{HEATMAP_SEASON+1}')
        plt.savefig(f'{res_dir}/shap_heatmap_season_{region}_{lab}_{name}.png',dpi=150,bbox_inches='tight'); plt.close()
        print(f'  SHAP season heatmap: {region} {lab} {lat:.3f}N {lon:.3f}E, {int(snowday.sum())} snow days, colour limit {vmax:.3f}')

print('\nTotal execution time in minutes: %.2f'%((time.time()-startTime)/60))