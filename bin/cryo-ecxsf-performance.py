#!/usr/bin/env python3
"""
cryo-ecxsf-performance.py

Validate the seasonal ECXSF SWE forecast (2.8 km, Scandinavia 0.025 deg) and its adjusted products against SNOWCAP (HKL)
SWE, monthly means and daily domain means per region, CryoSCOPE layout on dev-destine. The seasonal twin of
cryo-ecxens-performance.py; the outputs follow the layout the SnowLook seasonal pages read.

usage: python cryo-ecxsf-performance.py <BASE YYYYMMDD> [MODEL]       e.g. python cryo-ecxsf-performance.py 20241101 swe-ml-2
Every run starts clean: the results of this base and model are removed and made again.

Inputs in SF_DIR (/home/ubuntu/data/cryoscope/snowmodel/ECXSF/), <T> = base time, e.g. 20241101T000000:
  ECXSF_<T>_swe-scandi-<m>.grib                  daily ECXSF members 0..50 (mm), raw
  ECXSF_<T>_swe-scandi-adjusted-<m>.grib         adjusted to the SNOWCAP start (adjust-snow-ecxsf.py), optional
  ECXSF_<T>_swe-scandi-adjusted-era5l-<m>.grib   adjusted to ERA5-Land (adjust-snow-ecxsf.py --source era5l), optional
  ECXSF_<T>_swe-scandi-clim-adjusted.grib        HKL climatology from the observed start (--product clim), optional
  ECSF_<T>_sd-monmean-ensmean.grib, ECSF_<T>_sd-0-monmean.grib   raw ECSF monthly mean sd (m w.e., 1 deg), optional
  SNOWCAP (HKL) daily SWE (m w.e., 500 m), optional, looked for in HKL_DIRS: HKL_<YYYYMM>_SWE.grib (monthly),
    HKL_20150101T000000_<Y>_SWE.grib or HKL_<Y>_SWE.grib (full year, all dates), else any HKL_*<Y>*SWE*.grib that is not a
    climatology (ydaymean, monmean, 2015-2023); only the days of the forecast window are read, so a Nov start reads both years
Without HKL there are only the forecast maps, mean SWE and the time series without the HKL line.

Outputs in OUT_ROOT/<MODEL>/<BASE>/ (OUT_ROOT = /home/ubuntu/data/cryoscope/snowmodel/validation_sf/):
  <pred>/   ensmean and member00 of raw ECXSF; ensmean-adjusted, member00-adjusted, ... of the adjusted products;
            ensmean-clim-adjusted (one field set, no members). YYYYMM = forecast month:
    ecxsf_YYYYMM.png            monthly mean SWE of the prediction (2.8 km)
    hkl_YYYYMM.png              SNOWCAP monthly mean SWE on its own 500 m grid, over the forecast window days   (ensmean, with HKL)
    bias_ecxsf_hkl_YYYYMM.png   prediction minus SNOWCAP, SNOWCAP averaged into the 2.8 km cells                 (with HKL)
    ecsf_YYYYMM.png             raw ECSF monthly mean on its own 1 deg grid                       (raw ECXSF, with ECSF)
    bias_ecsf_hkl_YYYYMM.png    raw ECSF minus SNOWCAP on the 1 deg cells                    (raw ECXSF, with ECSF and HKL)
    swe_metrics_monthly.csv     per month: ecx_mean, ecx_max, ref_mean, hkl_days, ecx_bias/mae/rmse/r/kge vs SNOWCAP,
                                ecsf_* and ecx1_* on the 1 deg cells, skill_mse_vs_ecsf
    swe_metrics_monthly_regions.csv  the same per region: month, lead_month, region, region_name, ecx_mean, ref_mean,
                                ecx_bias, ecx_mae, ecx_rmse                                                    (with HKL)
    pred_info.json              shown name
  swe_scores_lead_month_ensmean<tag>.csv   lead table of the ens mean: rows lead 0 (start month), 1, ...; columns
                                           RMSE and ME (mm) for the whole domain and every region     (with HKL)
  members_timeseries.csv                   daily mean SWE of every member of every product and SNOWCAP, whole domain and
                                           per region: date, region, source, member, swe_mm
  swe_domain_mean_timeseries.csv           daily domain mean SWE: hkl, ecxsf_ensmean, ecxsf_m00..m50 of raw ECXSF, and the
                                           ens mean of every other product (ecxsf_adjusted_ensmean, ...)
  swe_domain_mean_timeseries_<region>.csv  the same per region (REGIONS)
  swe_domain_mean_timeseries<tag>.csv      the members of an adjusted product
  swe_domain_mean_timeseries.png, swe_domain_mean_timeseries_regions.png   members (thin), ens means, SNOWCAP
  run_info.json                            base time, region, grid, regions, forecast window, products
The domain of the time series and scores is the SNOWCAP area on the ECXSF grid (cells valid in both), the whole ECXSF
area without SNOWCAP. Bias = forecast minus SNOWCAP (positive = too much snow).
"""
import os, sys, json, glob, shutil
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap, BoundaryNorm

# ---------------------------------------------------------------- config
if len(sys.argv) < 2:
    raise SystemExit(f'usage: python {os.path.basename(sys.argv[0])} <BASE YYYYMMDD> [MODEL]')
BASE_TIME = pd.Timestamp(sys.argv[1])
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'swe-ml-2'
T = f'{BASE_TIME:%Y%m%dT%H%M%S}'
BASE_TAG = f'{BASE_TIME:%Y%m%d}'

SNOW_ROOT = '/home/ubuntu/data/cryoscope/snowmodel/'
SF_DIR = SNOW_ROOT + 'ECXSF/'
HKL_DIRS = [SNOW_ROOT + 'SNOWCAP/', SF_DIR, SNOW_ROOT + 'ECXENS/', SNOW_ROOT]
OUT_ROOT = SNOW_ROOT + 'validation_sf/'
OUTDIR = f'{OUT_ROOT}{MODEL}/{BASE_TAG}'

MEMBERS = range(0, 51)
CONTROL = 0
# products: prediction folder suffix -> name and files ({m} = member); 'single' = one file without members
PRODUCTS = {
    '': dict(name='ECXSF', members=f'ECXSF_{T}_swe-scandi-{{m}}.grib', color='black'),
    '-adjusted': dict(name='ECXSF adjusted', members=f'ECXSF_{T}_swe-scandi-adjusted-{{m}}.grib', color='#2ca02c'),
    '-adjusted-era5l': dict(name='ECXSF adjusted ERA5-Land', members=f'ECXSF_{T}_swe-scandi-adjusted-era5l-{{m}}.grib', color='#8c564b'),
    '-clim-adjusted': dict(name='SNOWCAP climatology from the start', single=f'ECXSF_{T}_swe-scandi-clim-adjusted.grib', color='#ff7f0e'),
}
ECSF_FILES = {'ensmean': [f'ECSF_{t}{s}sd-monmean-ensmean.grib' for t in (T, f'{BASE_TIME:%Y%m}', BASE_TAG) for s in ('_', '-')],
              CONTROL: [f'ECSF_{t}{s}sd-{CONTROL}-monmean.grib' for t in (T, f'{BASE_TIME:%Y%m}', BASE_TAG) for s in ('_', '-')]}
HKL_MONTH_TEMPLATES = ['HKL_{YM}_SWE.grib', 'SNOWCAP_{YM}_SWE.grib']
HKL_YEAR_TEMPLATES = ['HKL_20150101T000000_{Y}_SWE.grib', 'SNOWCAP_20150101T000000_{Y}_SWE.grib', 'HKL_{Y}_SWE.grib', 'SNOWCAP_{Y}_SWE.grib']

SCALE_ECX = 1.0            # ECXSF is mm
SCALE_ECSF = 1000.0        # ECMWF sd is m w.e.
SCALE_HKL = 1000.0         # Scandinavian HKL SWE is m w.e.
MIN_COVER = 0.5            # a coarse cell needs at least this share of valid fine pixels
REGION = 'Scandinavia'
REGIONS = {
    'fin_lapland': ('Finnish Lapland', 'FIN', 66.0, 90.0),
    'fin_central': ('Central Finland', 'FIN', 62.5, 66.0),
    'fin_south':   ('Southern Finland', 'FIN', 0.0, 62.5),
    'swe_lapland': ('Swedish Lapland', 'SWE', 65.5, 90.0),
    'swe_central': ('Central Sweden', 'SWE', 60.5, 65.5),
    'swe_south':   ('Southern Sweden', 'SWE', 0.0, 60.5),
    'nor_north':   ('Northern Norway (Lapland)', 'NOR', 65.0, 90.0),
    'nor_central': ('Central Norway', 'NOR', 62.5, 65.0),
    'nor_south':   ('Southern Norway', 'NOR', 0.0, 62.5),
}
REGION_MASK_STEP = 2       # country test on every 2nd 2.8 km cell
DPI = 150
BG_COLOR = '#d9d9d9'
MAP_HEIGHT = 7.0

SWE_BOUNDS = [0, 1, 10, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1500]
SWE_COLORS = ['#ffffff', '#e8eef4', '#d4e4f0', '#bcd6ec', '#a2c6e6', '#86b4de', '#6aa0d4', '#4f88c6',
              '#3a6fb6', '#2a56a0', '#1f4088', '#142c6c', '#b48cd2', '#9040b0']
MILD_BIAS = 50
BIAS_BOUNDS = [-500, -300, -200, -100, -50, -25, -10, -1, 1, 10, 25, 50, 100, 200, 300, 500]
BIAS_COLORS = ['#06164d', '#0c2a8a', '#1747c9', '#2b7bff', '#3fae49', '#8fd18a', '#d4efce', '#ffffff',
               '#fff5c4', '#ffe270', '#f5b800', '#ff4d2e', '#d7191c', '#99000d', '#5a0010']
BIAS_LABEL = f'SWE bias (mm), soft colours |bias| ≤ {MILD_BIAS}, strong colours beyond'
swe_cmap = ListedColormap(SWE_COLORS); swe_cmap.set_under('#808080'); swe_cmap.set_over('#7a1060'); swe_cmap.set_bad(alpha=0.0)
swe_norm = BoundaryNorm(SWE_BOUNDS, swe_cmap.N)
bias_cmap = ListedColormap(BIAS_COLORS); bias_cmap.set_under('#6a00ff'); bias_cmap.set_over('#ff1493'); bias_cmap.set_bad(alpha=0.0)
bias_norm = BoundaryNorm(BIAS_BOUNDS, bias_cmap.N)


# ---------------------------------------------------------------- io
def open_grib(path):
    """Grid (lat ascending) and a generator of (valid time, loader) for every field; a field is read only when loaded."""
    ds = xr.open_dataset(path, engine='cfgrib', backend_kwargs={'indexpath': ''})
    da = ds['sd'] if 'sd' in ds.data_vars else ds[list(ds.data_vars)[0]]
    if 'number' in da.dims:
        raise ValueError(f'{path}: several members in one file')
    lat, lon = da.latitude.values, da.longitude.values
    flip = lat[0] > lat[-1]
    other = [d for d in da.dims if d not in ('latitude', 'longitude')]

    def fields():
        for idx in np.ndindex(*[da.sizes[d] for d in other]):
            f = da.isel(dict(zip(other, idx))) if other else da
            t = pd.Timestamp(np.asarray(f['valid_time'].values).ravel()[0])
            if pd.isna(t):
                continue
            def get(f=f):
                v = f.values.astype('float32')
                return v[::-1] if flip else v
            yield t, get
    return dict(lat=lat[::-1] if flip else lat, lon=lon), fields


def load_monthly(path, scale):
    """Monthly mean file -> dict(lat, lon, fields={'YYYY-MM': 2D array in mm})."""
    g, fields = open_grib(path)
    out = {}
    for t, get in fields():
        v = get()
        if np.isfinite(v).any():
            out[f'{t:%Y-%m}'] = v * np.float32(scale)
    return dict(lat=g['lat'], lon=g['lon'], fields=out)


def grid_extent(g):
    lat, lon = g['lat'], g['lon']
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    return [lon.min() - dlon / 2, lon.max() + dlon / 2, lat.min() - dlat / 2, lat.max() + dlat / 2]


def res_label(g):
    return f"{abs(float(g['lat'][1] - g['lat'][0])):g}°"


def coarse_index(lat, lon, clat, clon):
    """Flat index of the coarse cell every fine pixel centre falls in (-1 outside), and fine pixels per coarse cell."""
    cdlat, cdlon = abs(clat[1] - clat[0]), abs(clon[1] - clon[0])
    iy = np.floor((lat - (clat.min() - cdlat / 2)) / cdlat).astype(np.int64)
    ix = np.floor((lon - (clon.min() - cdlon / 2)) / cdlon).astype(np.int64)
    oky, okx = (iy >= 0) & (iy < clat.size), (ix >= 0) & (ix < clon.size)
    idx = np.where(oky[:, None] & okx[None, :], iy[:, None] * clon.size + ix[None, :], -1).astype(np.int32)
    return idx, np.bincount(idx[idx >= 0], minlength=clat.size * clon.size), (clat.size, clon.size)


def to_coarse(field, ci):
    idx, n_all, shape = ci
    v = np.isfinite(field) & (idx >= 0)
    ssum = np.bincount(idx[v], weights=field[v].astype('float64'), minlength=n_all.size)
    cnt = np.bincount(idx[v], minlength=n_all.size)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.where((n_all > 0) & (cnt >= MIN_COVER * n_all), ssum / np.maximum(cnt, 1), np.nan)
    return m.reshape(shape)


def scores(s, o):
    s, o = s.astype('float64'), o.astype('float64')
    if s.size < 2:
        return dict(n=s.size, bias=np.nan, mae=np.nan, rmse=np.nan, r=np.nan, kge=np.nan)
    d = s - o
    r = np.corrcoef(s, o)[0, 1] if s.std() > 0 and o.std() > 0 else np.nan
    a = s.std() / o.std() if o.std() > 0 else np.nan
    b = s.mean() / o.mean() if o.mean() != 0 else np.nan
    return dict(n=s.size, bias=d.mean(), mae=np.abs(d).mean(), rmse=np.sqrt((d ** 2).mean()), r=r,
                kge=1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


def lead_month(ym):
    """Forecast start month = lead 1 (SnowLook monthly maps); the lead table uses lead 0 for it."""
    t = pd.Timestamp(ym + '-01')
    return (t.year - BASE_TIME.year) * 12 + t.month - BASE_TIME.month + 1


# ---------------------------------------------------------------- regions
def region_index(lat, lon, step=1):
    """Flat cell indices of every region in REGIONS on the grid, {} without cartopy."""
    try:
        import cartopy.io.shapereader as shpreader
        from matplotlib.path import Path
    except ImportError:
        print('WARNING: cartopy not available, no regional results')
        return {}
    codes = {c for _, c, _, _ in REGIONS.values()}
    paths = {}
    for rec in shpreader.Reader(shpreader.natural_earth(resolution='50m', category='cultural', name='admin_0_countries')).records():
        code = rec.attributes.get('ADM0_A3') or rec.attributes.get('adm0_a3')
        if code in codes:
            paths[code] = [Path(np.asarray(g.exterior.coords)[:, :2]) for g in getattr(rec.geometry, 'geoms', [rec.geometry])]
    slat, slon = lat[::step], lon[::step]
    LON, LAT = np.meshgrid(slon, slat)
    pts = np.column_stack([LON.ravel(), LAT.ravel()])
    rows, cols = (np.arange(lat.size) // step)[:, None], (np.arange(lon.size) // step)[None, :]
    country = {}
    for code, plist in paths.items():
        m = np.zeros(len(pts), bool)
        for pth in plist:
            x0, y0 = pth.vertices.min(axis=0); x1, y1 = pth.vertices.max(axis=0)
            inb = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            if inb.any():
                m[inb] |= pth.contains_points(pts[inb])
        country[code] = m.reshape(slat.size, slon.size)
    out = {}
    for k, (name, code, la0, la1) in REGIONS.items():
        if code in country:
            idx = np.flatnonzero(country[code][rows, cols] & ((lat >= la0) & (lat < la1))[:, None])
            if idx.size:
                out[k] = idx
    print('regions: ' + ', '.join(f'{REGIONS[k][0]} {v.size}' for k, v in out.items()))
    return out


def area_means(v, mask, regions, w):
    """{'all': mean over mask, region: mean over the region's cells inside mask}, cos(lat) weighted."""
    ok = mask & np.isfinite(v)
    out = {'all': float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan}
    vf, okf, wf = v.ravel(), ok.ravel(), w.ravel()
    for k, idx in regions.items():
        o = okf[idx]
        out[k] = float(np.sum(vf[idx][o] * wf[idx][o]) / np.sum(wf[idx][o])) if o.any() else np.nan
    return out


# ---------------------------------------------------------------- plotting
_lines = {}
def get_lines(extent):
    key = tuple(round(x, 3) for x in extent)
    if key not in _lines:
        lines = []
        try:
            import cartopy.feature as cfeature
            from shapely.geometry import box
            clip = box(extent[0], extent[2], extent[1], extent[3])
            for feat in (cfeature.NaturalEarthFeature('physical', 'coastline', '50m'),
                         cfeature.NaturalEarthFeature('cultural', 'admin_0_boundary_lines_land', '50m')):
                for geom in feat.geometries():
                    g = geom.intersection(clip)
                    for p in ([] if g.is_empty else getattr(g, 'geoms', [g])):
                        if hasattr(p, 'coords') and len(p.coords) > 1:
                            lines.append(np.asarray(p.coords))
        except Exception as e:
            print(f'no coastlines: {e}')
        _lines[key] = lines
    return _lines[key]


def save_map(path, data, g, title, bias=False, view=None):
    extent = grid_extent(g)
    view = view or extent
    aspect = 1.0 / np.cos(np.deg2rad((view[2] + view[3]) / 2))
    w = MAP_HEIGHT * (view[1] - view[0]) / ((view[3] - view[2]) * aspect) + 1.8
    fig, ax = plt.subplots(figsize=(min(max(w, 5.0), 16.0), MAP_HEIGHT + 0.6), constrained_layout=True)
    ax.set_facecolor(BG_COLOR)
    cmap, norm = (bias_cmap, bias_norm) if bias else (swe_cmap, swe_norm)
    im = ax.imshow(np.ma.masked_invalid(data), origin='lower', extent=extent, cmap=cmap, norm=norm, interpolation='nearest')
    for xy in get_lines(view):
        ax.plot(xy[:, 0], xy[:, 1], color='k', lw=0.4)
    ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3]); ax.set_aspect(aspect)
    ax.set_title(title, fontsize=11); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    cb = fig.colorbar(im, ax=ax, extend='both', ticks=BIAS_BOUNDS if bias else SWE_BOUNDS, spacing='uniform', shrink=0.85)
    cb.set_label(BIAS_LABEL if bias else 'SWE (mm)')
    if bias:
        for v in (-MILD_BIAS, MILD_BIAS):
            cb.ax.axhline(v, color='k', lw=2.0)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- SNOWCAP
def hkl_files(window):
    """SNOWCAP files covering the forecast window: monthly files, else yearly files."""
    months = [pd.Timestamp(p.start_time) for p in pd.period_range(window[0], window[1], freq='M')]
    out = []
    for d in HKL_DIRS:
        monthly = [d + t.format(YM=f'{p:%Y%m}') for p in months for t in HKL_MONTH_TEMPLATES if os.path.exists(d + t.format(YM=f'{p:%Y%m}'))]
        yearly = [d + t.format(Y=y) for y in sorted({p.year for p in months}) for t in HKL_YEAR_TEMPLATES if os.path.exists(d + t.format(Y=y))]
        if not monthly and not yearly:   # any other full year file, e.g. HKL_20240101T000000_2024_SWE.grib; climatologies left out
            yearly = [f for y in sorted({p.year for p in months}) for f in sorted(glob.glob(f'{d}HKL_*{y}*SWE*.grib'))
                      if not any(x in os.path.basename(f) for x in ('ydaymean', 'monmean', '-20', 'clim'))]
        out += monthly + yearly
    return list(dict.fromkeys(out))


def read_hkl(window, grid, ecx_valid, out_png_dir):
    """SNOWCAP over the forecast window: monthly means on the forecast grid (cells), days per month, the daily domain
    and regional means, and the monthly own grid maps (drawn into out_png_dir). None when there is no SNOWCAP."""
    files = hkl_files(window)
    if not files:
        print(f'no SNOWCAP file for {window[0]:%Y-%m} to {window[1]:%Y-%m} in {", ".join(HKL_DIRS)}: no scores')
        return None
    d0, d1 = window[0].normalize(), window[1].normalize()
    items, hgrid = {}, None
    for p in files:
        print(f'SNOWCAP: {p}')
        g, fields = open_grib(p)
        if hgrid is None:
            hgrid = g
        elif g['lat'].size != hgrid['lat'].size or g['lon'].size != hgrid['lon'].size:
            print(f'  other grid than the first SNOWCAP file, left out'); continue
        for t, get in fields():
            if d0 <= t.normalize() <= d1:
                items.setdefault(t.normalize(), get)
    if not items:
        print('no SNOWCAP days inside the forecast window: no scores')
        return None
    ci = coarse_index(hgrid['lat'], hgrid['lon'], grid['lat'], grid['lon'])
    cells, days, rows, mask = {}, {}, [], None
    cur, fsum, fcnt = None, None, None

    def finish_month(ym):
        with np.errstate(invalid='ignore', divide='ignore'):
            m = np.where(fcnt > 0, fsum / np.maximum(fcnt, 1), np.nan)
        save_map(os.path.join(out_png_dir, f'hkl_{ym.replace("-", "")}.png'), m, hgrid,
                 f'SNOWCAP SWE ({res_label(hgrid)}), {ym} mean over {days[ym]} forecast days')

    for t in sorted(items):
        v = items[t]() * np.float32(SCALE_HKL)
        ym = f'{t:%Y-%m}'
        if ym != cur:
            if cur is not None:
                finish_month(cur)
            cur, fsum, fcnt = ym, np.zeros(v.shape, 'float64'), np.zeros(v.shape, 'int16')
            cells[ym] = [np.zeros(ecx_valid.shape, 'float64'), np.zeros(ecx_valid.shape, 'int16')]
            days[ym] = 0
        ok = np.isfinite(v)
        fsum[ok] += v[ok]; fcnt += ok
        c = to_coarse(v, ci)
        if mask is None:
            mask = np.isfinite(c) & ecx_valid
        okc = np.isfinite(c)
        cells[ym][0][okc] += c[okc]; cells[ym][1] += okc
        days[ym] += 1
        rows.append({'date': t, **area_means(c, mask, REGIONS_IDX, W)})
    finish_month(cur)
    monthly = {}
    for ym, (s, n) in cells.items():
        with np.errstate(invalid='ignore', divide='ignore'):
            monthly[ym] = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype('float32')
    print(f'SNOWCAP: {len(items)} days, months ' + ', '.join(f'{k} ({v} d)' for k, v in days.items()))
    return dict(monthly=monthly, days=days, series=pd.DataFrame(rows).set_index('date'), mask=mask, grid=hgrid,
                files=[os.path.basename(p) for p in files])


# ---------------------------------------------------------------- forecast products
def scan_product(files, mask):
    """Every member file of a product once: monthly mean of the ens mean and of the control member (forecast grid), and the
    daily domain and regional means of every member. files: {member: path}."""
    esum, ecnt, csum, ccnt, rows = {}, {}, {}, {}, []
    for m, p in files.items():
        g, fields = open_grib(p)
        for t, get in fields():
            v = get() * np.float32(SCALE_ECX)
            ym = f'{t:%Y-%m}'
            ok = np.isfinite(v)
            if ym not in esum:
                esum[ym], ecnt[ym] = np.zeros(v.shape, 'float64'), np.zeros(v.shape, 'int32')
            esum[ym][ok] += v[ok]; ecnt[ym] += ok
            if m == CONTROL:
                if ym not in csum:
                    csum[ym], ccnt[ym] = np.zeros(v.shape, 'float64'), np.zeros(v.shape, 'int32')
                csum[ym][ok] += v[ok]; ccnt[ym] += ok
            rows.append({'date': t.normalize(), 'member': m, **area_means(v, mask, REGIONS_IDX, W)})
        print(f'  member {m}: {p.split("/")[-1]}')

    def mean(s, n):
        with np.errstate(invalid='ignore', divide='ignore'):
            return {k: np.where(n[k] > 0, s[k] / np.maximum(n[k], 1), np.nan).astype('float32') for k in s}
    return mean(esum, ecnt), (mean(csum, ccnt) if csum else None), pd.DataFrame(rows)


def validate_pred(folder, name, monthly, hkl, ecsf, draw_ecsf):
    """Maps and monthly scores of one prediction (ens mean or a member) into OUTDIR/<folder>/."""
    d = os.path.join(OUTDIR, folder)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'pred_info.json'), 'w') as f:
        json.dump({'name': name}, f)
    rows, reg_rows = [], []
    view = grid_extent(hkl['grid']) if hkl else None
    for ym in sorted(monthly):
        x = monthly[ym]
        tag = ym.replace('-', '')
        when = f'{ym} monthly mean (lead month {lead_month(ym)})'
        save_map(os.path.join(d, f'ecxsf_{tag}.png'), x, GRID, f'{name} SWE ({res_label(GRID)})\n{when}')
        row = {'month': ym, 'lead_month': lead_month(ym), 'ecx_mean': float(np.nanmean(x)), 'ecx_max': float(np.nanmax(x))}
        h = hkl['monthly'].get(ym) if hkl else None
        if h is not None:
            ok = hkl['mask'] & np.isfinite(x) & np.isfinite(h)
            save_map(os.path.join(d, f'bias_ecxsf_hkl_{tag}.png'), np.where(ok, x - h, np.nan), GRID,
                     f'{name} minus SNOWCAP ({res_label(GRID)}, SNOWCAP averaged into the cells)\n{when}', bias=True, view=view)
            row['hkl_days'] = hkl['days'][ym]
            row['ref_mean'] = float(h[ok].mean()) if ok.any() else np.nan
            for k, v in scores(x[ok], h[ok]).items():
                row[f'ecx_{k}'] = v
            okf, xf, hf = ok.ravel(), x.ravel(), h.ravel()
            for rk, idx in [('all', np.flatnonzero(okf))] + [(k, i[okf[i]]) for k, i in REGIONS_IDX.items()]:
                dd = (xf[idx] - hf[idx]).astype('float64')
                reg_rows.append({'month': ym, 'lead_month': lead_month(ym), 'region': rk,
                                 'region_name': 'whole domain' if rk == 'all' else REGIONS[rk][0], 'points': int(idx.size),
                                 'ecx_mean': float(xf[idx].mean()) if idx.size else np.nan,
                                 'ref_mean': float(hf[idx].mean()) if idx.size else np.nan,
                                 'ecx_bias': float(dd.mean()) if idx.size else np.nan,
                                 'ecx_mae': float(np.abs(dd).mean()) if idx.size else np.nan,
                                 'ecx_rmse': float(np.sqrt(np.mean(dd ** 2))) if idx.size else np.nan})
        e = ecsf['fields'].get(ym) if ecsf else None
        if e is not None:
            x1 = to_coarse(x, ECX_TO_ECSF)
            okf = np.isfinite(x1) & np.isfinite(e)
            if okf.any():
                row['ecx1_mean'], row['ecsf_mean'] = float(x1[okf].mean()), float(e[okf].mean())
            if draw_ecsf:
                save_map(os.path.join(d, f'ecsf_{tag}.png'), e, ecsf, f'ECSF raw sd ({res_label(ecsf)})\n{when}')
            if h is not None:
                h1 = to_coarse(np.where(hkl['mask'], h, np.nan), ECX_TO_ECSF)
                xm = to_coarse(np.where(hkl['mask'], x, np.nan), ECX_TO_ECSF)
                be = np.where(np.isfinite(h1) & np.isfinite(e), e - h1, np.nan)
                if draw_ecsf:
                    save_map(os.path.join(d, f'bias_ecsf_hkl_{tag}.png'), be, ecsf,
                             f'ECSF raw minus SNOWCAP ({res_label(ecsf)}, SNOWCAP averaged into the cells)\n{when}', bias=True, view=view)
                okc = np.isfinite(be) & np.isfinite(xm)
                for pre, f in (('ecsf', e), ('ecx1', xm)):
                    for k, v in scores(f[okc], h1[okc]).items():
                        if k != 'n':
                            row[f'{pre}_{k}'] = v
                if okc.sum() > 1:
                    mse_e = float(np.mean((e[okc] - h1[okc]) ** 2))
                    row['skill_mse_vs_ecsf'] = 1 - float(np.mean((xm[okc] - h1[okc]) ** 2)) / mse_e if mse_e > 0 else np.nan
                    row['frac_cells_improved'] = float(np.mean(np.abs(xm[okc] - h1[okc]) < np.abs(e[okc] - h1[okc])))
        rows.append(row)
        print(f'  {folder} {ym}: mean {row["ecx_mean"]:.1f} mm' + (f', bias {row["ecx_bias"]:+.1f}, RMSE {row["ecx_rmse"]:.1f} mm' if 'ecx_rmse' in row else ''))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, 'swe_metrics_monthly.csv'), index=False, float_format='%.4f')
    if reg_rows:
        pd.DataFrame(reg_rows).to_csv(os.path.join(d, 'swe_metrics_monthly_regions.csv'), index=False, float_format='%.4f')
    return df


def lead_table(monthly, hkl, tag):
    """Ens mean against SNOWCAP per lead month (0 = start month): RMSE and ME for the whole domain and every region."""
    rows = []
    for ym in sorted(monthly):
        h = hkl['monthly'].get(ym)
        if h is None:
            continue
        x = monthly[ym]
        ok = hkl['mask'] & np.isfinite(x) & np.isfinite(h)
        sets = [('all', np.flatnonzero(ok.ravel()))] + [(k, idx[ok.ravel()[idx]]) for k, idx in REGIONS_IDX.items()]
        row = {'lead month': lead_month(ym) - 1, 'month': ym, 'SNOWCAP days': hkl['days'][ym]}
        for score in ('RMSE', 'ME'):
            for k, idx in sets:
                dd = (x.ravel()[idx] - h.ravel()[idx]).astype('float64')
                label = 'whole domain' if k == 'all' else REGIONS[k][0]
                row[f'{score} {label} (mm)'] = (float(np.sqrt(np.mean(dd ** 2))) if score == 'RMSE' else float(dd.mean())) if dd.size else np.nan
        rows.append(row)
    if not rows:
        return None
    t = pd.DataFrame(rows)
    p = os.path.join(OUTDIR, f'swe_scores_lead_month_ensmean{tag}.csv')
    t.to_csv(p, index=False, float_format='%.2f')
    print(f'lead table -> {p}')
    print(t[[c for c in t.columns if c.startswith('RMSE') or c in ('lead month', 'month')]].round(1).to_string(index=False))
    return t


# ---------------------------------------------------------------- time series
def write_timeseries(ts, hkl):
    """Daily domain and regional means: csv files for SnowLook and the figures."""
    keys = ['all'] + list(REGIONS_IDX)
    raw = ts.get('')
    parts = []
    for tag, df in ts.items():   # every member of every product and SNOWCAP in one long table for SnowLook
        lng = df.melt(id_vars=['date', 'member'], value_vars=[k for k in keys if k in df], var_name='region', value_name='swe_mm')
        parts.append(lng.assign(source=PRODUCTS[tag]['name']))
    if hkl is not None:
        h = hkl['series'].reset_index().melt(id_vars=['date'], value_vars=[k for k in keys if k in hkl['series']],
                                             var_name='region', value_name='swe_mm')
        parts.append(h.assign(source='SNOWCAP', member=-1))
    if parts:
        pd.concat(parts, ignore_index=True)[['date', 'region', 'source', 'member', 'swe_mm']].to_csv(
            os.path.join(OUTDIR, 'members_timeseries.csv'), index=False, float_format='%.3f')
    for k in keys:
        cols = {}
        if hkl is not None:
            cols['hkl'] = hkl['series'][k]
        if raw is not None:
            piv = raw.pivot_table(index='date', columns='member', values=k)
            cols['ecxsf_ensmean'] = piv.mean(axis=1)
            cols.update({f'ecxsf_m{int(m):02d}': piv[m] for m in piv.columns})
        for tag, df in ts.items():
            if tag:
                cols[f'ecxsf{tag.replace("-", "_")}_ensmean'] = df.pivot_table(index='date', columns='member', values=k).mean(axis=1)
        out = pd.concat(cols, axis=1)
        out.index.name = 'valid_time'
        name = 'swe_domain_mean_timeseries.csv' if k == 'all' else f'swe_domain_mean_timeseries_{k}.csv'
        out.to_csv(os.path.join(OUTDIR, name), float_format='%.3f')
    for tag, df in ts.items():   # members of the adjusted products, whole domain
        if tag and df['member'].nunique() > 1:
            piv = df.pivot_table(index='date', columns='member', values='all')
            out = pd.concat({'ecxsf_ensmean': piv.mean(axis=1), **{f'ecxsf_m{int(m):02d}': piv[m] for m in piv.columns}}, axis=1)
            out.index.name = 'valid_time'
            out.to_csv(os.path.join(OUTDIR, f'swe_domain_mean_timeseries{tag}.csv'), float_format='%.3f')

    def panel(ax, k, title):
        if raw is not None:
            piv = raw.pivot_table(index='date', columns='member', values=k)
            for i, m in enumerate(piv.columns):
                ax.plot(piv.index, piv[m], color='#1f77b4', lw=0.6, alpha=0.4, label=f'ECXSF members ({piv.shape[1]})' if i == 0 else None)
        for tag, df in ts.items():
            P = PRODUCTS[tag]
            s = df.pivot_table(index='date', columns='member', values=k).mean(axis=1)
            ax.plot(s.index, s.values, color=P['color'], lw=2.0, ls=':' if not tag else '-',
                    label=f"{P['name']} ens mean" if 'members' in P else P['name'])
        if hkl is not None:
            h = hkl['series'][k].dropna()
            ax.plot(h.index, h.values, color='#d7191c', lw=2.2, label='SNOWCAP')
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
        loc = mdates.AutoDateLocator(); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    panel(ax, 'all', f'Domain mean SWE, {DOMAIN}, base {BASE_TIME:%Y-%m-%d} ({MODEL})')
    ax.set_ylabel('domain mean SWE (mm)'); ax.legend(fontsize=8, loc='upper right')
    fig.savefig(os.path.join(OUTDIR, 'swe_domain_mean_timeseries.png'), dpi=DPI); plt.close(fig)
    if REGIONS_IDX:
        ks = list(REGIONS_IDX)
        nrow = -(-len(ks) // 3)
        fig, axes = plt.subplots(nrow, 3, figsize=(17, 3.8 * nrow), constrained_layout=True, sharex=True, squeeze=False)
        for ax in axes.ravel()[len(ks):]:
            ax.set_visible(False)
        for ax, k in zip(axes.ravel(), ks):
            panel(ax, k, REGIONS[k][0])
        axes[0, 0].set_ylabel('mean SWE (mm)'); axes[0, 0].legend(fontsize=7)
        fig.suptitle(f'Mean SWE per region (same cells for every line), base {BASE_TIME:%Y-%m-%d} ({MODEL})')
        fig.savefig(os.path.join(OUTDIR, 'swe_domain_mean_timeseries_regions.png'), dpi=DPI); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    global GRID, W, REGIONS_IDX, ECX_TO_ECSF, DOMAIN, HKL_PNG_DIR
    raw_files = {m: SF_DIR + PRODUCTS['']['members'].format(m=m) for m in MEMBERS}
    raw_files = {m: p for m, p in raw_files.items() if os.path.exists(p)}
    if not raw_files:
        raise SystemExit(f'no raw ECXSF members {PRODUCTS[""]["members"].format(m="<m>")} in {SF_DIR}')
    if os.path.isdir(OUTDIR):
        print(f'removing the earlier results in {OUTDIR}')
        shutil.rmtree(OUTDIR)
    os.makedirs(OUTDIR)
    print(f'model {MODEL}, base {BASE_TIME:%Y-%m-%d}, {len(raw_files)} raw members, outputs in {OUTDIR}')

    # forecast grid, window and valid cells from the first raw member
    GRID, fields = open_grib(next(iter(raw_files.values())))
    times = [t for t, _ in fields()]
    window = (min(times), max(times))
    ecx_valid = np.isfinite(next(fields())[1]())
    W = np.broadcast_to(np.cos(np.deg2rad(GRID['lat']))[:, None], ecx_valid.shape)
    REGIONS_IDX = region_index(GRID['lat'], GRID['lon'], REGION_MASK_STEP)
    print(f'forecast window {window[0]:%Y-%m-%d} to {window[1]:%Y-%m-%d} ({len(times)} days), grid {res_label(GRID)}')

    HKL_PNG_DIR = 'ensmean'
    os.makedirs(os.path.join(OUTDIR, HKL_PNG_DIR), exist_ok=True)
    hkl = read_hkl(window, GRID, ecx_valid, os.path.join(OUTDIR, HKL_PNG_DIR))
    mask = hkl['mask'] if hkl else ecx_valid
    DOMAIN = 'SNOWCAP area on the ECXSF grid' if hkl else 'whole ECXSF area'

    ecsf = {}
    for k, names in ECSF_FILES.items():
        p = next((SF_DIR + n for n in names if os.path.exists(SF_DIR + n)), None)
        if p:
            ecsf[k] = load_monthly(p, SCALE_ECSF)
            print(f'ECSF {k}: {os.path.basename(p)}, months {", ".join(sorted(ecsf[k]["fields"]))}')
        else:
            print(f'no raw ECSF {k} ({names[0]}) in {SF_DIR}, ECSF maps left out')
    any_ecsf = next(iter(ecsf.values()), None)
    ECX_TO_ECSF = coarse_index(GRID['lat'], GRID['lon'], any_ecsf['lat'], any_ecsf['lon']) if any_ecsf else None

    ts, products = {}, []
    for tag, P in PRODUCTS.items():
        if 'single' in P:
            files = {0: SF_DIR + P['single']} if os.path.exists(SF_DIR + P['single']) else {}
        else:
            files = {m: SF_DIR + P['members'].format(m=m) for m in MEMBERS}
            files = {m: p for m, p in files.items() if os.path.exists(p)}
        if not files:
            print(f'\n{P["name"]}: no files, left out')
            continue
        print(f'\n=== {P["name"]}: {len(files)} file(s) ===')
        ens, ctl, rows = scan_product(files, mask)
        ts[tag] = rows
        products.append(tag or 'raw')
        if 'single' in P:
            validate_pred('ensmean' + tag, P['name'], ens, hkl, None, False)
        else:
            validate_pred('ensmean' + tag, f'{P["name"]} ens mean', ens, hkl, ecsf.get('ensmean'), not tag)
            if ctl is not None:
                validate_pred(f'member{CONTROL:02d}' + tag, f'{P["name"]} member {CONTROL}', ctl, hkl, ecsf.get(CONTROL), not tag)
        if hkl:
            lead_table(ens, hkl, tag)

    write_timeseries(ts, hkl)
    info = {'model': MODEL, 'base_time': f'{BASE_TIME:%Y-%m-%d %H:%M}', 'region': REGION, 'grid': res_label(GRID),
            'resolution': '2.8 km', 'forecast_window': [f'{window[0]:%Y-%m-%d %H:%M}', f'{window[1]:%Y-%m-%d %H:%M}'],
            'timeseries_domain': DOMAIN, 'reference': 'HKL', 'products': products, 'layout': 'cryo-ecxsf',
            'hkl_files': hkl['files'] if hkl else None,
            'regions': {k: {'name': REGIONS[k][0], 'points': int(np.count_nonzero(mask.ravel()[idx]))} for k, idx in REGIONS_IDX.items()}}
    with open(os.path.join(OUTDIR, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print(f'\ndone, outputs in {OUTDIR}')


if __name__ == '__main__':
    main()