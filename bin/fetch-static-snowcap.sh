#!/usr/bin/env bash
# Static features for the SNOWCAP training locations (Scandinavia + Alps in one lon lat file):
# height (Europe DTM and Norway DTM), slope and aspect (country rasters), fch (tree height 2021), tpi, dtw, dto.
# tcf is not done here.
#
# Output per feature: <STEM>_<feature>.csv with latitude,longitude,<feature>, one line per point in the input order.
# Slope and aspect: one file per country (empty value outside that country) and a combined file
# (first country with a value that is not NoData).
# All features together: snowcap-dem-<N>.txt (latitude,longitude,DTM_height,DTM_slope,DTM_aspect,fch_2021,tpi,dtw,dto).
# tpi, dtw, dto: the big Europe rasters are cut to the Scandinavia and Alps boxes first (local files, reused if they exist).
#
# Run in conda env gdal2 from anywhere:  ./fetch-static-snowcap.sh [lonlats file, default the snowcap training 20000]
# Outputs go to training_inputs/dem/ or validation_inputs/dem/ (from the point file name), the tpi/dtw/dto cuts to dem/cuts/.
# Validation:  ./fetch-static-snowcap.sh /home/ubuntu/data/cryoscope/snowmodel/snowcap_scandi_alps_validation_20000_lonlats.txt

set -euo pipefail
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR   # no probing for side files (the 403 warnings)

IN="${1:-/home/ubuntu/data/cryoscope/snowmodel/snowcap_scandi_alps_training_20000_lonlats.txt}"
STEM=$(basename "${IN%_lonlats.txt}")
LIT=/vsicurl/https://copernicus.data.lit.fmi.fi/dtm
# training or validation, from the point file name; outputs go to <tag>_inputs/dem/
if [[ "$STEM" == *_validation_* ]]; then TAG=validation; else TAG=training; fi
OUTDIR=/home/ubuntu/data/cryoscope/snowmodel/${TAG}_inputs/dem
CUTDIR="$OUTDIR/cuts"     # tpi/dtw/dto domain cuts of these points (large), reused on later runs
J=8                 # parallel lookups
LAT_SPLIT=52        # points north of this are Scandinavia, south the Alps (for the tpi/dtw/dto cuts)
COUNTRIES=(Norway Sweden Finland Switzerland Austria Italy Slovenia France Germany)

mkdir -p "$OUTDIR" "$CUTDIR"
PTS="$OUTDIR/${STEM}_lonlat_fix.txt"
WORK=$(mktemp -d "$OUTDIR/static_${STEM}.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

# clean point list: lon lat, numbers only (drops a header row), comma or tab separators allowed
tr ',\t' '  ' < "$IN" | awk '$1 ~ /^-?[0-9]+(\.[0-9]+)?$/ && $2 ~ /^-?[0-9]+(\.[0-9]+)?$/ {print $1, $2}' > "$PTS"
N=$(wc -l < "$PTS")
echo "$N points in $PTS (from $IN)"

# values of one raster for a point file (lon lat), one line per point, same order
values() {
    local raster="$1" pts="$2" out="$3"
    parallel -k -j"$J" --pipepart -a "$pts" --block -"$J" gdallocationinfo -wgs84 -valonly "$raster" > "$out"
    if [ "$(wc -l < "$out")" -ne "$(wc -l < "$pts")" ]; then
        echo "ERROR: $(wc -l < "$out") values for $(wc -l < "$pts") points from $raster" >&2
        exit 1
    fi
    # NoData of the raster, -9999 or below, and nan become empty values
    local nd n0
    nd=$(nodata_of "$raster")
    n0=$(awk -v nd="$nd" '$1!="" && ((nd!="" && ($1==nd || $1+0==nd+0)) || $1+0<=-9999 || tolower($1)~/nan/) {n++} END{print n+0}' "$out")
    awk -v nd="$nd" '{v=$1; if (v!="" && ((nd!="" && (v==nd || v+0==nd+0)) || v+0<=-9999 || tolower(v)~/nan/)) v=""; print v}' "$out" > "$out.nd" && mv "$out.nd" "$out"
    if [ "$n0" -gt 0 ]; then echo "  $n0 NoData values set empty (NoData ${nd:-not set})"; fi
}

# latitude,longitude,<name> csv from the point file and a value file
write_csv() {
    local name="$1" vals="$2" out="$3"
    (echo "latitude,longitude,${name}"; paste -d' ' "$PTS" "$vals" | awk '{print $2","$1","$3}') > "$out"
    echo "  $out: $(awk -F, 'NR>1 && $3!=""' "$out" | wc -l) of $N points with a value"
}

nodata_of() { gdalinfo "$1" | sed -n 's/.*NoData Value=//p' | head -n1; }

# ---------------------------------------------------------------- height, fch (Europe wide, straight from lit)
simple() {
    local name="$1" raster="$2"
    echo "[$name] $raster"
    values "$raster" "$PTS" "$WORK/$name.txt"
    write_csv "$name" "$WORK/$name.txt" "$OUTDIR/${STEM}_${name}.csv"
}
simple DTM_height "$LIT/Europe.tif"
simple DTM_height_norway "$LIT/Norway-dtm.tif"
simple fch_2021 "$LIT/fch/Tree_height_2021-cog.tif"

# ---------------------------------------------------------------- slope, aspect (country rasters + combined)
for kind in slope aspect; do
    files=()
    for c in "${COUNTRIES[@]}"; do
        r="$LIT/$kind/$c-$kind.tif"
        lc=$(tr '[:upper:]' '[:lower:]' <<< "$c")
        echo "[DTM_$kind $c] $r"
        values "$r" "$PTS" "$WORK/${kind}_$lc.txt"
        write_csv "DTM_$kind" "$WORK/${kind}_$lc.txt" "$OUTDIR/${STEM}_${kind}_${lc}.csv"
        nd=$(nodata_of "$r")
        # value file with NoData blanked, for the combined file
        awk -v nd="$nd" '{v=$1; if (v=="" || (nd!="" && (v==nd || v+0==nd+0)) || tolower(v)=="nan") v=""; print v}' "$WORK/${kind}_$lc.txt" > "$WORK/${kind}_${lc}_ok.txt"
        files+=("$WORK/${kind}_${lc}_ok.txt")
        echo "  NoData ${nd:-none}, max value $(awk '$1!="" {if (m=="" || $1+0>m) m=$1+0} END{print m}' "$WORK/${kind}_${lc}_ok.txt")"
    done
    # first country with a valid value
    paste -d'|' "${files[@]}" | awk -F'|' '{v=""; for (i=1; i<=NF; i++) if ($i!="") {v=$i; break}; print v}' > "$WORK/${kind}_all.txt"
    echo "[DTM_$kind combined]"
    write_csv "DTM_$kind" "$WORK/${kind}_all.txt" "$OUTDIR/${STEM}_${kind}.csv"
done

# ---------------------------------------------------------------- tpi, dtw, dto (cut per domain, then look up)
awk -v s="$LAT_SPLIT" '$2>=s {print NR, $1, $2}' "$PTS" > "$WORK/idx_scandi.txt"
awk -v s="$LAT_SPLIT" '$2<s {print NR, $1, $2}' "$PTS" > "$WORK/idx_alps.txt"
echo "domains: $(wc -l < "$WORK/idx_scandi.txt") Scandinavia, $(wc -l < "$WORK/idx_alps.txt") Alps points"

declare -A BIG=([tpi]="$LIT/tpi/Europe-2021-1-tpi.tif" [dtw]="$LIT/dtw/Europe-wbm-dtw-m.tif" [dto]="$LIT/dto/Europe-wbm-dto-m.tif")
for name in tpi dtw dto; do
    : > "$WORK/${name}_idx.txt"
    for dom in scandi alps; do
        idx="$WORK/idx_${dom}.txt"
        [ -s "$idx" ] || continue
        cut -d' ' -f2,3 "$idx" > "$WORK/pts_${dom}.txt"
        tif="$CUTDIR/${name}_${dom}_snowcap.tif"
        if [ ! -s "$tif" ]; then
            read -r ULX ULY LRX LRY <<< "$(awk 'NR==1{x0=x1=$1;y0=y1=$2} {if($1<x0)x0=$1;if($1>x1)x1=$1;if($2<y0)y0=$2;if($2>y1)y1=$2} END{printf "%.2f %.2f %.2f %.2f\n",x0-0.1,y1+0.1,x1+0.1,y0-0.1}' "$WORK/pts_${dom}.txt")"
            echo "[$name $dom] cutting $ULX $ULY $LRX $LRY -> $tif"
            gdal_translate -q -projwin_srs EPSG:4326 -projwin "$ULX" "$ULY" "$LRX" "$LRY" -co TILED=YES -co COMPRESS=DEFLATE -co BIGTIFF=YES "${BIG[$name]}" "$tif"
        else
            echo "[$name $dom] using existing $tif"
        fi
        values "$tif" "$WORK/pts_${dom}.txt" "$WORK/${name}_${dom}.txt"
        paste -d' ' <(cut -d' ' -f1 "$idx") "$WORK/${name}_${dom}.txt" >> "$WORK/${name}_idx.txt"
    done
    # back to the input order
    sort -n -k1,1 "$WORK/${name}_idx.txt" | awk '{print $2}' > "$WORK/${name}.txt"
    if [ "$(wc -l < "$WORK/${name}.txt")" -ne "$N" ]; then echo "ERROR: $name has $(wc -l < "$WORK/${name}.txt") values for $N points" >&2; exit 1; fi
    write_csv "$name" "$WORK/${name}.txt" "$OUTDIR/${STEM}_${name}.csv"
done

# ---------------------------------------------------------------- all in one table
# height from the Europe DTM (covers both domains the same way); slope and aspect fused from the country rasters
if [ "$TAG" = validation ]; then ALL="$OUTDIR/snowcap-dem-validation-${N}.txt"; else ALL="$OUTDIR/snowcap-dem-${N}.txt"; fi
COLS=(DTM_height DTM_slope DTM_aspect fch_2021 tpi dtw dto)
VALS=("$WORK/DTM_height.txt" "$WORK/slope_all.txt" "$WORK/aspect_all.txt" "$WORK/fch_2021.txt" "$WORK/tpi.txt" "$WORK/dtw.txt" "$WORK/dto.txt")
(IFS=,; echo "latitude,longitude,${COLS[*]}"; paste -d, <(awk '{print $2","$1}' "$PTS") "${VALS[@]}") > "$ALL"
echo "[all] $ALL: $(($(wc -l < "$ALL") - 1)) rows, columns: latitude,longitude,$(IFS=,; echo "${COLS[*]}")"
for i in "${!COLS[@]}"; do
    echo "  ${COLS[$i]}: $(awk -F, -v c=$((i + 3)) 'NR>1 && $c=="" {n++} END{print n+0}' "$ALL") empty"
done

echo "Done. Files in $OUTDIR: ${STEM}_*.csv and $(basename "$ALL")"