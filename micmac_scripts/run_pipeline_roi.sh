#!/usr/bin/env bash
# Dense matching restricted to a ground region of interest, with Malt UrbanMNE.
# The orientation is the same as in run_pipeline.sh (Compense-Figee5).
#
# Usage:
#   pixi run ./run_pipeline_roi.sh <project_dir> <name> <xmin> <ymin> <xmax> <ymax>
#
# name:       label for the output folders and the .ply.
# xmin..ymax: ground box in the same CRS/units as the orientation (Lambert-93 here).
#
# Each step's wall-clock time is printed and appended to <project_dir>/timings.txt.
# Stops at the first step that fails.
#
# Outputs:
#   MEC-<name>/        DSM (Z_Num*_DeZoom<ZOOMF>_STD-MALT.tif) + correlation maps
#   Ortho-MEC-<name>/  per-image orthos, mosaicked by Tawny into Orthophotomosaic.tif
#   ROI-PLY/<name>.ply point cloud from the DSM, shifted by OFFSET as in C3DC
#
# Before the first run, check these option names in your fork:
#   mm3d Malt -help      (BoxTerrain, DoOrtho, ZoomF)
#   mm3d Nuage2Ply -help (Attr, Offs)

set -euo pipefail

[[ $# -eq 6 ]] || { sed -n '5,7p' "$0"; exit 1; }
cd "$1"
NAME=$2
XMIN=$3; YMIN=$4; XMAX=$5; YMAX=$6

PAT='20FE.*\.tif'
ORI=Compense-Figee5-IGN69
OFFSET='[574000,6276000,0]'
ZOOMF=2              # same final resolution as the PIMs2Mnt run (ZoomF=2)
LOG=timings.txt
MEC=MEC-$NAME
PLYDIR=ROI-PLY       # all ROI point clouds go here, one <name>.ply per run

echo "=== run $(date '+%F %T')  ROI=[$XMIN,$YMIN,$XMAX,$YMAX] name=$NAME" | tee -a "$LOG"

# mm3d catches Ctrl+C and can still exit 0, so remember it ourselves and stop after the
# current step. Ctrl+C still reaches mm3d, so the running step stops too.
INTERRUPTED=0
trap 'INTERRUPTED=1' INT

step() {                       # step <name> <command...>
  local name=$1; shift
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  local dt=$((SECONDS - t0))
  local status="exit=$rc"
  if [[ $INTERRUPTED == 1 ]]; then status="INTERRUPTED (Ctrl+C)"; rc=130; fi
  printf '%-10s %02d:%02d:%02d  %s\n' "$name" $((dt/3600)) $((dt%3600/60)) $((dt%60)) "$status" | tee -a "$LOG"
  return $rc
}

# Dense matching in ground geometry, limited to the box. No GrapheHom/Tapioca needed:
# Malt only uses the orientation, not tie points.
step Malt  mm3d Malt UrbanMNE "$PAT" "$ORI" \
             BoxTerrain="[$XMIN,$YMIN,$XMAX,$YMAX]" \
             ZoomF=$ZOOMF DirMEC="$MEC" DoOrtho=1 NbVI=2 EZA=1

step Tawny mm3d Tawny "Ortho-$MEC/" RadiomEgal=0

# Point cloud from the last matching step (the one at ZoomF).
NUAGE=$(ls "$MEC"/NuageImProf_STD-MALT_Etape_*.xml | sort -V | tail -n 1)
mkdir -p "$PLYDIR"
step Ply   mm3d Nuage2Ply "$NUAGE" Attr="Ortho-$MEC/Orthophotomosaic.tif" \
             Offs="$OFFSET" Out="$PLYDIR/$NAME.ply"

echo "=== done $(date '+%F %T')" | tee -a "$LOG"