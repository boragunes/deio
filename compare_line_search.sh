#!/bin/bash
# compare_line_search.sh — Run A/B comparison of STEREO_LINE_SEARCH modes
#
# Supports both DVIO (RGB+IMU, evaluate_m3ed_i.py) and DEIO (Event+IMU, evaluate_m3ed_eiv.py).
#
# Usage:
#   ./compare_line_search.sh <data.h5> <gt.txt> [config] [extra_args...]
#
# The script auto-detects DVIO vs DEIO based on --eval flag:
#   --eval eiv    → evaluate_m3ed_eiv.py (DEIO, event+IMU) [default]
#   --eval i      → evaluate_m3ed_i.py   (DVIO, RGB+IMU)
#
# Examples:
#   # DVIO (RGB+IMU):
#   ./compare_line_search.sh /path/to/data.h5 /path/to/gt.txt --eval i
#
#   # DEIO (Event+IMU) with custom config:
#   ./compare_line_search.sh /path/to/data.h5 /path/to/gt.txt --eval eiv config/default.yaml --period 100
#
#   # DVIO with stride and clahe:
#   ./compare_line_search.sh /path/to/data.h5 /path/to/gt.txt --eval i config/default.yaml --stride 2 --clahe

set -euo pipefail

# --- Parse our custom flags before passthrough ---
EVAL_MODE="eiv"  # default: event+IMU (DEIO)

if [ $# -lt 2 ]; then
    echo "Usage: $0 <data.h5> <gt.txt> [--eval i|eiv] [config] [extra_args...]"
    echo ""
    echo "  --eval eiv  → DEIO (event+IMU) via evaluate_m3ed_eiv.py [default]"
    echo "  --eval i    → DVIO (RGB+IMU)   via evaluate_m3ed_i.py"
    exit 1
fi

DATA_H5="$1"
GT="$2"
shift 2

# Check for --eval flag
if [ "${1:-}" = "--eval" ]; then
    EVAL_MODE="$2"
    shift 2
fi

CONFIG="${1:-config/default.yaml}"
# Only shift if arg doesn't start with -- (i.e., it's a config path)
if [ $# -gt 0 ] && [[ ! "$1" == --* ]]; then
    shift
fi

# Set eval script based on mode
case "$EVAL_MODE" in
    i)
        EVAL_SCRIPT="eval/evaluate_m3ed_i.py"
        EVAL_LABEL="DVIO (RGB+IMU)"
        ;;
    eiv)
        EVAL_SCRIPT="eval/evaluate_m3ed_eiv.py"
        EVAL_LABEL="DEIO (Event+IMU)"
        ;;
    *)
        echo "Error: Unknown eval mode '$EVAL_MODE'. Use 'i' or 'eiv'."
        exit 1
        ;;
esac

SCENE=$(basename "$DATA_H5" .h5)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR="comparison_${SCENE}_${TIMESTAMP}"
mkdir -p "$OUTDIR"

echo "=============================================="
echo "  STEREO_LINE_SEARCH A/B Comparison"
echo "=============================================="
echo "  Eval:   $EVAL_LABEL ($EVAL_SCRIPT)"
echo "  Data:   $DATA_H5"
echo "  GT:     $GT"
echo "  Config: $CONFIG"
echo "  Output: $OUTDIR/"
echo "  Extra:  $*"
echo "=============================================="

# --- Run A: Baseline (LINE_SEARCH=off) ---
echo ""
echo "[A] Running baseline (STEREO_LINE_SEARCH=off)..."
python "$EVAL_SCRIPT" "$DATA_H5" \
    --gt "$GT" \
    --config "$CONFIG" \
    --opts STEREO_LINE_SEARCH off \
    --save_trajectory \
    --plot \
    --name "_baseline" \
    "$@" 2>&1 | tee "$OUTDIR/log_baseline.txt"

# Copy outputs
cp -f "saved_trajectories/M3ED_${SCENE}_baseline.txt" "$OUTDIR/" 2>/dev/null || true
cp -f "trajectory_plots/M3ED_${SCENE}_baseline.pdf" "$OUTDIR/" 2>/dev/null || true

# --- Run B: Line search (LINE_SEARCH=mask) ---
echo ""
echo "[B] Running line search (STEREO_LINE_SEARCH=mask)..."
python "$EVAL_SCRIPT" "$DATA_H5" \
    --gt "$GT" \
    --config "$CONFIG" \
    --opts STEREO_LINE_SEARCH mask \
    --save_trajectory \
    --plot \
    --name "_linesearch" \
    "$@" 2>&1 | tee "$OUTDIR/log_linesearch.txt"

# Copy outputs
cp -f "saved_trajectories/M3ED_${SCENE}_linesearch.txt" "$OUTDIR/" 2>/dev/null || true
cp -f "trajectory_plots/M3ED_${SCENE}_linesearch.pdf" "$OUTDIR/" 2>/dev/null || true

# --- Extract and compare ATE ---
echo ""
echo "=============================================="
echo "  Results Summary"
echo "=============================================="

ATE_BASE=$(grep "^ATE:" "$OUTDIR/log_baseline.txt" | head -1 | awk '{print $2}')
ATE_LINE=$(grep "^ATE:" "$OUTDIR/log_linesearch.txt" | head -1 | awk '{print $2}')

echo "  Mode:                    $EVAL_LABEL"
echo "  Baseline ATE (RMSE):     ${ATE_BASE:-N/A}"
echo "  Line Search ATE (RMSE):  ${ATE_LINE:-N/A}"

if [ -n "${ATE_BASE:-}" ] && [ -n "${ATE_LINE:-}" ]; then
    python3 -c "
b, l = float('$ATE_BASE'), float('$ATE_LINE')
diff = l - b
pct = (diff / b) * 100 if b > 0 else 0
symbol = '+' if diff > 0 else ''
print(f'  Difference:              {symbol}{diff:.4f} ({symbol}{pct:.1f}%)')
if l < b:
    print(f'  --> Line search is BETTER by {-pct:.1f}%')
elif l > b:
    print(f'  --> Baseline is BETTER by {pct:.1f}%')
else:
    print(f'  --> Results are identical')
"
fi

# --- Extract weight statistics ---
echo ""
echo "--- Weight Statistics (last 10 reports) ---"
echo ""
echo "  [Baseline]"
grep "\[Weights" "$OUTDIR/log_baseline.txt" | tail -10 || echo "  (no weight diagnostics found)"
echo ""
echo "  [Line Search]"
grep "\[Weights" "$OUTDIR/log_linesearch.txt" | tail -10 || echo "  (no weight diagnostics found)"

# --- Summary file ---
cat > "$OUTDIR/summary.txt" <<EOF
STEREO_LINE_SEARCH A/B Comparison
==================================
Date:     $(date)
Mode:     $EVAL_LABEL ($EVAL_SCRIPT)
Data:     $DATA_H5
GT:       $GT
Config:   $CONFIG
Scene:    $SCENE

Results:
  Baseline ATE (RMSE):     ${ATE_BASE:-N/A}
  Line Search ATE (RMSE):  ${ATE_LINE:-N/A}

Files:
  $OUTDIR/log_baseline.txt
  $OUTDIR/log_linesearch.txt
  $OUTDIR/M3ED_${SCENE}_baseline.txt
  $OUTDIR/M3ED_${SCENE}_linesearch.txt
  $OUTDIR/M3ED_${SCENE}_baseline.pdf
  $OUTDIR/M3ED_${SCENE}_linesearch.pdf
EOF

echo ""
echo "Full results saved to $OUTDIR/summary.txt"
echo "Done."
