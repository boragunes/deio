#!/bin/bash
# run_m3ed_benchmark.sh — Full ablation: 3 line-search modes × 2 rectify modes = 6 combos
#
# Usage:
#   ./run_m3ed_benchmark.sh [num_trials]
#
# Examples:
#   ./run_m3ed_benchmark.sh       # 1 trial per combo per sequence
#   ./run_m3ed_benchmark.sh 3     # 3 trials per combo per sequence

set -uo pipefail

M3ED_ROOT="/home/bora/m3ed/m3ed"
CONFIG="config/superfast.yaml"
SCALE=0.5
EVAL_SCRIPT="eval/evaluate_m3ed_eiv.py"
NUM_TRIALS="${1:-1}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR="benchmark_ablation_${TIMESTAMP}"

mkdir -p "$OUTDIR"

# ── Ablation grid ──────────────────────────────────────────────────
LINE_SEARCH_MODES=("off" "mask" "1d")
RECTIFY_MODES=("norect" "rect")     # norect = no flag,  rect = --stereo_rectify

# ── Collect valid sequences ────────────────────────────────────────
SEQUENCES=()
for d in "$M3ED_ROOT"/*/; do
    name=$(basename "$d")
    h5=$(ls "$d"/${name}_data.h5 2>/dev/null | head -1)
    gt=$(ls "$d"/${name}_pose_evo_gt.txt 2>/dev/null | head -1)
    if [ -n "$h5" ] && [ -n "$gt" ]; then
        SEQUENCES+=("$name")
    fi
done

NUM_SEQS=${#SEQUENCES[@]}
NUM_COMBOS=$(( ${#LINE_SEARCH_MODES[@]} * ${#RECTIFY_MODES[@]} ))
TOTAL_RUNS=$(( NUM_SEQS * NUM_COMBOS * NUM_TRIALS ))

echo "=============================================="
echo "  M3ED Ablation Benchmark — DEIO"
echo "=============================================="
echo "  Sequences:       $NUM_SEQS"
echo "  Trials/combo:    $NUM_TRIALS"
echo "  Combos:          $NUM_COMBOS  (${LINE_SEARCH_MODES[*]} × ${RECTIFY_MODES[*]})"
echo "  Total runs:      $TOTAL_RUNS"
echo "  Config:          $CONFIG"
echo "  Scale:           $SCALE"
echo "  Output:          $OUTDIR/"
echo "=============================================="
echo ""
echo "Sequences:"
for seq in "${SEQUENCES[@]}"; do
    echo "  - $seq"
done
echo ""

# ── CSV header ─────────────────────────────────────────────────────
CSV="$OUTDIR/results.csv"
echo "sequence,line_search,rectify,trial,ate_rmse,status" > "$CSV"

RUN=0

for ls_mode in "${LINE_SEARCH_MODES[@]}"; do
    for rect_mode in "${RECTIFY_MODES[@]}"; do

        COMBO_TAG="ls_${ls_mode}_${rect_mode}"
        COMBO_DIR="$OUTDIR/$COMBO_TAG"
        mkdir -p "$COMBO_DIR"

        # Build the rectify flag
        RECTIFY_FLAG=""
        if [ "$rect_mode" = "rect" ]; then
            RECTIFY_FLAG="--stereo_rectify"
        fi

        echo ""
        echo "=============================================="
        echo "  Combo: LINE_SEARCH=$ls_mode  RECTIFY=$rect_mode"
        echo "=============================================="

        for seq in "${SEQUENCES[@]}"; do
            H5="$M3ED_ROOT/$seq/${seq}_data.h5"
            GT="$M3ED_ROOT/$seq/${seq}_pose_evo_gt.txt"

            for trial in $(seq 1 "$NUM_TRIALS"); do
                RUN=$((RUN + 1))
                TAG="${seq}_${COMBO_TAG}_trial${trial}"
                LOGFILE="$COMBO_DIR/log_${TAG}.txt"

                echo "----------------------------------------------"
                echo "[$RUN / $TOTAL_RUNS] $seq | ls=$ls_mode rect=$rect_mode trial=$trial"
                echo "----------------------------------------------"

                ATE="FAIL"
                STATUS="fail"

                python "$EVAL_SCRIPT" "$H5" \
                    --gt "$GT" \
                    --config "$CONFIG" \
                    --scale "$SCALE" \
                    --opts STEREO_LINE_SEARCH "$ls_mode" \
                    $RECTIFY_FLAG \
                    --save_trajectory \
                    --plot \
                    --name "_${TAG}" \
                    2>&1 | tee "$LOGFILE"

                # Extract ATE from log
                ATE_VAL=$(grep "^ATE:" "$LOGFILE" | head -1 | awk '{print $2}')
                if [ -n "$ATE_VAL" ]; then
                    ATE="$ATE_VAL"
                    STATUS="ok"
                fi

                echo "$seq,$ls_mode,$rect_mode,$trial,$ATE,$STATUS" >> "$CSV"

                # Copy trajectory and plot into combo dir
                cp -f "saved_trajectories/M3ED_${seq}_data_${TAG}.txt" "$COMBO_DIR/" 2>/dev/null || true
                cp -f "trajectory_plots/M3ED_${seq}_data_${TAG}.pdf" "$COMBO_DIR/" 2>/dev/null || true

                echo ""
            done
        done
    done
done

# ══════════════════════════════════════════════════════════════════
#  Summary table  (Python)
# ══════════════════════════════════════════════════════════════════
echo ""
echo "=============================================="
echo "  Ablation Complete — Generating Summary"
echo "=============================================="
echo ""

python3 - "$CSV" "$OUTDIR" <<'PYEOF'
import sys, csv, statistics
from collections import defaultdict

csv_path = sys.argv[1]
outdir = sys.argv[2]

with open(csv_path) as f:
    rows = list(csv.DictReader(f))

# ── group: (line_search, rectify, sequence) → list of ATE values ──
grouped = defaultdict(list)
for r in rows:
    key = (r["line_search"], r["rectify"], r["sequence"])
    if r["status"] == "ok":
        grouped[key].append(float(r["ate_rmse"]))
    else:
        grouped[key].append(None)

# Unique axes
combos = sorted({(r["line_search"], r["rectify"]) for r in rows},
                key=lambda c: (["off","mask","1d"].index(c[0]), c[1]))
sequences = sorted({r["sequence"] for r in rows})

# ── Compute medians per (combo, sequence) ──
medians = {}
for combo in combos:
    for seq in sequences:
        vals = [v for v in grouped[(combo[0], combo[1], seq)] if v is not None]
        medians[(combo, seq)] = statistics.median(vals) if vals else None

# ── Print per-sequence comparison table ──
combo_labels = [f"{ls}|{'rect' if rc=='rect' else 'no-rect'}" for ls, rc in combos]
col_w = max(12, max(len(l) for l in combo_labels) + 2)
seq_w = 45

header = f"{'Sequence':<{seq_w}}" + "".join(f"{l:>{col_w}}" for l in combo_labels)
sep = "-" * len(header)

print(header)
print(sep)

combo_seq_medians = defaultdict(list)  # combo → list of per-seq medians (for overall)

for seq in sequences:
    line = f"{seq:<{seq_w}}"
    for combo in combos:
        val = medians[(combo, seq)]
        if val is not None:
            combo_seq_medians[combo].append(val)
            line += f"{val:>{col_w}.3f}"
        else:
            line += f"{'FAIL':>{col_w}}"
    print(line)

print(sep)

# ── Overall row (median of per-sequence medians) ──
line = f"{'OVERALL (median of medians)':<{seq_w}}"
for combo in combos:
    vals = combo_seq_medians[combo]
    if vals:
        line += f"{statistics.median(vals):>{col_w}.3f}"
    else:
        line += f"{'--':>{col_w}}"
print(line)

# ── Mean row ──
line = f"{'OVERALL (mean of medians)':<{seq_w}}"
for combo in combos:
    vals = combo_seq_medians[combo]
    if vals:
        line += f"{sum(vals)/len(vals):>{col_w}.3f}"
    else:
        line += f"{'--':>{col_w}}"
print(line)

# ── Success count ──
line = f"{'Sequences succeeded':<{seq_w}}"
for combo in combos:
    ok = sum(1 for seq in sequences if medians[(combo, seq)] is not None)
    line += f"{f'{ok}/{len(sequences)}':>{col_w}}"
print(line)

print()

# ── Also write a clean CSV summary ──
summary_path = f"{outdir}/summary.csv"
with open(summary_path, "w", newline="") as sf:
    writer = csv.writer(sf)
    writer.writerow(["sequence"] + combo_labels)
    for seq in sequences:
        row = [seq]
        for combo in combos:
            val = medians[(combo, seq)]
            row.append(f"{val:.4f}" if val is not None else "FAIL")
        writer.writerow(row)
    # Overall rows
    writer.writerow(["OVERALL_MEDIAN"] + [
        f"{statistics.median(combo_seq_medians[c]):.4f}" if combo_seq_medians[c] else "--"
        for c in combos
    ])
    writer.writerow(["OVERALL_MEAN"] + [
        f"{sum(combo_seq_medians[c])/len(combo_seq_medians[c]):.4f}" if combo_seq_medians[c] else "--"
        for c in combos
    ])

print(f"Summary CSV: {summary_path}")
PYEOF

echo ""
echo "Results CSV: $CSV"
echo "Full logs:   $OUTDIR/"
echo "Done."
