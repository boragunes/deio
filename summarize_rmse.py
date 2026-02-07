#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os

# ----------------------------
# CONFIGURATION
# ----------------------------
# Update these paths to match your Bash script settings
INPUT_CSV = "/home/bora/Algorithms/stereo-deio/yeah/rmse_raw.csv"
OUT_TEX   = "/home/bora/Algorithms/stereo-deio/rmse_median_table.tex"

# ----------------------------
# 1. LOAD DATA
# ----------------------------
if not os.path.exists(INPUT_CSV):
    print(f"Error: Input file not found at {INPUT_CSV}")
    exit(1)

df_raw = pd.read_csv(INPUT_CSV)

# Ensure 'rmse' is numeric
df_raw['rmse'] = pd.to_numeric(df_raw['rmse'], errors='coerce')

# Ensure 'period' is numeric (so rows sort 10, 20, 100 correctly, not 10, 100, 20)
df_raw['period'] = pd.to_numeric(df_raw['period'], errors='coerce')

# ----------------------------
# 2. CALCULATE MEDIAN & PIVOT
# ----------------------------
# We want: Rows = Period, Columns = Sequence, Values = Median RMSE of trials
# index='period' -> Rows will be the periods
# columns='sequence' -> Columns will be the sequences
# aggfunc='median' -> Take the median of the trials
df_pivot = df_raw.pivot_table(
    index='period', 
    columns='sequence', 
    values='rmse', 
    aggfunc='median'
)

# Sort rows by period (numeric ascending)
df_pivot.sort_index(inplace=True)

# ----------------------------
# 3. IDENTIFY BEST VALUES (Per Sequence)
# ----------------------------
# Find the minimum RMSE in each column (sequence) for bolding
col_mins = df_pivot.min(axis=0)

# ----------------------------
# 4. FORMAT VALUES FOR LATEX
# ----------------------------
def format_cell(val, col_name):
    if pd.isna(val):
        return "--"
    
    # Check if this value is the minimum for its column (sequence)
    is_best = np.isclose(val, col_mins[col_name], atol=1e-6)
    
    str_val = f"{val:.3f}"
    
    if is_best:
        return r"\textbf{" + str_val + "}"
    return str_val

# Create a formatter DataFrame
df_fmt = pd.DataFrame(index=df_pivot.index, columns=df_pivot.columns)

for col in df_pivot.columns:
    df_fmt[col] = df_pivot[col].apply(lambda v: format_cell(v, col))

# ----------------------------
# 5. GENERATE LATEX HEADERS
# ----------------------------
# Clean up sequence names for the header
# e.g., "spot_forest_road_1" -> "spot forest road 1"
# You might want to abbreviate these further if the table is too wide
latex_columns = [
    c.replace("_", " ").replace("spot", "").strip().title() # Simple cleanup
    for c in df_pivot.columns
]

# ----------------------------
# 6. BUILD LATEX TABLE
# ----------------------------
latex = []
latex.append(r"\begin{table}[t]")
latex.append(r"\centering")
latex.append(r"\caption{Median ATE RMSE over trials (lowest per sequence in bold). Rows indicate Period.}")
latex.append(r"\label{tab:median_ate}")
# Resize to fit linewidth because sequence names can be long
latex.append(r"\resizebox{\linewidth}{!}{")
latex.append(r"\begin{tabular}{l" + "c" * len(df_pivot.columns) + "}")
latex.append(r"\toprule")

# Header Row
header = r"\textbf{Period} & " + " & ".join(latex_columns) + r" \\"
latex.append(header)
latex.append(r"\midrule")

# Data Rows
for period in df_fmt.index:
    # 'period' is the index, row_vals are the formatted strings
    row_vals = df_fmt.loc[period].values
    row_str = f"{period} & " + " & ".join(row_vals) + r" \\"
    latex.append(row_str)

latex.append(r"\bottomrule")
latex.append(r"\end{tabular}}")
latex.append(r"\end{table}")

# ----------------------------
# 7. WRITE OUTPUT
# ----------------------------
with open(OUT_TEX, "w") as f:
    f.write("\n".join(latex))

print(f"Processing complete.")
print(f"Input:  {len(df_raw)} rows from {INPUT_CSV}")
print(f"Output: Table with {len(df_fmt)} periods and {len(df_fmt.columns)} sequences.")
print(f"Written to → {OUT_TEX}")