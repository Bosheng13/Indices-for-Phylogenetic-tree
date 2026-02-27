import numpy as np
import pandas as pd
from scipy.stats import entropy
import sys
import argparse
import matplotlib.pyplot as plt

# ------------------------------
# Command-line arguments
# ------------------------------
parser = argparse.ArgumentParser(description="Bootstrap analysis for gene family subfamily enrichment")
parser.add_argument('--file', type=str, required=True, 
                    help='Path to the input table file (CSV, TSV, or space-separated text)')
parser.add_argument('--sep', type=str, default=None,
                    help='Delimiter of the file: "," for CSV, "\\t" for TSV, " " for space-separated. Auto-detect if None.')
parser.add_argument('--bootstrap_sizes', nargs='+', type=int, default=[100, 500, 1000],
                    help='Bootstrap iteration counts, e.g. 100 500 1000')
parser.add_argument('--output_excel', type=str, default='bootstrap_raw_results.xlsx',
                    help='Output Excel file (one sheet per metric, raw bootstrap values)')
args = parser.parse_args()

# ------------------------------
# Step 1: Read input file
# ------------------------------
file_path = args.file

try:
    if args.sep:
        sep = args.sep
    else:
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            if ',' in first_line:
                sep = ','
            elif '\t' in first_line:
                sep = '\t'
            else:
                sep = r'\s+'

    df_raw = pd.read_csv(file_path, sep=sep, engine='python')

    print("Successfully read file: " + file_path)
    print("Preview of first few rows:")
    print(df_raw.head())

except Exception as e:
    print("Failed to read file: " + str(e))
    print("Please ensure the file format is correct: first row is header, subsequent rows are data.")
    sys.exit(1)

# ------------------------------
# Step 2: Data cleaning and structuring
# ------------------------------
# Assume first column is clade, second is species
clade_col = df_raw.columns[0]
species_col = df_raw.columns[1]

# Forward fill clade if missing
df_raw[clade_col] = df_raw[clade_col].replace('', np.nan).ffill()

# Set index to species
df = df_raw.set_index(species_col)
df = df.drop(columns=[clade_col])

# Convert to numeric
numeric_cols = df.columns
df[numeric_cols] = df[numeric_cols].astype(float).fillna(0).astype(int)

# Group species by clade
clade_groups = df_raw.groupby(clade_col)[species_col].apply(list).to_dict()

# ------------------------------
# Step 3: Metric calculation functions
# ------------------------------
def calculate_gini(proportions):
    p = np.sort(proportions)
    n = len(p)
    if n == 0:
        return 0.0
    return np.sum((2 * np.arange(1, n+1) - n - 1) * p) / (n * np.sum(p))

def calculate_shannon(proportions):
    return entropy(proportions) if np.sum(proportions) > 0 else 0.0

def calculate_evenness(shannon, richness):
    if richness <= 1:
        return 0.0
    return shannon / np.log(richness)

def compute_metrics(avg_copies):
    total_n = np.sum(avg_copies)
    if total_n == 0:
        return 0.0, 0.0, 0.0, 0.0
    
    proportions = np.array(avg_copies) / total_n
    proportions = proportions[proportions > 0]
    
    gini = calculate_gini(proportions)
    max_p = np.max(proportions) if len(proportions) > 0 else 0.0
    richness = len(proportions)
    shannon = calculate_shannon(proportions)
    evenness = calculate_evenness(shannon, richness)
    
    return gini, max_p, shannon, evenness

# ------------------------------
# Step 4: Bootstrap function
# ------------------------------
def bootstrap_metrics(subfamily, n_bootstrap):
    ginis, max_ps, shannons, evennesses = [], [], [], []
    
    for _ in range(n_bootstrap):
        resampled_avg = []
        for clade, species_list in clade_groups.items():
            num_species = len(species_list)
            if num_species == 0:
                resampled_avg.append(0.0)
                continue
                
            resampled_sp = np.random.choice(species_list, size=num_species, replace=True)
            clade_sum = df.loc[resampled_sp, subfamily].sum()
            avg = clade_sum / num_species
            resampled_avg.append(avg)
        
        g, m, s, e = compute_metrics(resampled_avg)
        ginis.append(g)
        max_ps.append(m)
        shannons.append(s)
        evennesses.append(e)
    
    return {
        'Gini': np.array(ginis),
        'Max_p_i': np.array(max_ps),
        'Shannon_H': np.array(shannons),
        'Evenness_E': np.array(evennesses)
    }

# ------------------------------
# Step 5: Run bootstrap and collect data
# ------------------------------
subfamilies = df.columns.tolist()
bootstrap_sizes = args.bootstrap_sizes

results = {}
for subfam in subfamilies:
    print("Bootstrapping subfamily: " + subfam)
    results[subfam] = {}
    
    for n in bootstrap_sizes:
        boot_results = bootstrap_metrics(subfam, n)
        results[subfam][n] = boot_results
        
        # Print cmd summary
        print(f"\nSubfamily: {subfam}, Bootstrap_Size: {n}")
        for metric in ['Gini', 'Max_p_i', 'Shannon_H', 'Evenness_E']:
            values = boot_results[metric]
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"{metric}: {mean_val:.6f} ± {std_val:.6f}")

# ------------------------------
# Step 6: Prepare wide DataFrames (rows = iterations, columns = subfamilies)
# ------------------------------
wide_dfs = {}
for metric in ['Gini', 'Max_p_i', 'Shannon_H', 'Evenness_E']:
    # Collect data for this metric
    data_dict = {}
    for i in range(max(bootstrap_sizes)):  # Rows up to max n_bootstrap
        row_name = f"bs_{i+1}"
        data_dict[row_name] = {}
        for subfam in subfamilies:
            # Use the largest bootstrap_size for simplicity; adjust if needed
            n = max(bootstrap_sizes)
            values = results[subfam][n][metric]
            if i < len(values):
                data_dict[row_name][subfam] = values[i]
            else:
                data_dict[row_name][subfam] = np.nan  # Pad if smaller n
    
    wide_dfs[metric] = pd.DataFrame(data_dict).T  # Transpose to rows = bs, columns = subfamilies

# ------------------------------
# Step 7: Save to Excel
# ------------------------------
with pd.ExcelWriter(args.output_excel, engine='openpyxl') as writer:
    for metric, df_metric in wide_dfs.items():
        df_metric.to_excel(writer, sheet_name=metric)

print("\nRaw bootstrap results saved to: " + args.output_excel)
print("Each sheet contains one metric.")
print("Rows = bootstrap iterations (bs_1, bs_2, ...)")
print("Columns = subfamilies")
print("Only summary (mean ± std) is printed to command line.")

# ------------------------------
# Step 8: Plotting - plot all subfamilies
# ------------------------------
num_metrics = 4
fig, axes = plt.subplots(num_metrics, 1, figsize=(12, 4 * num_metrics))  # Adjust height based on number of metrics

metrics = ['Gini', 'Max_p_i', 'Shannon_H', 'Evenness_E']
for i, metric in enumerate(metrics):
    ax = axes[i]
    num_subfamilies = len(subfamilies)
    x_positions = np.arange(num_subfamilies)
    for j, subfam in enumerate(subfamilies):
        for n in bootstrap_sizes:
            vals = results[subfam][n][metric]
            # Scatter with jitter to avoid overlap
            jitter = np.random.normal(0, 0.05, len(vals))
            ax.scatter([j + jitter], vals, alpha=0.5, s=10, label=f"{subfam} n={n}" if j == 0 else None)
    
    ax.set_title(f"{metric} Bootstrap Distributions (All Subfamilies)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(subfamilies, rotation=45, ha='right')
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('bootstrap_scatter_all.png', dpi=150)
print("Scatter plot for all subfamilies saved as bootstrap_scatter_all.png")