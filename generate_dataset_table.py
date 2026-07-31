from pathlib import Path
import sys
import pandas as pd
import re
import math

BASE_DIR = Path(".")

INDEX_2016_PATH = BASE_DIR / "dataset" / "index" / "v2016" / "INDEX_general_PL_data.2016"
INDEX_2020_PATH = BASE_DIR / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst"

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"

DATASETS = [
    {
        "dataset": "v2016 raw training set",
        "source": "PDBbind v2016",
        "role": "Training for CASF-2013",
        "split_file": "train_baseline_2016.txt",
    },
    {
        "dataset": "v2020.R1 raw training set",
        "source": "PDBbind v2020.R1",
        "role": "Training for CASF-2016",
        "split_file": "train_generalization_2020.txt",
    },
    {
        "dataset": "CASF-2013",
        "source": "CASF-2013 core set",
        "role": "Independent test",
        "split_file": "test_baseline_2013.txt",
    },
    {
        "dataset": "CASF-2016",
        "source": "CASF-2016 core set",
        "role": "Independent test",
        "split_file": "test_generalization_2016.txt",
    },
]

RAW_AFFINITY_PATTERN = re.compile(
    r"(Kd|Ki|IC50)\s*([=<>~]+)\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*(mM|uM|μM|µM|nM|pM|fM|M)",
    re.IGNORECASE,
)

def load_labels_from_indices():
    labels_dict = {}
    for index_path in [INDEX_2016_PATH, INDEX_2020_PATH]:
        if not index_path.exists():
            continue
            
        with index_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("#") or len(line.strip()) < 10:
                    continue
                parts = line.strip().split()
                pdb_id = parts[0].strip().lower()

                affinity_string = ""
                for part in parts[2:]:
                    if part.upper().startswith(("KD", "KI", "IC50")):
                        affinity_string = part
                        break

                if not affinity_string:
                    continue

                match = RAW_AFFINITY_PATTERN.search(affinity_string)
                if not match:
                    continue

                aff_type = match.group(1).upper()
                if aff_type == "KD": aff_type = "Kd"
                if aff_type == "KI": aff_type = "Ki"

                value = float(match.group(3))
                unit = match.group(4).lower()

                multiplier = 1.0
                if unit == "mm": multiplier = 1e-3
                elif unit in ["um", "μm", "µm"]: multiplier = 1e-6
                elif unit == "nm": multiplier = 1e-9
                elif unit == "pm": multiplier = 1e-12
                elif unit == "fm": multiplier = 1e-15

                molar_value = value * multiplier
                if molar_value <= 0:
                    continue
                
                pk_val = -math.log10(molar_value)

                labels_dict[pdb_id] = {
                    "PDB_ID": pdb_id,
                    "Affinity_Type": aff_type,
                    "pK": pk_val,
                }
                
    return pd.DataFrame(list(labels_dict.values()))

def read_id_list(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return {
        line.strip().lower()
        for line in file_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    }

def format_number(value):
    return f"{value:.2f}"

def main():
    labels = load_labels_from_indices()
    
    if labels.empty:
        raise ValueError("Failed to parse any labels from the INDEX files.")

    rows = []

    for dataset_info in DATASETS:
        split_path = SPLIT_DIR / dataset_info["split_file"]
        requested_ids = read_id_list(split_path)

        subset = labels[labels["PDB_ID"].isin(requested_ids)].copy()

        available_ids = set(subset["PDB_ID"])
        missing_ids = requested_ids - available_ids

        kd_count = int((subset["Affinity_Type"] == "Kd").sum())
        ki_count = int((subset["Affinity_Type"] == "Ki").sum())
        ic50_count = int((subset["Affinity_Type"] == "IC50").sum())
        total_n = len(subset)
        pk_values = subset["pK"].dropna()

        if len(pk_values) > 0:
            pk_min, pk_max, pk_median = pk_values.min(), pk_values.max(), pk_values.median()
            iqr = pk_values.quantile(0.75) - pk_values.quantile(0.25)
            pk_range = f"{format_number(pk_min)}–{format_number(pk_max)}"
            pk_median_iqr = f"{format_number(pk_median)} ({format_number(iqr)})"
        else:
            pk_range = "NA"
            pk_median_iqr = "NA"

        rows.append({
            "Dataset": dataset_info["dataset"],
            "Data source": dataset_info["source"],
            "Role": dataset_info["role"],
            "Total N": total_n,
            "Kd": kd_count,
            "Ki": ki_count,
            "IC50": ic50_count,
            "pK range": pk_range,
            "pK median (IQR)": pk_median_iqr,
        })

        if missing_ids:
            print(f"Warning: {dataset_info['dataset']} has {len(missing_ids)} IDs without labels in INDEX files.", file=sys.stderr)

    result = pd.DataFrame(rows)[
        ["Dataset", "Data source", "Role", "Total N", "Kd", "Ki", "IC50", "pK range", "pK median (IQR)"]
    ]

    print("\n" + result.to_string(index=False) + "\n")

    output_file = BASE_DIR / "results" / "raw_dataset_summary_table.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"Table saved to: {output_file}")

if __name__ == "__main__":
    main()