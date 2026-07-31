from pathlib import Path
import re
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURE_LAYOUT_VERSION = "bottom-panel-labels-v2"

BASE_DIR = Path(".")

INDEX_2016_PATH = BASE_DIR / "dataset" / "index" / "v2016" / "INDEX_general_PL_data.2016"
INDEX_2020_PATH = BASE_DIR / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst"

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"

OUTPUT_DIR = BASE_DIR / "results" / "dataset_description"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_RECORDS = OUTPUT_DIR / "dataset_records_for_three_panel_figure.csv"
OUTPUT_FIGURE_STEM = OUTPUT_DIR / "three_panel_dataset_figure"

SHOW_ALL_DATASETS_IN_BOXPLOT = True

DATASET_ORDER = [
    "v2016 raw training set",
    "v2020.R1 raw training set",
    "CASF-2013",
    "CASF-2016",
]

DATASET_DISPLAY = {
    "v2016 raw training set": "v2016 train",
    "v2020.R1 raw training set": "v2020 train",
    "CASF-2013": "CASF-2013",
    "CASF-2016": "CASF-2016",
}

DATASET_CONFIG = {
    "v2016 raw training set": {
        "split_file": "train_baseline_2016.txt",
        "source_index": "PDBbind v2016",
    },
    "v2020.R1 raw training set": {
        "split_file": "train_generalization_2020.txt",
        "source_index": "PDBbind v2020.R1",
    },
    "CASF-2013": {
        "split_file": "test_baseline_2013.txt",
        "source_index": "PDBbind v2016",
    },
    "CASF-2016": {
        "split_file": "test_generalization_2016.txt",
        "source_index": "PDBbind v2020.R1",
    },
}

AFFINITY_ORDER = ["Kd", "Ki", "IC50"]

STRUCTURE_ORDER = [
    "X-ray ≤1.5 Å",
    "X-ray 1.5–2.0 Å",
    "X-ray 2.0–2.5 Å",
    "X-ray 2.5–3.0 Å",
    "X-ray >3.0 Å",
    "NMR",
    "Unknown/Other",
]

RAW_AFFINITY_PATTERN = re.compile(
    r"(Kd|Ki|IC50)\s*([=<>~]+)\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*(mM|uM|μM|µM|nM|pM|fM|M)",
    re.IGNORECASE,
)

def read_id_list(path):
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return {
        line.strip().lower()
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    }

def classify_structure(resolution_text):
    value = str(resolution_text).strip()
    if value.upper() == "NMR":
        return {"experimental_method": "NMR", "resolution": np.nan, "structure_group": "NMR"}

    try:
        resolution = float(value)
    except ValueError:
        return {"experimental_method": "Unknown/Other", "resolution": np.nan, "structure_group": "Unknown/Other"}

    if resolution <= 1.5: group = "X-ray ≤1.5 Å"
    elif resolution <= 2.0: group = "X-ray 1.5–2.0 Å"
    elif resolution <= 2.5: group = "X-ray 2.0–2.5 Å"
    elif resolution <= 3.0: group = "X-ray 2.5–3.0 Å"
    else: group = "X-ray >3.0 Å"

    return {"experimental_method": "X-ray", "resolution": resolution, "structure_group": group}

def parse_structure_index(index_path, source_name):
    if not index_path.exists():
        raise FileNotFoundError(f"Index file not found: {index_path}")
    rows = []
    with index_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"): continue
            parts = stripped.split()
            if len(parts) < 2: continue
            
            pdb_id = parts[0].strip().lower()
            resolution_text = parts[1].strip()
            structure = classify_structure(resolution_text)
            rows.append({
                "pdb_id": pdb_id,
                "source_index": source_name,
                "resolution_text": resolution_text,
                **structure,
            })
            
    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError(f"No structure records parsed from {index_path}")
    return result.drop_duplicates(subset=["pdb_id"], keep="first")

def load_raw_labels_from_index():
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

                operator = match.group(2)
                value = float(match.group(3))
                unit = match.group(4).lower()

                multiplier = 1.0
                if unit == "mm": multiplier = 1e-3
                elif unit in ["um", "μm", "µm"]: multiplier = 1e-6
                elif unit == "nm": multiplier = 1e-9
                elif unit == "pm": multiplier = 1e-12
                elif unit == "fm": multiplier = 1e-15

                molar_value = value * multiplier
                if molar_value <= 0: continue
                pk_val = -math.log10(molar_value)

                labels_dict[pdb_id] = {
                    "pdb_id": pdb_id,
                    "affinity_type": aff_type,
                    "relation": operator,
                    "raw_value": value,
                    "unit": unit,
                    "pk_value": pk_val,
                }
    
    df = pd.DataFrame(list(labels_dict.values()))
    return df.dropna(subset=["pdb_id", "pk_value"]).drop_duplicates(subset=["pdb_id"], keep="first")

def fill_missing_structure_metadata(subset, primary_structure, fallback_structure):
    subset = subset.merge(primary_structure, on="pdb_id", how="left")
    missing_mask = subset["structure_group"].isna()
    if not missing_mask.any():
        return subset

    missing_ids = subset.loc[missing_mask, ["pdb_id"]]
    fallback = missing_ids.merge(fallback_structure, on="pdb_id", how="left").set_index("pdb_id")
    structure_columns = ["source_index", "resolution_text", "experimental_method", "resolution", "structure_group"]

    for row_index in subset.index[missing_mask]:
        pdb_id = subset.at[row_index, "pdb_id"]
        if pdb_id not in fallback.index: continue
        
        fallback_row = fallback.loc[pdb_id]
        if isinstance(fallback_row, pd.DataFrame):
            fallback_row = fallback_row.iloc[0]
            
        for column in structure_columns:
            subset.at[row_index, column] = fallback_row[column]
            
    return subset

def build_records():
    labels = load_raw_labels_from_index()
    structure_2016 = parse_structure_index(INDEX_2016_PATH, "PDBbind v2016")
    structure_2020 = parse_structure_index(INDEX_2020_PATH, "PDBbind v2020.R1")
    frames = []

    for dataset_name in DATASET_ORDER:
        config = DATASET_CONFIG[dataset_name]
        split_path = SPLIT_DIR / config["split_file"]
        dataset_ids = read_id_list(split_path)

        subset = labels[labels["pdb_id"].isin(dataset_ids)].copy()

        if config["source_index"] == "PDBbind v2016":
            subset = fill_missing_structure_metadata(subset, structure_2016, structure_2020)
        else:
            subset = fill_missing_structure_metadata(subset, structure_2020, structure_2016)

        subset["dataset"] = dataset_name
        missing_label_ids = dataset_ids - set(subset["pdb_id"])
        
        if missing_label_ids:
            print(f"Warning: {dataset_name} has {len(missing_label_ids)} IDs absent from INDEX labels.")
            
        frames.append(subset)

    records = pd.concat(frames, ignore_index=True)
    columns = [
        "pdb_id", "source_index", "resolution_text", "affinity_type", "relation", 
        "raw_value", "unit", "pk_value", "experimental_method", "resolution", 
        "structure_group", "dataset"
    ]
    records = records[columns]
    records.to_csv(OUTPUT_RECORDS, index=False, encoding="utf-8-sig")
    
    return records

def print_summary_table(records):
    rows = []
    for dataset_name in DATASET_ORDER:
        subset = records[records["dataset"] == dataset_name]
        values = subset["pk_value"].dropna()

        if values.empty:
            pk_range, pk_median_iqr = "NA", "NA"
        else:
            iqr = values.quantile(0.75) - values.quantile(0.25)
            pk_range = f"{values.min():.2f}–{values.max():.2f}"
            pk_median_iqr = f"{values.median():.2f} ({iqr:.2f})"

        source = DATASET_CONFIG[dataset_name]["source_index"]
        role = "Training" if "training" in dataset_name else "Independent test"

        rows.append({
            "Dataset": dataset_name,
            "Data source": source,
            "Role": role,
            "Total N": len(subset),
            "Kd": int((subset["affinity_type"] == "Kd").sum()),
            "Ki": int((subset["affinity_type"] == "Ki").sum()),
            "IC50": int((subset["affinity_type"] == "IC50").sum()),
            "pK range": pk_range,
            "pK median (IQR)": pk_median_iqr,
        })

    print("\n" + pd.DataFrame(rows).to_string(index=False) + "\n")

def plot_affinity_composition(ax, records):
    counts = records.groupby(["dataset", "affinity_type"]).size().unstack(fill_value=0).reindex(index=DATASET_ORDER, columns=AFFINITY_ORDER, fill_value=0)
    x = np.arange(len(DATASET_ORDER))
    bottom = np.zeros(len(DATASET_ORDER))

    for affinity_type in AFFINITY_ORDER:
        values = counts[affinity_type].to_numpy()
        ax.bar(x, values, bottom=bottom, label=affinity_type)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_DISPLAY[item] for item in DATASET_ORDER], rotation=20)
    ax.set_ylabel("Number of complexes")
    ax.set_title("Affinity label composition")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

def plot_pk_distribution(ax, records):
    datasets = DATASET_ORDER if SHOW_ALL_DATASETS_IN_BOXPLOT else DATASET_ORDER[:2]
    base_positions = [1, 3, 5]
    offsets = np.linspace(-0.36, 0.36, len(datasets))
    box_data, positions, dataset_indices = [], [], []

    for affinity_index, affinity_type in enumerate(AFFINITY_ORDER):
        base_position = base_positions[affinity_index]
        for dataset_index, dataset_name in enumerate(datasets):
            values = records.loc[(records["dataset"] == dataset_name) & (records["affinity_type"] == affinity_type), "pk_value"].dropna().to_numpy()
            if len(values) == 0: continue
            
            box_data.append(values)
            positions.append(base_position + offsets[dataset_index])
            dataset_indices.append(dataset_index)

    boxplot = ax.boxplot(box_data, positions=positions, widths=(0.16 if len(datasets) == 4 else 0.24), patch_artist=True, showfliers=False, manage_ticks=False)
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for patch, dataset_index in zip(boxplot["boxes"], dataset_indices):
        patch.set_facecolor(default_colors[dataset_index % len(default_colors)])
        patch.set_alpha(0.75)

    for median in boxplot["medians"]:
        median.set_color("black")
        median.set_linewidth(1.4)

    ax.set_xticks(base_positions)
    ax.set_xticklabels(AFFINITY_ORDER)
    ax.set_ylabel("pK")
    ax.set_title("pK distribution")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    handles = [plt.Line2D([0], [0], linewidth=8, color=default_colors[i % len(default_colors)]) for i in range(len(datasets))]
    ax.legend(handles, [DATASET_DISPLAY[item] for item in datasets], frameon=False, fontsize=8)

def plot_structure_distribution(ax, records):
    counts = records.groupby(["dataset", "structure_group"]).size().unstack(fill_value=0).reindex(index=DATASET_ORDER, columns=STRUCTURE_ORDER, fill_value=0)
    percentages = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    percentages = percentages.fillna(0)

    x = np.arange(len(DATASET_ORDER))
    bottom = np.zeros(len(DATASET_ORDER))

    for structure_group in STRUCTURE_ORDER:
        values = percentages[structure_group].to_numpy()
        ax.bar(x, values, bottom=bottom, label=structure_group)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_DISPLAY[item] for item in DATASET_ORDER], rotation=20)
    ax.set_ylabel("Percentage of complexes (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Structure and resolution distribution")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5, bbox_to_anchor=(1.02, 1), loc="upper left")

def make_figure(records):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    plot_affinity_composition(axes[0], records)
    plot_pk_distribution(axes[1], records)
    plot_structure_distribution(axes[2], records)
    fig.tight_layout(rect=[0, 0.10, 1, 1])

    for ax, panel_label in zip(axes, ["(a)", "(b)", "(c)"]):
        position = ax.get_position()
        fig.text((position.x0 + position.x1) / 2, 0.025, panel_label, ha="center", va="bottom", fontsize=12)

    fig.savefig(f"{OUTPUT_FIGURE_STEM}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUTPUT_FIGURE_STEM}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUTPUT_FIGURE_STEM}.tif", dpi=600, format="tiff", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

def main():
    print(f"Figure layout version: {FIGURE_LAYOUT_VERSION}")
    print("Parsing affinity data directly from official INDEX files...")
    records = build_records()
    print_summary_table(records)
    make_figure(records)
    print("Generated files:")
    print(OUTPUT_RECORDS)
    print(f"{OUTPUT_FIGURE_STEM}.png")
    print(f"{OUTPUT_FIGURE_STEM}.pdf")
    print(f"{OUTPUT_FIGURE_STEM}.tif")

if __name__ == "__main__":
    main()