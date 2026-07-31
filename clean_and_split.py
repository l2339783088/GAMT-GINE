import os
import csv
import math
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INDEX_2016_PATH = PROJECT_ROOT / "dataset" / "index" / "v2016" / "INDEX_general_PL_data.2016"
INDEX_2020_PATH = PROJECT_ROOT / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst"

CASF_2013_DIR = PROJECT_ROOT / "dataset" / "coreset_CASF-2013"
CASF_2016_DIR = PROJECT_ROOT / "dataset" / "coreset_CASF-2016"

CLEAN_DATA_DIR = PROJECT_ROOT / "processed_data" / "clean_pipeline"
SPLITS_DIR = CLEAN_DATA_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_BASELINE_FILE = SPLITS_DIR / "train_baseline_2016_clean.txt"
TEST_BASELINE_FILE = SPLITS_DIR / "test_baseline_2013_clean.txt"
TRAIN_GENERALIZATION_FILE = SPLITS_DIR / "train_generalization_2020_clean.txt"
TEST_GENERALIZATION_FILE = SPLITS_DIR / "test_generalization_2016_clean.txt"
CLEANED_LABELS_FILE = SPLITS_DIR / "cleaned_labels_v2020.csv"


def get_raw_ids_only(index_path):
    raw_ids = set()

    if not index_path.exists():
        print(f"Error: Index file not found: {index_path}")
        return raw_ids

    with open(index_path, "r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            if line.startswith("#") or len(line.strip()) < 4:
                continue

            pdb_id = line.split()[0].strip().lower()

            if len(pdb_id) == 4:
                raw_ids.add(pdb_id)

    return raw_ids


def parse_affinity(affinity_string):
    pattern = re.compile(
        r"(Kd|Ki|IC50)\s*([=<>~]+)\s*([0-9.]+)\s*(M|mM|uM|nM|pM|fM)",
        re.IGNORECASE
    )
    match = pattern.search(affinity_string)

    if not match:
        return None, None, None

    affinity_type = match.group(1).upper()

    if affinity_type == "KD":
        affinity_type = "Kd"
    elif affinity_type == "KI":
        affinity_type = "Ki"

    operator = match.group(2)
    value = float(match.group(3))
    unit = match.group(4).lower()

    multiplier = 1.0

    if unit == "mm":
        multiplier = 1e-3
    elif unit == "um":
        multiplier = 1e-6
    elif unit == "nm":
        multiplier = 1e-9
    elif unit == "pm":
        multiplier = 1e-12
    elif unit == "fm":
        multiplier = 1e-15

    molar_value = value * multiplier

    if molar_value <= 0:
        return None, None, None

    pk_value = -math.log10(molar_value)

    return affinity_type, pk_value, operator


def clean_and_parse_2020_index(index_path):
    valid_ids = set()
    all_raw_ids = set()
    labels_dict = {}

    stats = {
        "total_raw": 0,
        "nmr_dropped": 0,
        "low_res_dropped": 0,
        "kd_kept": 0,
        "ki_kept": 0,
        "ic50_kept": 0,
        "parse_error": 0,
        "ambi_lt": 0,
        "ambi_le": 0,
        "ambi_apx": 0,
        "ambi_gt": 0
    }

    if not index_path.exists():
        print(f"Error: Index file not found: {index_path}")
        return valid_ids, labels_dict, all_raw_ids

    with open(index_path, "r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            if line.startswith("#") or len(line.strip()) < 10:
                continue

            stats["total_raw"] += 1
            parts = line.strip().split()
            pdb_id = parts[0].strip().lower()
            all_raw_ids.add(pdb_id)

            resolution_string = parts[1].strip()
            affinity_string = ""

            for part in parts[2:]:
                if part.upper().startswith(("KD", "KI", "IC50")):
                    affinity_string = part
                    break

            if not affinity_string:
                stats["parse_error"] += 1
                continue

            if resolution_string.upper() == "NMR":
                stats["nmr_dropped"] += 1
                continue

            try:
                if float(resolution_string) > 3.0:
                    stats["low_res_dropped"] += 1
                    continue
            except ValueError:
                pass

            affinity_type, pk_value, operator = parse_affinity(affinity_string)

            if affinity_type is None:
                stats["parse_error"] += 1
                continue

            if operator != "=":
                if operator == "<":
                    stats["ambi_lt"] += 1
                elif operator == "<=":
                    stats["ambi_le"] += 1
                elif operator == "~":
                    stats["ambi_apx"] += 1
                else:
                    stats["ambi_gt"] += 1
                continue

            if affinity_type == "Kd":
                stats["kd_kept"] += 1
            elif affinity_type == "Ki":
                stats["ki_kept"] += 1
            elif affinity_type == "IC50":
                stats["ic50_kept"] += 1

            valid_ids.add(pdb_id)
            labels_dict[pdb_id] = {
                "PDB_ID": pdb_id,
                "Affinity_Type": affinity_type,
                "pK": pk_value,
                "Raw_String": affinity_string
            }

    total_ambiguous = (
        stats["ambi_lt"]
        + stats["ambi_le"]
        + stats["ambi_apx"]
        + stats["ambi_gt"]
    )

    print(f"v2020.R1 raw entries: {stats['total_raw']}")
    print(
        f"Dropped NMR entries: {stats['nmr_dropped']} | "
        f"Dropped low-resolution entries above 3.0 A: {stats['low_res_dropped']}"
    )
    print(
        f"Dropped ambiguous entries: {total_ambiguous} "
        f"(<: {stats['ambi_lt']}, <=: {stats['ambi_le']}, "
        f"~: {stats['ambi_apx']}, > or >=: {stats['ambi_gt']})"
    )

    if stats["parse_error"] > 0:
        print(f"Parse errors: {stats['parse_error']}")

    print(
        f"Valid retained entries: {len(valid_ids)} "
        f"(Kd: {stats['kd_kept']}, Ki: {stats['ki_kept']}, "
        f"IC50: {stats['ic50_kept']})"
    )

    return valid_ids, labels_dict, all_raw_ids


def get_ids_from_dir(directory_path):
    ids = set()

    if not directory_path.exists():
        print(f"Error: Dataset directory not found: {directory_path}")
        return ids

    for item_name in os.listdir(directory_path):
        item_path = directory_path / item_name

        if len(item_name) == 4 and item_path.is_dir():
            ids.add(item_name.lower())

    return ids


def save_list(id_set, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        for pdb_id in sorted(id_set):
            file.write(f"{pdb_id}\n")

    return len(id_set)


def screen_data():
    raw_ids_2016 = get_raw_ids_only(INDEX_2016_PATH)
    clean_ids_2020, labels_2020, raw_ids_2020 = clean_and_parse_2020_index(
        INDEX_2020_PATH
    )

    if not raw_ids_2016 or not clean_ids_2020:
        print("Error: Data extraction failed.")
        return

    reliable_2016_clean_ids = raw_ids_2016.intersection(clean_ids_2020)
    total_dropped = len(raw_ids_2016) - len(reliable_2016_clean_ids)
    abandoned_by_2020 = raw_ids_2016 - raw_ids_2020
    failed_2020_cleaning = (
        raw_ids_2016.intersection(raw_ids_2020)
    ) - clean_ids_2020

    casf_2013_ids = get_ids_from_dir(CASF_2013_DIR)
    casf_2016_ids = get_ids_from_dir(CASF_2016_DIR)

    if not casf_2013_ids or not casf_2016_ids:
        print("Error: One or more CASF directories contain no PDB folders.")
        return

    test_baseline_ids = casf_2013_ids.intersection(clean_ids_2020)
    test_generalization_ids = casf_2016_ids.intersection(clean_ids_2020)

    train_baseline_ids = reliable_2016_clean_ids - test_baseline_ids
    train_generalization_ids = clean_ids_2020 - test_generalization_ids

    baseline_train_count = save_list(
        train_baseline_ids,
        TRAIN_BASELINE_FILE
    )
    baseline_test_count = save_list(
        test_baseline_ids,
        TEST_BASELINE_FILE
    )
    generalization_train_count = save_list(
        train_generalization_ids,
        TRAIN_GENERALIZATION_FILE
    )
    generalization_test_count = save_list(
        test_generalization_ids,
        TEST_GENERALIZATION_FILE
    )

    with open(
        CLEANED_LABELS_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["PDB_ID", "Affinity_Type", "pK", "Raw_String"]
        )
        writer.writeheader()

        for pdb_id in sorted(clean_ids_2020):
            writer.writerow(labels_2020[pdb_id])

    print(f"v2016 raw entries: {len(raw_ids_2016)}")
    print(
        f"Total dropped entries: {total_dropped} "
        f"(abandoned by v2020: {len(abandoned_by_2020)}, "
        f"failed v2020 cleaning: {len(failed_2020_cleaning)})"
    )
    print(f"Valid v2016 retained entries: {len(reliable_2016_clean_ids)}")
    print(
        f"CASF-2013 retained after cleaning: "
        f"{baseline_test_count}/{len(casf_2013_ids)}"
    )
    print(
        f"CASF-2016 retained after cleaning: "
        f"{generalization_test_count}/{len(casf_2016_ids)}"
    )
    print(f"Cleaned labels file: {CLEANED_LABELS_FILE}")
    print(
        f"Baseline split: train={baseline_train_count}, "
        f"test={baseline_test_count}"
    )
    print(
        f"Generalization split: train={generalization_train_count}, "
        f"test={generalization_test_count}"
    )


if __name__ == "__main__":
    screen_data()
