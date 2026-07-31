import os
from pathlib import Path

BASE_DIR = Path(".")

INDEX_2016_PATH = BASE_DIR / "dataset" / "index" / "v2016" / "INDEX_general_PL_data.2016"
INDEX_2020_PATH = BASE_DIR / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst"

CASF_2013_DIR = BASE_DIR / "dataset" / "coreset_CASF-2013"
CASF_2016_DIR = BASE_DIR / "dataset" / "coreset_CASF-2016"

OUTPUT_DIR = BASE_DIR / "processed_data" / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_ids_from_index(index_path):
    ids = set()
    if not index_path.exists():
        print(f"Error: Index file not found: {index_path}")
        return ids

    with open(index_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or len(line.strip()) < 4:
                continue
            pdb_id = line.split()[0].strip().lower()
            if len(pdb_id) == 4:
                ids.add(pdb_id)
    return ids


def get_ids_from_dir(directory_path):
    ids = set()
    if not directory_path.exists():
        print(f"Critical error: Test set directory not found: {directory_path}")
        return ids

    for item in os.listdir(directory_path):
        if len(item) == 4 and (directory_path / item).is_dir():
            ids.add(item.lower())
    return ids


def save_list(id_set, filename):
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        for pdb_id in sorted(list(id_set)):
            f.write(f"{pdb_id}\n")
    return len(id_set)


def screen_data():
    print("Starting dataset splitting process...")

    test_2013_ids = get_ids_from_dir(CASF_2013_DIR)
    test_2016_ids = get_ids_from_dir(CASF_2016_DIR)

    ids_2016_raw = get_ids_from_index(INDEX_2016_PATH)
    ids_2020_raw = get_ids_from_index(INDEX_2020_PATH)

    if not ids_2016_raw or not ids_2020_raw:
        print("\nError: Failed to read index files. Please check whether the file paths are correct.")
        return

    reliable_2016_ids = ids_2016_raw.intersection(ids_2020_raw)
    deprecated_count = len(ids_2016_raw) - len(reliable_2016_ids)

    train_baseline_ids = reliable_2016_ids - test_2013_ids

    train_generalization_ids = ids_2020_raw - test_2016_ids

    c_train1 = save_list(train_baseline_ids, "train_baseline_2016.txt")
    c_test1 = save_list(test_2013_ids, "test_baseline_2013.txt")

    c_train2 = save_list(train_generalization_ids, "train_generalization_2020.txt")
    c_test2 = save_list(test_2016_ids, "test_generalization_2016.txt")

    print("\nDataset splitting completed. Output directory:", OUTPUT_DIR)
    print("-" * 50)
    print(
        f"Quality check: Found {deprecated_count} obsolete samples that were present "
        f"in the 2016 release but removed from the 2020 release. They have been safely excluded."
    )
    print("-" * 50)
    print("Model 1: Baseline Model")
    print(
        f"Training set (train_baseline_2016.txt): {c_train1} valid samples "
        f"(100% present in v2020.R1)"
    )
    print(f"Test set (test_baseline_2013.txt): {c_test1} samples")
    print("\nModel 2: Temporal Generalization Model")
    print(f"Training set (train_generalization_2020.txt): {c_train2} samples")
    print(f"Test set (test_generalization_2016.txt): {c_test2} samples")
    print("-" * 50)


if __name__ == "__main__":
    screen_data()