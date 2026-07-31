import os
import csv
import math
import re
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy.spatial import distance_matrix
from torch_geometric.data import Data
from tqdm import tqdm

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent

INDEX_2016_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "index"
    / "v2016"
    / "INDEX_general_PL_data.2016"
)
INDEX_2020_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "index"
    / "v2020.R1"
    / "INDEX_general_PL.2020R1.lst"
)

CASF_2013_DIR = (
    PROJECT_ROOT / "dataset" / "coreset_CASF-2013"
)
CASF_2016_DIR = (
    PROJECT_ROOT / "dataset" / "coreset_CASF-2016"
)

DATA_ROOT_DIRS = [
    PROJECT_ROOT / "dataset" / "P-L_v2020.R1",
    CASF_2013_DIR,
    CASF_2016_DIR,
]

CUTOFF = 5.0
MAX_WORKERS = 8

ATOM_TYPES = [
    "C", "N", "O", "F", "P", "S", "Cl", "Br", "I",
    "B", "Si", "Fe", "Zn", "Mg", "Ca", "Mn",
]
ATOM_MAP = {
    atom_type: index
    for index, atom_type in enumerate(ATOM_TYPES)
}

AFFINITY_PATTERN = re.compile(
    r"(Kd|Ki|IC50)\s*"
    r"(<=|>=|=|<|>|~)\s*"
    r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*"
    r"(fM|pM|nM|uM|μM|µM|mM|M)",
    re.IGNORECASE,
)

UNIT_TO_MOLAR = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "μm": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "fm": 1e-15,
}


def get_raw_ids_only(index_path):
    raw_ids = set()

    if not index_path.exists():
        print(f"Error: Index file not found: {index_path}")
        return raw_ids

    with open(
        index_path,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:
        for line in file:
            if line.startswith("#") or len(line.strip()) < 4:
                continue

            pdb_id = line.split()[0].strip().lower()
            if len(pdb_id) == 4:
                raw_ids.add(pdb_id)

    return raw_ids


def parse_affinity(affinity_string):
    match = AFFINITY_PATTERN.search(affinity_string)

    if not match:
        return None

    affinity_type = match.group(1)
    affinity_type_upper = affinity_type.upper()

    if affinity_type_upper == "KD":
        affinity_type = "Kd"
    elif affinity_type_upper == "KI":
        affinity_type = "Ki"
    else:
        affinity_type = "IC50"

    operator = match.group(2)
    value = float(match.group(3))
    unit_raw = match.group(4)
    unit_key = unit_raw.lower()

    multiplier = UNIT_TO_MOLAR.get(unit_key)
    if multiplier is None:
        return None

    molar_value = value * multiplier
    if not math.isfinite(molar_value) or molar_value <= 0:
        return None

    pk_value = -math.log10(molar_value)

    return {
        "Affinity_Type": affinity_type,
        "pK": pk_value,
        "Operator": operator,
        "Raw_String": match.group(0),
        "Raw_Value": value,
        "Raw_Unit": unit_raw,
    }


def find_affinity_token(parts):
    for part in parts[2:]:
        if part.upper().startswith(("KD", "KI", "IC50")):
            return part
    return ""


def get_ids_from_dir(directory_path):
    ids = set()

    if not directory_path.exists():
        print(f"Error: Dataset directory not found: {directory_path}")
        return ids

    for item_name in os.listdir(directory_path):
        item_path = directory_path / item_name

        if (
            len(item_name) == 4
            and item_path.is_dir()
        ):
            ids.add(item_name.lower())

    return ids


def save_list(id_set, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        for pdb_id in sorted(id_set):
            file.write(f"{pdb_id}\n")

    return len(id_set)


def save_labels_csv(labels_dict, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "PDB_ID",
        "Affinity_Type",
        "pK",
        "Operator",
        "Raw_String",
        "Raw_Value",
        "Raw_Unit",
        "Resolution",
    ]

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for pdb_id in sorted(labels_dict):
            writer.writerow(labels_dict[pdb_id])


def locate_complex_folder(pdb_id):
    for root in DATA_ROOT_DIRS:
        candidate = root / pdb_id
        if candidate.exists():
            return candidate

    return None


def load_labels_for_graphs(labels_csv_file):
    """
    Load labels for graph generation while reproducing the Raw-All
    training-mask behavior.

    Exact labels (operator "=") are written as positive pK targets.
    Non-exact labels are retained as samples and retain their operator
    metadata, but both regression targets are set to -1.0. The existing
    training rule ``target > 0`` therefore excludes them from the loss.
    """
    labels = {}

    if not labels_csv_file.exists():
        print(
            "Error: Label file not found: "
            f"{labels_csv_file}"
        )
        return labels

    exact_count = 0
    non_exact_masked_count = 0

    with open(
        labels_csv_file,
        "r",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            pdb_id = row["PDB_ID"].strip().lower()
            affinity_type = row["Affinity_Type"].strip()
            operator = row["Operator"].strip()
            pk_value = float(row["pK"])

            # Match the Raw-All pipeline:
            # absent or non-exact targets remain negative and are masked
            # by the existing ``target > 0`` loss logic.
            label_pair = [-1.0, -1.0]

            if operator == "=":
                if affinity_type in {"Kd", "Ki"}:
                    label_pair[0] = pk_value
                elif affinity_type == "IC50":
                    label_pair[1] = pk_value
                else:
                    continue

                exact_count += 1
            else:
                non_exact_masked_count += 1

            labels[pdb_id] = {
                "label_pair": label_pair,
                "operator": operator,
                "raw_string": row["Raw_String"],
            }

    print(
        "Labels prepared for graph generation: "
        f"exact={exact_count}, "
        f"non-exact retained but masked={non_exact_masked_count}"
    )

    return labels


def build_single_graph(
    pdb_id,
    label_pair,
    operator,
    raw_string,
    out_dir,
):
    save_path = out_dir / f"{pdb_id}.pt"

    if save_path.exists():
        return pdb_id, "EXIST"

    folder_path = locate_complex_folder(pdb_id)
    if folder_path is None:
        return pdb_id, "NOT_FOUND"

    try:
        sdf_path = folder_path / f"{pdb_id}_ligand.sdf"
        supplier = Chem.SDMolSupplier(
            str(sdf_path),
            sanitize=False,
        )
        mol = supplier[0] if supplier else None

        if mol is None or mol.GetNumConformers() == 0:
            return pdb_id, "SDF_ERROR"

        lig_coords = np.asarray(
            mol.GetConformer().GetPositions(),
            dtype=float,
        )
        lig_elements = [
            atom.GetSymbol()
            for atom in mol.GetAtoms()
        ]

        pdb_path = folder_path / f"{pdb_id}_protein.pdb"
        if not pdb_path.exists():
            return pdb_id, "NOT_FOUND"

        prot_coords = []
        prot_elements = []

        with open(
            pdb_path,
            "r",
            encoding="utf-8",
            errors="ignore",
        ) as file:
            for line in file:
                if not line.startswith("ATOM"):
                    continue

                element = line[76:78].strip()
                if not element:
                    atom_name = line[12:16].strip()
                    element = (
                        atom_name[0]
                        if atom_name
                        else "Other"
                    )

                prot_elements.append(element)
                prot_coords.append(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]
                )

        if len(prot_coords) == 0:
            return pdb_id, "PROCESS_ERROR"

        prot_coords = np.asarray(
            prot_coords,
            dtype=float,
        )

        dm = distance_matrix(
            lig_coords,
            prot_coords,
        )
        ligand_indices, protein_indices = np.where(
            dm < CUTOFF
        )

        if len(ligand_indices) == 0:
            return pdb_id, "NO_INTERACTION"

        all_elements = lig_elements + prot_elements
        features = []

        for element in all_elements:
            vector = [0] * (len(ATOM_TYPES) + 1)
            feature_index = ATOM_MAP.get(
                element,
                len(ATOM_TYPES),
            )
            vector[feature_index] = 1
            features.append(vector)

        x = torch.tensor(
            features,
            dtype=torch.float,
        )
        pos = torch.tensor(
            np.concatenate(
                [lig_coords, prot_coords],
                axis=0,
            ),
            dtype=torch.float,
        )

        protein_offset = len(lig_coords)
        edge_index = torch.tensor(
            np.asarray(
                [
                    np.concatenate(
                        [
                            ligand_indices,
                            protein_indices
                            + protein_offset,
                        ]
                    ),
                    np.concatenate(
                        [
                            protein_indices
                            + protein_offset,
                            ligand_indices,
                        ]
                    ),
                ]
            ),
            dtype=torch.long,
        )

        distances = dm[
            ligand_indices,
            protein_indices,
        ]
        edge_attr = torch.tensor(
            np.concatenate(
                [distances, distances]
            ),
            dtype=torch.float,
        ).view(-1, 1)

        graph_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            pos=pos,
            y=torch.tensor(
                [label_pair],
                dtype=torch.float,
            ),
        )

        graph_data.pdb_id = pdb_id
        graph_data.operator = operator
        graph_data.raw_affinity = raw_string
        graph_data.cutoff_angstrom = CUTOFF

        torch.save(
            graph_data,
            str(save_path),
        )

        return pdb_id, "SUCCESS"

    except Exception as error:
        return pdb_id, f"PROCESS_ERROR::{type(error).__name__}"


def generate_graphs(labels_csv_file, out_dir):
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels_dict = load_labels_for_graphs(
        labels_csv_file
    )
    if not labels_dict:
        return

    tasks = [
        (
            pdb_id,
            record["label_pair"],
            record["operator"],
            record["raw_string"],
        )
        for pdb_id, record in labels_dict.items()
    ]

    stats = {
        "SUCCESS": 0,
        "EXIST": 0,
        "NOT_FOUND": 0,
        "SDF_ERROR": 0,
        "NO_INTERACTION": 0,
        "PROCESS_ERROR": 0,
    }

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:
        futures = {
            executor.submit(
                build_single_graph,
                pdb_id,
                label_pair,
                operator,
                raw_string,
                out_dir,
            ): pdb_id
            for (
                pdb_id,
                label_pair,
                operator,
                raw_string,
            ) in tasks
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"Creating graphs in {out_dir.name}",
        ):
            _, status = future.result()
            status_key = status.split("::", 1)[0]
            stats[status_key] = (
                stats.get(status_key, 0) + 1
            )

    print(f"Total graph tasks: {len(tasks)}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Graph directory: {out_dir}")

PIPELINE_DIR = (
    PROJECT_ROOT
    / "processed_data"
    / "structure_filtering_pipeline"
)
SPLITS_DIR = PIPELINE_DIR / "splits"
GRAPHS_DIR = PIPELINE_DIR / "graphs"

TRAIN_BASELINE_FILE = (
    SPLITS_DIR
    / "train_baseline_2016_structure_filtering.txt"
)
TEST_BASELINE_FILE = (
    SPLITS_DIR
    / "test_baseline_2013_structure_filtering.txt"
)
TRAIN_GENERALIZATION_FILE = (
    SPLITS_DIR
    / "train_generalization_2020_structure_filtering.txt"
)
TEST_GENERALIZATION_FILE = (
    SPLITS_DIR
    / "test_generalization_2016_structure_filtering.txt"
)
LABELS_FILE = (
    SPLITS_DIR
    / "labels_structure_filtering_v2020.csv"
)


def select_structure_filtered_records(index_path):
    """
    Structure filtering only:
    - remove NMR records;
    - remove records with numeric resolution > 3.0 A;
    - retain exact and non-exact affinity operators.

    Exact labels are stored as positive pK regression targets.
    Non-exact records are retained in the split and graph metadata, but
    their graph targets are later set to [-1.0, -1.0]. The existing
    ``target > 0`` training mask therefore excludes them from the loss,
    matching the Raw-All training behavior.
    """
    valid_ids = set()
    raw_ids = set()
    labels = {}

    stats = {
        "total_raw": 0,
        "nmr_removed": 0,
        "resolution_gt_3_removed": 0,
        "records_kept": 0,
        "exact_kept": 0,
        "non_exact_kept": 0,
        "parse_error": 0,
    }

    with open(
        index_path,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:
        for line in file:
            if line.startswith("#") or len(line.strip()) < 10:
                continue

            parts = line.strip().split()
            pdb_id = parts[0].strip().lower()
            resolution_string = parts[1].strip()
            raw_ids.add(pdb_id)
            stats["total_raw"] += 1

            if resolution_string.upper() == "NMR":
                stats["nmr_removed"] += 1
                continue

            try:
                if float(resolution_string) > 3.0:
                    stats[
                        "resolution_gt_3_removed"
                    ] += 1
                    continue
            except ValueError:
                pass

            affinity_token = find_affinity_token(parts)
            parsed = parse_affinity(affinity_token)

            if parsed is None:
                stats["parse_error"] += 1
                continue

            record = {
                "PDB_ID": pdb_id,
                **parsed,
                "Resolution": resolution_string,
            }
            valid_ids.add(pdb_id)
            labels[pdb_id] = record
            stats["records_kept"] += 1

            if parsed["Operator"] == "=":
                stats["exact_kept"] += 1
            else:
                stats["non_exact_kept"] += 1

    print("Structure-filtering-only selection")
    print(f"Raw records: {stats['total_raw']}")
    print(
        "NMR records removed: "
        f"{stats['nmr_removed']}"
    )
    print(
        "Resolution >3.0 A records removed: "
        f"{stats['resolution_gt_3_removed']}"
    )
    print(
        "All retained records: "
        f"{stats['records_kept']}"
    )
    print(
        "Exact labels retained: "
        f"{stats['exact_kept']}"
    )
    print(
        "Non-exact labels retained: "
        f"{stats['non_exact_kept']}"
    )
    print(f"Parse errors: {stats['parse_error']}")

    return valid_ids, labels, raw_ids


def prepare_splits_and_labels():
    SPLITS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_ids_2016 = get_raw_ids_only(
        INDEX_2016_PATH
    )
    valid_ids_2020, labels_2020, _ = (
        select_structure_filtered_records(
            INDEX_2020_PATH
        )
    )

    casf_2013_ids = get_ids_from_dir(
        CASF_2013_DIR
    )
    casf_2016_ids = get_ids_from_dir(
        CASF_2016_DIR
    )

    baseline_pool = (
        raw_ids_2016
        .intersection(valid_ids_2020)
    )
    test_baseline_ids = (
        casf_2013_ids
        .intersection(valid_ids_2020)
    )
    test_generalization_ids = (
        casf_2016_ids
        .intersection(valid_ids_2020)
    )

    train_baseline_ids = (
        baseline_pool - test_baseline_ids
    )
    train_generalization_ids = (
        valid_ids_2020
        - test_generalization_ids
    )

    save_list(
        train_baseline_ids,
        TRAIN_BASELINE_FILE,
    )
    save_list(
        test_baseline_ids,
        TEST_BASELINE_FILE,
    )
    save_list(
        train_generalization_ids,
        TRAIN_GENERALIZATION_FILE,
    )
    save_list(
        test_generalization_ids,
        TEST_GENERALIZATION_FILE,
    )
    save_labels_csv(
        labels_2020,
        LABELS_FILE,
    )

    print(
        "Structure-filtered baseline split: "
        f"train={len(train_baseline_ids)}, "
        f"test={len(test_baseline_ids)}"
    )
    print(
        "Structure-filtered generalization split: "
        f"train={len(train_generalization_ids)}, "
        f"test={len(test_generalization_ids)}"
    )
    print(f"Label file: {LABELS_FILE}")


def main():
    prepare_splits_and_labels()
    generate_graphs(
        LABELS_FILE,
        GRAPHS_DIR,
    )


if __name__ == "__main__":
    main()