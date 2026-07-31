import os
import csv
import torch
import numpy as np
from pathlib import Path
from rdkit import Chem
from scipy.spatial import distance_matrix
from torch_geometric.data import Data
from tqdm import tqdm
from rdkit import RDLogger
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent
CUTOFF = 5.0

CLEAN_DATA_DIR = PROJECT_ROOT / "processed_data" / "clean_pipeline"
CLEANED_CSV_FILE = CLEAN_DATA_DIR / "splits" / "cleaned_labels_v2020.csv"
OUT_DIR = CLEAN_DATA_DIR / "graphs"

DATA_ROOT_DIRS = [
    PROJECT_ROOT / "dataset" / "P-L_v2020.R1",
    PROJECT_ROOT / "dataset" / "coreset_CASF-2013",
    PROJECT_ROOT / "dataset" / "coreset_CASF-2016"
]

ATOM_TYPES = [
    "C", "N", "O", "F", "P", "S", "Cl", "Br", "I",
    "B", "Si", "Fe", "Zn", "Mg", "Ca", "Mn"
]
ATOM_MAP = {atom_type: index for index, atom_type in enumerate(ATOM_TYPES)}


def load_clean_labels():
    labels = {}

    if not CLEANED_CSV_FILE.exists():
        print(f"Error: Cleaned label file not found: {CLEANED_CSV_FILE}")
        return labels

    with open(CLEANED_CSV_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            pdb_id = row["PDB_ID"].strip().lower()
            affinity_type = row["Affinity_Type"]
            pk_value = float(row["pK"])

            label_pair = [0.0, 0.0]

            if affinity_type in ["Kd", "Ki"]:
                label_pair[0] = pk_value
            elif affinity_type == "IC50":
                label_pair[1] = pk_value

            labels[pdb_id] = label_pair

    return labels


def build_single_graph(pdb_id, label_pair):
    save_path = OUT_DIR / f"{pdb_id}.pt"

    if save_path.exists():
        return pdb_id, "EXIST"

    folder_path = None

    for root in DATA_ROOT_DIRS:
        candidate = root / pdb_id

        if candidate.exists():
            folder_path = candidate
            break

    if folder_path is None:
        return pdb_id, "NOT_FOUND"

    try:
        sdf_path = folder_path / f"{pdb_id}_ligand.sdf"
        mol = Chem.SDMolSupplier(str(sdf_path), sanitize=False)[0]

        if not mol:
            return pdb_id, "SDF_ERROR"

        lig_coords = np.array(mol.GetConformer().GetPositions())
        lig_elements = [atom.GetSymbol() for atom in mol.GetAtoms()]

        pdb_path = folder_path / f"{pdb_id}_protein.pdb"
        prot_coords = []
        prot_elements = []

        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as file:
            for line in file:
                if line.startswith("ATOM"):
                    element = line[76:78].strip()

                    if not element:
                        element = line[12:14].strip()[0]

                    prot_elements.append(element)
                    prot_coords.append([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54])
                    ])

        prot_coords = np.array(prot_coords)

        dm = distance_matrix(lig_coords, prot_coords)
        ligand_indices, protein_indices = np.where(dm < CUTOFF)

        if len(ligand_indices) == 0:
            return pdb_id, "NO_INTERACTION"

        all_elements = lig_elements + prot_elements
        features = []

        for element in all_elements:
            vector = [0] * (len(ATOM_TYPES) + 1)
            vector[ATOM_MAP.get(element, len(ATOM_TYPES))] = 1
            features.append(vector)

        x = torch.tensor(features, dtype=torch.float)
        pos = torch.tensor(
            np.concatenate([lig_coords, prot_coords]),
            dtype=torch.float
        )

        edge_index = torch.tensor(
            np.array([
                np.concatenate([
                    ligand_indices,
                    protein_indices + len(lig_coords)
                ]),
                np.concatenate([
                    protein_indices + len(lig_coords),
                    ligand_indices
                ])
            ]),
            dtype=torch.long
        )

        distances = dm[ligand_indices, protein_indices]
        edge_attr = torch.tensor(
            np.concatenate([distances, distances]),
            dtype=torch.float
        ).view(-1, 1)

        graph_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            pos=pos,
            y=torch.tensor([label_pair], dtype=torch.float)
        )

        torch.save(graph_data, str(save_path))

        return pdb_id, "SUCCESS"

    except Exception:
        return pdb_id, "PROCESS_ERROR"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    labels_dict = load_clean_labels()

    if not labels_dict:
        return

    tasks = [
        (pdb_id, labels_dict[pdb_id])
        for pdb_id in labels_dict
    ]

    stats = {
        "SUCCESS": 0,
        "EXIST": 0,
        "NOT_FOUND": 0,
        "SDF_ERROR": 0,
        "NO_INTERACTION": 0,
        "PROCESS_ERROR": 0
    }

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(build_single_graph, task[0], task[1]): task[0]
            for task in tasks
        }

        for future in tqdm(
            as_completed(futures),
            total=len(tasks),
            desc="Processing clean graphs"
        ):
            pdb_id, status = future.result()
            stats[status] += 1

    print(f"Total tasks: {len(tasks)}")
    print(f"Successfully generated: {stats['SUCCESS']}")
    print(f"Already existed: {stats['EXIST']}")
    print(f"Physical directory not found: {stats['NOT_FOUND']}")
    print(f"Invalid ligand SDF: {stats['SDF_ERROR']}")
    print(f"No interaction within cutoff: {stats['NO_INTERACTION']}")
    print(f"Processing errors: {stats['PROCESS_ERROR']}")
    print(f"Clean graph directory: {OUT_DIR}")


if __name__ == "__main__":
    main()
