import os, re, math, torch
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
RDLogger.DisableLog('rdApp.*')

BASE_DIR = Path(".")
CUTOFF = 5.0

INDEX_FILE = BASE_DIR / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst"

OUT_DIR = BASE_DIR / "processed_data" / "graphs"

DATA_ROOT_DIRS = [
    BASE_DIR / "dataset" / "P-L_v2020.R1",
    BASE_DIR / "dataset" / "coreset_CASF-2013",
    BASE_DIR / "dataset" / "coreset_CASF-2016"
]

ATOM_TYPES = ['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'B', 'Si', 'Fe', 'Zn', 'Mg', 'Ca', 'Mn']
ATOM_MAP = {t: i for i, t in enumerate(ATOM_TYPES)}


def parse_affinity_to_pk(affinity_str):
    try:
        affinity_str = affinity_str.replace('<', '').replace('>', '').replace('~', '')
        if '=' not in affinity_str: return -1.0
        right_side = affinity_str.split('=')[1]
        match = re.match(r"([0-9.]+)([a-zA-Z]+)", right_side)
        if not match: return -1.0
        val, unit = float(match.group(1)), match.group(2).upper()
        if 'MM' in unit: val *= 1e-3
        elif 'UM' in unit: val *= 1e-6
        elif 'NM' in unit: val *= 1e-9
        elif 'PM' in unit: val *= 1e-12
        elif unit == 'M': pass
        else: return -1.0
        return -math.log10(val) if val > 0 else -1.0
    except: return -1.0


def load_labels():
    labels = {}
    if not INDEX_FILE.exists():
        print(f"Error: Index file not found: {INDEX_FILE}")
        return labels
    with open(INDEX_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('#') or len(line.strip()) < 20: continue
            parts = line.split('//')[0].strip().split()
            pdb_id = parts[0].lower()
            kd_val, ic50_val = -1.0, -1.0
            for p in parts:
                if 'Kd=' in p or 'Ki=' in p: kd_val = parse_affinity_to_pk(p)
                if 'IC50=' in p: ic50_val = parse_affinity_to_pk(p)
            labels[pdb_id] = [kd_val, ic50_val]
    return labels


def build_single_graph(pdb_id, label_pair):
    folder_path = None
    for root in DATA_ROOT_DIRS:
        tmp = root / pdb_id
        if tmp.exists():
            folder_path = tmp; break

    if not folder_path: return None

    try:
        sdf_path = folder_path / f"{pdb_id}_ligand.sdf"
        mol = Chem.SDMolSupplier(str(sdf_path), sanitize=False)[0]
        if not mol: return None
        lig_coords = np.array(mol.GetConformer().GetPositions())
        lig_elements = [a.GetSymbol() for a in mol.GetAtoms()]

        pdb_path = folder_path / f"{pdb_id}_protein.pdb"
        prot_coords, prot_elements = [], []
        with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.startswith("ATOM"):
                    elem = line[76:78].strip()
                    if not elem: elem = line[12:14].strip()[0]
                    prot_elements.append(elem)
                    prot_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        prot_coords = np.array(prot_coords)

        dm = distance_matrix(lig_coords, prot_coords)
        l_idx, p_idx = np.where(dm < CUTOFF)
        if len(l_idx) == 0: return None

        all_elements = lig_elements + prot_elements
        feats = []
        for e in all_elements:
            vec = [0] * (len(ATOM_TYPES) + 1)
            vec[ATOM_MAP.get(e, len(ATOM_TYPES))] = 1
            feats.append(vec)

        x = torch.tensor(feats, dtype=torch.float)
        pos = torch.tensor(np.concatenate([lig_coords, prot_coords]), dtype=torch.float)
        edge_index = torch.tensor(np.array([
            np.concatenate([l_idx, p_idx + len(lig_coords)]),
            np.concatenate([p_idx + len(lig_coords), l_idx])
        ]), dtype=torch.long)

        dists = dm[l_idx, p_idx]
        edge_attr = torch.tensor(np.concatenate([dists, dists]), dtype=torch.float).view(-1, 1)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos, y=torch.tensor([label_pair], dtype=torch.float))
    except: return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading the complete label dictionary...")
    labels_dict = load_labels()

    tasks = [(pid, labels_dict[pid]) for pid in labels_dict.keys()]

    print(f"\nStarting parallel processing. Total tasks to scan: {len(tasks)}...")
    print("Samples with missing physical files or damaged structures will be skipped automatically.")

    success_count = 0
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(build_single_graph, t[0], t[1]): t[0] for t in tasks}
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Graph generation progress"):
            res = future.result()
            if res:
                save_path = OUT_DIR / f"{futures[future]}.pt"
                torch.save(res, str(save_path))
                success_count += 1

    print(f"\nGraph generation completed. Successfully generated feature graphs for {success_count}/{len(tasks)} valid samples.")
    print(f"Graph database directory: {OUT_DIR}")


if __name__ == "__main__":
    main()