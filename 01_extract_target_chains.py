from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
import traceback
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree
from tqdm import tqdm


warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")


PROJECT_ROOT = Path(__file__).resolve().parent

INDEX_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "index"
    / "v2020.R1"
    / "INDEX_general_PL.2020R1.lst"
)

DATA_ROOTS = [
    PROJECT_ROOT / "dataset" / "P-L_v2020.R1",
    PROJECT_ROOT / "dataset" / "coreset_CASF-2013",
    PROJECT_ROOT / "dataset" / "coreset_CASF-2016",
]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
)

CACHE_DIR = OUTPUT_ROOT / "cache" / "target_chain_extraction"

MAIN_OUTPUT = (
    OUTPUT_ROOT
    / "01_filter_status_and_target_chains.csv"
)

FAILED_OUTPUT = (
    OUTPUT_ROOT
    / "01_failed_target_chain_extraction.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_ROOT
    / "01_target_chain_extraction_summary.txt"
)

DEFAULT_CUTOFF = 5.0
DEFAULT_WORKERS = 8

AFFINITY_PATTERN = re.compile(
    r"\b(Kd|Ki|IC50)\s*"
    r"(<=|>=|=|<|>|~)\s*"
    r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*"
    r"(fM|pM|nM|uM|μM|µM|mM|M)\b",
    re.IGNORECASE,
)


def normalize_chain_id(chain_id: str) -> str:
    chain_id = chain_id.strip()
    return chain_id if chain_id else "<blank>"


def atomic_write_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    os.replace(temp_path, path)


def parse_index(index_path: Path) -> List[Dict[str, object]]:
    if not index_path.exists():
        raise FileNotFoundError(
            f"PDBbind index file not found: {index_path}"
        )

    records: List[Dict[str, object]] = []
    seen_ids = set()

    with open(
        index_path,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()

            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                continue

            pdb_id = parts[0].strip().lower()
            if len(pdb_id) != 4:
                continue

            if pdb_id in seen_ids:
                raise RuntimeError(
                    f"Duplicate PDB ID {pdb_id} at line {line_number}."
                )
            seen_ids.add(pdb_id)

            resolution_raw = parts[1].strip()
            is_nmr = resolution_raw.upper() == "NMR"

            try:
                resolution_value = float(resolution_raw)
                resolution_numeric = True
            except ValueError:
                resolution_value = None
                resolution_numeric = False

            resolution_gt_3 = (
                resolution_numeric
                and resolution_value is not None
                and resolution_value > 3.0
            )

            if is_nmr:
                filter_group = "removed_nmr"
            elif resolution_gt_3:
                filter_group = "removed_resolution_gt_3A"
            else:
                filter_group = "retained"

            affinity_match = AFFINITY_PATTERN.search(stripped)

            records.append(
                {
                    "PDB_ID": pdb_id,
                    "Source_Line_Number": line_number,
                    "Resolution_Raw": resolution_raw,
                    "Resolution_Value": resolution_value,
                    "Resolution_Is_Numeric": resolution_numeric,
                    "Is_NMR": is_nmr,
                    "Resolution_GT_3A": resolution_gt_3,
                    "Structure_Filter_Group": filter_group,
                    "Is_Removed_By_Structure_Filter": (
                        filter_group != "retained"
                    ),
                    "Affinity_Type": (
                        affinity_match.group(1)
                        if affinity_match
                        else ""
                    ),
                    "Affinity_Operator": (
                        affinity_match.group(2)
                        if affinity_match
                        else ""
                    ),
                    "Affinity_Raw": (
                        affinity_match.group(0)
                        if affinity_match
                        else ""
                    ),
                }
            )

    if not records:
        raise RuntimeError("No index records were parsed.")

    if len(records) != 19037:
        print(
            "Warning: expected 19,037 v2020.R1 records, "
            f"but parsed {len(records)}."
        )

    return records


def locate_complex_folder(pdb_id: str) -> Optional[Path]:
    for root in DATA_ROOTS:
        candidate = root / pdb_id
        if candidate.is_dir():
            return candidate

    return None


def infer_element(element_field: str, atom_name: str) -> str:
    element = element_field.strip()

    if element:
        return element.capitalize()

    letters = re.sub(r"[^A-Za-z]", "", atom_name)
    return letters[0].upper() if letters else ""


def is_hydrogen_atom(element: str, atom_name: str) -> bool:
    element_upper = element.strip().upper()
    atom_name_letters = re.sub(
        r"[^A-Z]",
        "",
        atom_name.strip().upper(),
    )

    return (
        element_upper in {"H", "D", "T"}
        or atom_name_letters.startswith(("H", "D", "T"))
    )


def read_protein_heavy_atoms(
    pdb_path: Path,
) -> Tuple[
    np.ndarray,
    List[str],
    List[Tuple[str, str, str, str]],
    Dict[str, int],
    Dict[str, int],
]:
    if not pdb_path.exists():
        raise FileNotFoundError(
            f"Protein PDB not found: {pdb_path}"
        )

    selected_atoms: Dict[
        Tuple[str, str, str, str],
        Dict[str, object],
    ] = {}

    saw_model = False

    with open(
        pdb_path,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:
        for line in file:
            record_name = line[0:6].strip()

            if record_name == "MODEL":
                if not saw_model:
                    saw_model = True
                    continue
                break

            if record_name == "ENDMDL" and saw_model:
                break

            if record_name != "ATOM":
                continue

            atom_name = line[12:16].strip()
            altloc = line[16:17].strip()
            resname = line[17:20].strip()
            chain_id = line[21:22]
            resseq = line[22:26].strip()
            icode = line[26:27].strip()

            element = infer_element(
                line[76:78],
                atom_name,
            )
            if is_hydrogen_atom(element, atom_name):
                continue

            try:
                coord = (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
            except ValueError:
                continue

            try:
                occupancy = float(line[54:60].strip())
            except ValueError:
                occupancy = 0.0

            atom_key = (
                chain_id,
                resseq,
                icode,
                atom_name,
            )

            candidate = {
                "coord": coord,
                "chain_id": chain_id,
                "residue_key": (
                    chain_id,
                    resseq,
                    icode,
                    resname,
                ),
                "occupancy": occupancy,
                "altloc": altloc,
            }

            current = selected_atoms.get(atom_key)

            if current is None:
                selected_atoms[atom_key] = candidate
                continue

            candidate_priority = (
                occupancy,
                altloc == "",
                altloc == "A",
            )
            current_priority = (
                float(current["occupancy"]),
                str(current["altloc"]) == "",
                str(current["altloc"]) == "A",
            )

            if candidate_priority > current_priority:
                selected_atoms[atom_key] = candidate

    if not selected_atoms:
        raise RuntimeError(
            f"No protein heavy atoms parsed from {pdb_path}"
        )

    coordinates = []
    chain_ids = []
    residue_keys = []

    chain_atom_counts: Dict[str, int] = Counter()
    chain_residue_sets: Dict[str, set] = defaultdict(set)

    for atom in selected_atoms.values():
        chain_id = str(atom["chain_id"])
        residue_key = tuple(atom["residue_key"])

        coordinates.append(atom["coord"])
        chain_ids.append(chain_id)
        residue_keys.append(residue_key)

        chain_atom_counts[chain_id] += 1
        chain_residue_sets[chain_id].add(residue_key)

    chain_residue_counts = {
        chain_id: len(residues)
        for chain_id, residues in chain_residue_sets.items()
    }

    return (
        np.asarray(coordinates, dtype=np.float64),
        chain_ids,
        residue_keys,
        dict(chain_atom_counts),
        chain_residue_counts,
    )


def read_ligand_heavy_atoms(sdf_path: Path) -> np.ndarray:
    if not sdf_path.exists():
        raise FileNotFoundError(
            f"Ligand SDF not found: {sdf_path}"
        )

    supplier = Chem.SDMolSupplier(
        str(sdf_path),
        sanitize=False,
        removeHs=False,
    )

    molecule = supplier[0] if supplier and len(supplier) > 0 else None

    if molecule is None:
        raise RuntimeError(
            f"RDKit failed to read ligand: {sdf_path}"
        )

    if molecule.GetNumConformers() == 0:
        raise RuntimeError(
            f"Ligand has no conformer: {sdf_path}"
        )

    conformer = molecule.GetConformer()
    coordinates = []

    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue

        position = conformer.GetAtomPosition(atom.GetIdx())
        coordinates.append(
            (
                float(position.x),
                float(position.y),
                float(position.z),
            )
        )

    if not coordinates:
        raise RuntimeError(
            f"Ligand contains no heavy atoms: {sdf_path}"
        )

    return np.asarray(coordinates, dtype=np.float64)


def calculate_chain_contacts(
    ligand_coordinates: np.ndarray,
    protein_coordinates: np.ndarray,
    protein_chain_ids: Sequence[str],
    protein_residue_keys: Sequence[
        Tuple[str, str, str, str]
    ],
    chain_atom_counts: Dict[str, int],
    chain_residue_counts: Dict[str, int],
    cutoff: float,
) -> Dict[str, object]:
    tree = cKDTree(protein_coordinates)

    chain_contact_pairs: Dict[str, int] = Counter()
    chain_contact_atoms: Dict[str, set] = defaultdict(set)
    chain_contact_residues: Dict[str, set] = defaultdict(set)

    minimum_distance = math.inf
    total_contact_pairs = 0

    for ligand_coord in ligand_coordinates:
        candidate_indices = tree.query_ball_point(
            ligand_coord,
            r=cutoff,
        )

        for protein_index in candidate_indices:
            distance = float(
                np.linalg.norm(
                    protein_coordinates[protein_index]
                    - ligand_coord
                )
            )

            if not (
                math.isfinite(distance)
                and 0.0 < distance < cutoff
            ):
                continue

            chain_id = protein_chain_ids[protein_index]
            residue_key = protein_residue_keys[protein_index]

            chain_contact_pairs[chain_id] += 1
            chain_contact_atoms[chain_id].add(protein_index)
            chain_contact_residues[chain_id].add(residue_key)

            total_contact_pairs += 1
            minimum_distance = min(minimum_distance, distance)

    if total_contact_pairs == 0:
        return {
            "Extraction_Status": "NO_CONTACT",
            "Primary_Chain": "",
            "Contact_Chains": "",
            "Number_Contact_Chains": 0,
            "Multiple_Contact_Chains": False,
            "Primary_Contact_Pairs": 0,
            "Primary_Contact_Protein_Atoms": 0,
            "Primary_Contact_Residues": 0,
            "Primary_Chain_Total_Heavy_Atoms": 0,
            "Primary_Chain_Total_Residues": 0,
            "Primary_Contact_Residue_Fraction": None,
            "All_Contact_Pairs": 0,
            "Minimum_Heavy_Atom_Distance": None,
            "Chain_Contact_Summary_JSON": "{}",
        }

    contact_chains = list(chain_contact_pairs)

    def ranking_key(chain_id: str):
        return (
            -len(chain_contact_residues[chain_id]),
            -chain_contact_pairs[chain_id],
            -len(chain_contact_atoms[chain_id]),
            normalize_chain_id(chain_id),
        )

    ranked_chains = sorted(
        contact_chains,
        key=ranking_key,
    )
    primary_chain = ranked_chains[0]

    primary_contact_residues = len(
        chain_contact_residues[primary_chain]
    )
    primary_total_residues = int(
        chain_residue_counts.get(primary_chain, 0)
    )

    primary_fraction = (
        primary_contact_residues / primary_total_residues
        if primary_total_residues > 0
        else None
    )

    chain_summary = {}

    for chain_id in ranked_chains:
        chain_summary[normalize_chain_id(chain_id)] = {
            "contact_pairs": int(chain_contact_pairs[chain_id]),
            "contact_protein_atoms": int(
                len(chain_contact_atoms[chain_id])
            ),
            "contact_residues": int(
                len(chain_contact_residues[chain_id])
            ),
            "total_chain_heavy_atoms": int(
                chain_atom_counts.get(chain_id, 0)
            ),
            "total_chain_residues": int(
                chain_residue_counts.get(chain_id, 0)
            ),
        }

    return {
        "Extraction_Status": "SUCCESS",
        "Primary_Chain": normalize_chain_id(primary_chain),
        "Contact_Chains": ";".join(
            normalize_chain_id(chain_id)
            for chain_id in ranked_chains
        ),
        "Number_Contact_Chains": len(ranked_chains),
        "Multiple_Contact_Chains": len(ranked_chains) > 1,
        "Primary_Contact_Pairs": int(
            chain_contact_pairs[primary_chain]
        ),
        "Primary_Contact_Protein_Atoms": int(
            len(chain_contact_atoms[primary_chain])
        ),
        "Primary_Contact_Residues": int(
            primary_contact_residues
        ),
        "Primary_Chain_Total_Heavy_Atoms": int(
            chain_atom_counts.get(primary_chain, 0)
        ),
        "Primary_Chain_Total_Residues": primary_total_residues,
        "Primary_Contact_Residue_Fraction": primary_fraction,
        "All_Contact_Pairs": int(total_contact_pairs),
        "Minimum_Heavy_Atom_Distance": float(minimum_distance),
        "Chain_Contact_Summary_JSON": json.dumps(
            chain_summary,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
    }


def process_one_record(
    record: Dict[str, object],
    cutoff: float,
    overwrite: bool,
) -> Dict[str, object]:
    pdb_id = str(record["PDB_ID"])
    cache_path = CACHE_DIR / f"{pdb_id}.json"

    if cache_path.exists() and not overwrite:
        try:
            with open(cache_path, "r", encoding="utf-8") as file:
                cached = json.load(file)

            if abs(
                float(cached.get("Contact_Cutoff_Angstrom", -1))
                - cutoff
            ) < 1e-12:
                return cached
        except Exception:
            pass

    result = dict(record)
    result.update(
        {
            "Source_Folder": "",
            "Ligand_SDF": "",
            "Protein_PDB": "",
            "Contact_Cutoff_Angstrom": cutoff,
            "Ligand_Heavy_Atoms": 0,
            "Protein_Heavy_Atoms": 0,
            "Protein_Chains": 0,
            "Protein_Residues": 0,
            "Extraction_Status": "PROCESS_ERROR",
            "Error_Type": "",
            "Error_Message": "",
            "Primary_Chain": "",
            "Contact_Chains": "",
            "Number_Contact_Chains": 0,
            "Multiple_Contact_Chains": False,
            "Primary_Contact_Pairs": 0,
            "Primary_Contact_Protein_Atoms": 0,
            "Primary_Contact_Residues": 0,
            "Primary_Chain_Total_Heavy_Atoms": 0,
            "Primary_Chain_Total_Residues": 0,
            "Primary_Contact_Residue_Fraction": None,
            "All_Contact_Pairs": 0,
            "Minimum_Heavy_Atom_Distance": None,
            "Chain_Contact_Summary_JSON": "{}",
        }
    )

    try:
        folder = locate_complex_folder(pdb_id)

        if folder is None:
            result["Extraction_Status"] = "SOURCE_NOT_FOUND"
            result["Error_Message"] = (
                "No PDBbind complex directory found."
            )
            atomic_write_json(result, cache_path)
            return result

        ligand_path = folder / f"{pdb_id}_ligand.sdf"
        protein_path = folder / f"{pdb_id}_protein.pdb"

        result["Source_Folder"] = str(folder)
        result["Ligand_SDF"] = str(ligand_path)
        result["Protein_PDB"] = str(protein_path)

        try:
            ligand_coordinates = read_ligand_heavy_atoms(
                ligand_path
            )
        except Exception as error:
            result["Extraction_Status"] = "LIGAND_ERROR"
            result["Error_Type"] = type(error).__name__
            result["Error_Message"] = str(error)
            atomic_write_json(result, cache_path)
            return result

        try:
            (
                protein_coordinates,
                protein_chain_ids,
                protein_residue_keys,
                chain_atom_counts,
                chain_residue_counts,
            ) = read_protein_heavy_atoms(protein_path)
        except Exception as error:
            result["Extraction_Status"] = "PROTEIN_ERROR"
            result["Error_Type"] = type(error).__name__
            result["Error_Message"] = str(error)
            atomic_write_json(result, cache_path)
            return result

        result["Ligand_Heavy_Atoms"] = int(
            len(ligand_coordinates)
        )
        result["Protein_Heavy_Atoms"] = int(
            len(protein_coordinates)
        )
        result["Protein_Chains"] = int(
            len(chain_atom_counts)
        )
        result["Protein_Residues"] = int(
            sum(chain_residue_counts.values())
        )

        result.update(
            calculate_chain_contacts(
                ligand_coordinates=ligand_coordinates,
                protein_coordinates=protein_coordinates,
                protein_chain_ids=protein_chain_ids,
                protein_residue_keys=protein_residue_keys,
                chain_atom_counts=chain_atom_counts,
                chain_residue_counts=chain_residue_counts,
                cutoff=cutoff,
            )
        )

    except Exception as error:
        result["Extraction_Status"] = "PROCESS_ERROR"
        result["Error_Type"] = type(error).__name__
        result["Error_Message"] = str(error)
        result["Traceback"] = traceback.format_exc()

    atomic_write_json(result, cache_path)
    return result


def collect_cached_results(
    selected_records: Sequence[Dict[str, object]],
    cutoff: float,
) -> List[Dict[str, object]]:
    results = []

    for record in selected_records:
        pdb_id = str(record["PDB_ID"])
        cache_path = CACHE_DIR / f"{pdb_id}.json"

        if not cache_path.exists():
            continue

        try:
            with open(cache_path, "r", encoding="utf-8") as file:
                result = json.load(file)

            if abs(
                float(result.get("Contact_Cutoff_Angstrom", -1))
                - cutoff
            ) < 1e-12:
                results.append(result)
        except Exception:
            continue

    return results


def write_csv(
    rows: Sequence[Dict[str, object]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    preferred_fields = [
        "PDB_ID",
        "Source_Line_Number",
        "Resolution_Raw",
        "Resolution_Value",
        "Resolution_Is_Numeric",
        "Is_NMR",
        "Resolution_GT_3A",
        "Structure_Filter_Group",
        "Is_Removed_By_Structure_Filter",
        "Affinity_Type",
        "Affinity_Operator",
        "Affinity_Raw",
        "Extraction_Status",
        "Primary_Chain",
        "Contact_Chains",
        "Number_Contact_Chains",
        "Multiple_Contact_Chains",
        "Primary_Contact_Pairs",
        "Primary_Contact_Protein_Atoms",
        "Primary_Contact_Residues",
        "Primary_Chain_Total_Heavy_Atoms",
        "Primary_Chain_Total_Residues",
        "Primary_Contact_Residue_Fraction",
        "All_Contact_Pairs",
        "Minimum_Heavy_Atom_Distance",
        "Ligand_Heavy_Atoms",
        "Protein_Heavy_Atoms",
        "Protein_Chains",
        "Protein_Residues",
        "Contact_Cutoff_Angstrom",
        "Chain_Contact_Summary_JSON",
        "Source_Folder",
        "Ligand_SDF",
        "Protein_PDB",
        "Error_Type",
        "Error_Message",
    ]

    all_fields = set()
    for row in rows:
        all_fields.update(row.keys())

    fieldnames = [
        field
        for field in preferred_fields
        if field in all_fields
    ]
    fieldnames.extend(
        sorted(
            all_fields - set(fieldnames) - {"Traceback"}
        )
    )

    with open(
        output_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def make_summary(
    all_records: Sequence[Dict[str, object]],
    selected_records: Sequence[Dict[str, object]],
    results: Sequence[Dict[str, object]],
    cutoff: float,
    elapsed_seconds: float,
    limit: Optional[int],
) -> str:
    filter_counts = Counter(
        str(record["Structure_Filter_Group"])
        for record in all_records
    )
    status_counts = Counter(
        str(result["Extraction_Status"])
        for result in results
    )

    success_rows = [
        result
        for result in results
        if result.get("Extraction_Status") == "SUCCESS"
    ]
    multiple_chain_count = sum(
        bool(result.get("Multiple_Contact_Chains", False))
        for result in success_rows
    )

    lines = [
        "=" * 78,
        "PDBbind target-chain extraction summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"Index file: {INDEX_PATH}",
        f"Contact rule: heavy-atom distance < {cutoff:.3f} A",
        f"Total index records: {len(all_records)}",
        f"Selected records: {len(selected_records)}",
        (
            "Run limit: "
            f"{limit if limit is not None else 'None (full dataset)'}"
        ),
        "",
        "Complete-index structure-filter groups:",
        f"  retained: {filter_counts.get('retained', 0)}",
        f"  removed_nmr: {filter_counts.get('removed_nmr', 0)}",
        (
            "  removed_resolution_gt_3A: "
            f"{filter_counts.get('removed_resolution_gt_3A', 0)}"
        ),
        "",
        "Extraction status:",
    ]

    for status, count in sorted(status_counts.items()):
        lines.append(f"  {status}: {count}")

    lines.extend(
        [
            "",
            (
                "Successful target-chain assignments: "
                f"{len(success_rows)}"
            ),
            (
                "Successful entries with multiple contact chains: "
                f"{multiple_chain_count}"
            ),
            (
                "Elapsed time: "
                f"{elapsed_seconds / 60.0:.2f} minutes"
            ),
            f"Main output: {MAIN_OUTPUT}",
            f"Failed output: {FAILED_OUTPUT}",
            f"Cache directory: {CACHE_DIR}",
            "=" * 78,
        ]
    )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Identify ligand-contacting protein chains "
            "for PDBbind v2020.R1."
        )
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=DEFAULT_CUTOFF,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N entries for testing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing cached entries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    if not (
        math.isfinite(args.cutoff)
        and args.cutoff > 0
    ):
        raise ValueError("--cutoff must be positive and finite.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_records = parse_index(INDEX_PATH)
    selected_records = (
        all_records[: args.limit]
        if args.limit is not None
        else all_records
    )

    print("=" * 78)
    print("PDBbind target-chain extraction")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Index records: {len(all_records)}")
    print(f"Selected records: {len(selected_records)}")
    print(
        "Contact rule: heavy-atom distance "
        f"< {args.cutoff:.3f} A"
    )
    print(f"Workers: {args.workers}")
    print(f"Cache: {CACHE_DIR}")
    print("=" * 78)

    start_time = time.time()
    tasks = []

    for record in selected_records:
        pdb_id = str(record["PDB_ID"])
        cache_path = CACHE_DIR / f"{pdb_id}.json"

        if cache_path.exists() and not args.overwrite:
            try:
                with open(cache_path, "r", encoding="utf-8") as file:
                    cached = json.load(file)

                if abs(
                    float(
                        cached.get(
                            "Contact_Cutoff_Angstrom",
                            -1,
                        )
                    )
                    - args.cutoff
                ) < 1e-12:
                    continue
            except Exception:
                pass

        tasks.append(record)

    print(f"Records requiring computation: {len(tasks)}")
    print(
        "Records already cached: "
        f"{len(selected_records) - len(tasks)}"
    )

    if tasks:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            future_map = {
                executor.submit(
                    process_one_record,
                    record,
                    args.cutoff,
                    args.overwrite,
                ): str(record["PDB_ID"])
                for record in tasks
            }

            for future in tqdm(
                as_completed(future_map),
                total=len(future_map),
                desc="Extracting target chains",
            ):
                pdb_id = future_map[future]

                try:
                    future.result()
                except Exception as error:
                    emergency_result = {
                        **next(
                            record
                            for record in tasks
                            if record["PDB_ID"] == pdb_id
                        ),
                        "Contact_Cutoff_Angstrom": args.cutoff,
                        "Extraction_Status": "WORKER_CRASH",
                        "Error_Type": type(error).__name__,
                        "Error_Message": str(error),
                    }
                    atomic_write_json(
                        emergency_result,
                        CACHE_DIR / f"{pdb_id}.json",
                    )

    results = collect_cached_results(
        selected_records,
        args.cutoff,
    )
    results = sorted(
        results,
        key=lambda row: int(
            row.get("Source_Line_Number", 10**9)
        ),
    )

    failed_rows = [
        row
        for row in results
        if row.get("Extraction_Status") != "SUCCESS"
    ]

    write_csv(results, MAIN_OUTPUT)
    write_csv(failed_rows, FAILED_OUTPUT)

    elapsed_seconds = time.time() - start_time
    summary_text = make_summary(
        all_records=all_records,
        selected_records=selected_records,
        results=results,
        cutoff=args.cutoff,
        elapsed_seconds=elapsed_seconds,
        limit=args.limit,
    )

    SUMMARY_OUTPUT.write_text(
        summary_text,
        encoding="utf-8",
    )

    print()
    print(summary_text)


if __name__ == "__main__":
    main()
