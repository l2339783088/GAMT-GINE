#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
02_fetch_rcsb_annotations.py

第二步：根据第一步输出的 PDB_ID + Primary_Chain，联网批量查询
RCSB PDB Data API，并将作者链ID（auth_asym_id）映射到聚合物实体和
UniProt accession。

输入：
processed_data/target_class_analysis/
└── 01_filter_status_and_target_chains.csv

输出：
processed_data/target_class_analysis/
├── 02_rcsb_target_annotations.csv
├── 02_rcsb_polymer_entities.csv
├── 02_rcsb_query_failures.csv
├── 02_rcsb_annotation_summary.txt
└── cache/rcsb_entries/<PDB_ID>.json

先测试20条：
python .\02_fetch_rcsb_annotations.py --limit 20 --batch-size 10

确认无误后运行全部：
python .\02_fetch_rcsb_annotations.py --batch-size 100

脚本可断点续跑。每个PDB条目的RCSB返回结果单独缓存，再次运行时自动跳过。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
)

INPUT_FILE = (
    ANALYSIS_DIR
    / "01_filter_status_and_target_chains.csv"
)

CACHE_DIR = (
    ANALYSIS_DIR
    / "cache"
    / "rcsb_entries"
)

TARGET_OUTPUT = (
    ANALYSIS_DIR
    / "02_rcsb_target_annotations.csv"
)

ENTITY_OUTPUT = (
    ANALYSIS_DIR
    / "02_rcsb_polymer_entities.csv"
)

FAILURE_OUTPUT = (
    ANALYSIS_DIR
    / "02_rcsb_query_failures.csv"
)

SUMMARY_OUTPUT = (
    ANALYSIS_DIR
    / "02_rcsb_annotation_summary.txt"
)

RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"

DEFAULT_BATCH_SIZE = 100
DEFAULT_TIMEOUT = 90
DEFAULT_MAX_RETRIES = 5
DEFAULT_REQUEST_INTERVAL = 0.5

GRAPHQL_QUERY = r"""
query FetchEntries($entry_ids: [String!]!) {
  entries(entry_ids: $entry_ids) {
    entry {
      id
    }
    rcsb_entry_info {
      experimental_method
      resolution_combined
    }
    polymer_entities {
      rcsb_id
      rcsb_polymer_entity_container_identifiers {
        entry_id
        entity_id
        auth_asym_ids
        asym_ids
        uniprot_ids
        reference_sequence_identifiers {
          database_name
          database_accession
          database_isoform
          provenance_source
        }
      }
      entity_poly {
        rcsb_entity_polymer_type
        rcsb_sample_sequence_length
      }
      rcsb_polymer_entity {
        pdbx_description
        pdbx_ec
        formula_weight
      }
      rcsb_entity_source_organism {
        ncbi_scientific_name
        ncbi_taxonomy_id
      }
      uniprots {
        rcsb_uniprot_container_identifiers {
          uniprot_id
        }
        rcsb_uniprot_protein {
          name {
            value
          }
        }
      }
    }
  }
}
"""


def parse_bool(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def normalize_pdb_id(value: object) -> str:
    return str(value).strip().lower()


def csv_chain_to_raw(value: object) -> str:
    chain = str(value).strip()

    if (
        not chain
        or chain.lower() == "nan"
        or chain == "<blank>"
    ):
        return ""

    return chain


def split_contact_chains(value: object) -> List[str]:
    text = str(value).strip()

    if not text or text.lower() == "nan":
        return []

    chains = []

    for item in text.split(";"):
        chain = csv_chain_to_raw(item)

        if chain not in chains:
            chains.append(chain)

    return chains


def display_chain(chain: str) -> str:
    return chain if chain else "<blank>"


def unique_strings(values: Iterable[object]) -> List[str]:
    result = []

    for value in values:
        if value is None:
            continue

        if isinstance(value, (list, tuple)):
            candidates = value
        else:
            candidates = [value]

        for candidate in candidates:
            text = str(candidate).strip()

            if (
                text
                and text.lower() != "none"
                and text not in result
            ):
                result.append(text)

    return result


def join_values(values: Iterable[object]) -> str:
    return "|".join(unique_strings(values))


def safe_json_dump(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def atomic_write_json(payload: object, path: Path) -> None:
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


def read_input_rows(
    input_path: Path,
) -> List[Dict[str, str]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"First-step output not found: {input_path}"
        )

    with open(
        input_path,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError(
            f"No records were read from {input_path}"
        )

    required_columns = {
        "PDB_ID",
        "Extraction_Status",
        "Primary_Chain",
        "Contact_Chains",
        "Structure_Filter_Group",
    }

    missing_columns = (
        required_columns - set(rows[0].keys())
    )

    if missing_columns:
        raise RuntimeError(
            "The input CSV is missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    duplicate_ids = [
        pdb_id
        for pdb_id, count in Counter(
            normalize_pdb_id(row["PDB_ID"])
            for row in rows
        ).items()
        if count > 1
    ]

    if duplicate_ids:
        raise RuntimeError(
            "Duplicate PDB IDs in the input file. Examples: "
            + ", ".join(duplicate_ids[:20])
        )

    return rows


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "GAMT-GINE-target-class-analysis/1.0 "
                "(academic research)"
            ),
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
    )
    return session


def fetch_batch(
    session: requests.Session,
    pdb_ids: Sequence[str],
    timeout: int,
    max_retries: int,
    request_interval: float,
) -> Dict[str, Dict[str, object]]:
    upper_ids = [
        pdb_id.upper()
        for pdb_id in pdb_ids
    ]

    payload = {
        "query": GRAPHQL_QUERY,
        "variables": {
            "entry_ids": upper_ids,
        },
    }

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            response = session.post(
                RCSB_GRAPHQL_URL,
                json=payload,
                timeout=timeout,
            )

            if response.status_code == 429:
                retry_after = response.headers.get(
                    "Retry-After"
                )
                wait_seconds = (
                    float(retry_after)
                    if retry_after
                    else min(60.0, 2.0 ** attempt)
                )
                print(
                    f"RCSB rate limit reached. "
                    f"Waiting {wait_seconds:.1f} s."
                )
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            result = response.json()

            if result.get("errors"):
                raise RuntimeError(
                    "RCSB GraphQL errors: "
                    + safe_json_dump(
                        result["errors"]
                    )
                )

            entries = (
                result.get("data", {})
                .get("entries")
                or []
            )

            entry_map: Dict[str, Dict[str, object]] = {}

            for entry in entries:
                if not entry:
                    continue

                pdb_id = (
                    str(
                        (entry.get("entry") or {})
                        .get("id", "")
                    )
                    .strip()
                    .lower()
                )

                if pdb_id:
                    entry_map[pdb_id] = entry

            time.sleep(request_interval)
            return entry_map

        except Exception as error:
            last_error = error

            if attempt >= max_retries:
                break

            wait_seconds = min(
                60.0,
                (2.0 ** (attempt - 1))
                + random.uniform(0.0, 1.0),
            )

            print(
                f"RCSB request failed "
                f"(attempt {attempt}/{max_retries}): "
                f"{type(error).__name__}: {error}"
            )
            print(
                f"Retrying after {wait_seconds:.1f} s."
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"RCSB batch request failed after "
        f"{max_retries} attempts: {last_error}"
    )


def cache_entry(
    pdb_id: str,
    entry: Dict[str, object],
) -> None:
    atomic_write_json(
        {
            "PDB_ID": pdb_id,
            "Query_Status": "SUCCESS",
            "RCSB_Entry": entry,
        },
        CACHE_DIR / f"{pdb_id}.json",
    )


def cache_failure(
    pdb_id: str,
    status: str,
    message: str,
) -> None:
    atomic_write_json(
        {
            "PDB_ID": pdb_id,
            "Query_Status": status,
            "Error_Message": message,
        },
        CACHE_DIR / f"{pdb_id}.json",
    )


def load_cache(
    pdb_id: str,
) -> Optional[Dict[str, object]]:
    path = CACHE_DIR / f"{pdb_id}.json"

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def chunks(
    values: Sequence[str],
    size: int,
) -> Iterable[List[str]]:
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


def get_entity_identifiers(
    entity: Dict[str, object],
) -> Dict[str, object]:
    return (
        entity.get(
            "rcsb_polymer_entity_container_identifiers"
        )
        or {}
    )


def get_entity_auth_chains(
    entity: Dict[str, object],
) -> List[str]:
    identifiers = get_entity_identifiers(entity)

    chains = identifiers.get("auth_asym_ids") or []

    return [
        str(chain).strip()
        for chain in chains
    ]


def get_entity_label_chains(
    entity: Dict[str, object],
) -> List[str]:
    identifiers = get_entity_identifiers(entity)

    chains = identifiers.get("asym_ids") or []

    return [
        str(chain).strip()
        for chain in chains
    ]


def get_entity_id(
    entity: Dict[str, object],
) -> str:
    identifiers = get_entity_identifiers(entity)

    entity_id = identifiers.get("entity_id")

    if entity_id is not None:
        return str(entity_id).strip()

    rcsb_id = str(entity.get("rcsb_id", "")).strip()

    if "_" in rcsb_id:
        return rcsb_id.rsplit("_", 1)[-1]

    return ""


def get_polymer_type(
    entity: Dict[str, object],
) -> str:
    return str(
        (
            entity.get("entity_poly")
            or {}
        ).get("rcsb_entity_polymer_type", "")
    ).strip()


def is_protein_entity(
    entity: Dict[str, object],
) -> bool:
    polymer_type = get_polymer_type(entity).lower()

    return (
        "protein" in polymer_type
        or "polypeptide" in polymer_type
    )


def get_uniprot_ids(
    entity: Dict[str, object],
) -> List[str]:
    identifiers = get_entity_identifiers(entity)
    values: List[object] = []

    values.extend(
        identifiers.get("uniprot_ids") or []
    )

    for reference in (
        identifiers.get(
            "reference_sequence_identifiers"
        )
        or []
    ):
        database_name = str(
            reference.get("database_name", "")
        ).strip().lower()

        if "uniprot" in database_name:
            values.append(
                reference.get(
                    "database_accession"
                )
            )

    for uniprot in entity.get("uniprots") or []:
        container = (
            uniprot.get(
                "rcsb_uniprot_container_identifiers"
            )
            or {}
        )
        values.append(
            container.get("uniprot_id")
        )

    return unique_strings(values)


def get_uniprot_names(
    entity: Dict[str, object],
) -> List[str]:
    names = []

    for uniprot in entity.get("uniprots") or []:
        protein = (
            uniprot.get(
                "rcsb_uniprot_protein"
            )
            or {}
        )
        name_records = protein.get("name") or []

        if isinstance(name_records, dict):
            name_records = [name_records]

        for name_record in name_records:
            if isinstance(name_record, dict):
                names.append(
                    name_record.get("value")
                )

    return unique_strings(names)


def get_entity_descriptions(
    entity: Dict[str, object],
) -> List[str]:
    polymer = (
        entity.get("rcsb_polymer_entity")
        or {}
    )

    return unique_strings(
        [
            polymer.get("pdbx_description"),
            *get_uniprot_names(entity),
        ]
    )


def get_entity_ec_numbers(
    entity: Dict[str, object],
) -> List[str]:
    polymer = (
        entity.get("rcsb_polymer_entity")
        or {}
    )

    ec_values = polymer.get("pdbx_ec")

    if isinstance(ec_values, str):
        return unique_strings(
            re.split(r"[,; ]+", ec_values)
        )

    return unique_strings(ec_values or [])


def get_entity_organisms(
    entity: Dict[str, object],
) -> Tuple[List[str], List[str]]:
    names = []
    taxonomy_ids = []

    for organism in (
        entity.get(
            "rcsb_entity_source_organism"
        )
        or []
    ):
        names.append(
            organism.get(
                "ncbi_scientific_name"
            )
        )
        taxonomy_ids.append(
            organism.get(
                "ncbi_taxonomy_id"
            )
        )

    return (
        unique_strings(names),
        unique_strings(taxonomy_ids),
    )


def entity_to_row(
    pdb_id: str,
    entity: Dict[str, object],
) -> Dict[str, object]:
    identifiers = get_entity_identifiers(entity)
    entity_poly = entity.get("entity_poly") or {}
    polymer = (
        entity.get("rcsb_polymer_entity")
        or {}
    )
    organism_names, taxonomy_ids = (
        get_entity_organisms(entity)
    )

    references = (
        identifiers.get(
            "reference_sequence_identifiers"
        )
        or []
    )

    return {
        "PDB_ID": pdb_id,
        "Entity_ID": get_entity_id(entity),
        "RCSB_Entity_ID": str(
            entity.get("rcsb_id", "")
        ),
        "Auth_Asym_IDs": join_values(
            display_chain(chain)
            for chain in get_entity_auth_chains(
                entity
            )
        ),
        "Label_Asym_IDs": join_values(
            get_entity_label_chains(entity)
        ),
        "Polymer_Type": get_polymer_type(
            entity
        ),
        "Is_Protein_Entity": is_protein_entity(
            entity
        ),
        "PDB_Description": join_values(
            get_entity_descriptions(entity)
        ),
        "UniProt_IDs": join_values(
            get_uniprot_ids(entity)
        ),
        "UniProt_Protein_Names": join_values(
            get_uniprot_names(entity)
        ),
        "Sequence_Length": (
            entity_poly.get(
                "rcsb_sample_sequence_length"
            )
        ),
        "Formula_Weight": polymer.get(
            "formula_weight"
        ),
        "EC_Numbers": join_values(
            get_entity_ec_numbers(entity)
        ),
        "Organism_Names": join_values(
            organism_names
        ),
        "NCBI_Taxonomy_IDs": join_values(
            taxonomy_ids
        ),
        "Reference_Sequence_IDs_JSON": (
            safe_json_dump(references)
        ),
    }


def select_target_entities(
    input_row: Dict[str, str],
    entities: Sequence[Dict[str, object]],
) -> Tuple[
    str,
    List[Dict[str, object]],
    str,
]:
    primary_chain = csv_chain_to_raw(
        input_row.get("Primary_Chain", "")
    )
    contact_chains = split_contact_chains(
        input_row.get("Contact_Chains", "")
    )

    protein_entities = [
        entity
        for entity in entities
        if is_protein_entity(entity)
    ]

    direct_matches = [
        entity
        for entity in protein_entities
        if primary_chain
        in get_entity_auth_chains(entity)
    ]

    if len(direct_matches) == 1:
        return (
            "PRIMARY_CHAIN_MATCH",
            direct_matches,
            "",
        )

    if len(direct_matches) > 1:
        return (
            "PRIMARY_CHAIN_MULTIPLE_ENTITY_MATCH",
            direct_matches,
            (
                "Primary author chain matched more "
                "than one protein entity."
            ),
        )

    # 空作者链或直接映射失败时，按第一步中接触链排序依次尝试。
    for contact_chain in contact_chains:
        contact_matches = [
            entity
            for entity in protein_entities
            if contact_chain
            in get_entity_auth_chains(entity)
        ]

        if len(contact_matches) == 1:
            return (
                "CONTACT_CHAIN_FALLBACK_MATCH",
                contact_matches,
                (
                    "Primary chain did not map directly; "
                    "a ranked contact chain was used."
                ),
            )

        if len(contact_matches) > 1:
            return (
                "CONTACT_CHAIN_MULTIPLE_ENTITY_MATCH",
                contact_matches,
                (
                    "A ranked contact chain matched "
                    "multiple protein entities."
                ),
            )

    if len(protein_entities) == 1:
        return (
            "SINGLE_PROTEIN_ENTITY_FALLBACK",
            protein_entities,
            (
                "No author-chain mapping was found; "
                "the entry contains one protein entity."
            ),
        )

    if not protein_entities:
        return (
            "NO_PROTEIN_ENTITY",
            [],
            "RCSB returned no protein polymer entity.",
        )

    return (
        "UNMAPPED_AMBIGUOUS",
        [],
        (
            "Primary/contact chains could not be mapped "
            "and the entry contains multiple protein entities."
        ),
    )


def target_annotation_row(
    input_row: Dict[str, str],
    cache_record: Optional[Dict[str, object]],
) -> Dict[str, object]:
    base = {
        "PDB_ID": normalize_pdb_id(
            input_row.get("PDB_ID", "")
        ),
        "Structure_Filter_Group": input_row.get(
            "Structure_Filter_Group",
            "",
        ),
        "Is_Removed_By_Structure_Filter": (
            input_row.get(
                "Is_Removed_By_Structure_Filter",
                "",
            )
        ),
        "Resolution_Raw": input_row.get(
            "Resolution_Raw",
            "",
        ),
        "Primary_Chain": input_row.get(
            "Primary_Chain",
            "",
        ),
        "Contact_Chains": input_row.get(
            "Contact_Chains",
            "",
        ),
        "Multiple_Contact_Chains": input_row.get(
            "Multiple_Contact_Chains",
            "",
        ),
        "Primary_Chain_Total_Residues": input_row.get(
            "Primary_Chain_Total_Residues",
            "",
        ),
        "RCSB_Query_Status": "",
        "Target_Mapping_Status": "",
        "Mapping_Note": "",
        "Matched_Entity_IDs": "",
        "Matched_RCSB_Entity_IDs": "",
        "Matched_Auth_Asym_IDs": "",
        "Matched_Label_Asym_IDs": "",
        "Polymer_Types": "",
        "PDB_Descriptions": "",
        "UniProt_IDs": "",
        "UniProt_Protein_Names": "",
        "RCSB_Sequence_Lengths": "",
        "RCSB_Formula_Weights": "",
        "EC_Numbers": "",
        "Organism_Names": "",
        "NCBI_Taxonomy_IDs": "",
        "RCSB_Experimental_Method": "",
        "RCSB_Resolution_Combined": "",
        "Number_Protein_Entities": "",
        "Number_All_Polymer_Entities": "",
        "Needs_Manual_Review": True,
        "Error_Message": "",
    }

    if cache_record is None:
        base["RCSB_Query_Status"] = "CACHE_MISSING"
        base["Target_Mapping_Status"] = "NOT_EVALUATED"
        base["Error_Message"] = (
            "No RCSB cache record is available."
        )
        return base

    query_status = str(
        cache_record.get(
            "Query_Status",
            "",
        )
    )
    base["RCSB_Query_Status"] = query_status

    if query_status != "SUCCESS":
        base["Target_Mapping_Status"] = "NOT_EVALUATED"
        base["Error_Message"] = str(
            cache_record.get(
                "Error_Message",
                "",
            )
        )
        return base

    entry = (
        cache_record.get("RCSB_Entry")
        or {}
    )
    entry_info = (
        entry.get("rcsb_entry_info")
        or {}
    )
    entities = entry.get("polymer_entities") or []

    protein_entities = [
        entity
        for entity in entities
        if is_protein_entity(entity)
    ]

    (
        mapping_status,
        matched_entities,
        mapping_note,
    ) = select_target_entities(
        input_row,
        entities,
    )

    base["Target_Mapping_Status"] = mapping_status
    base["Mapping_Note"] = mapping_note
    base["Number_Protein_Entities"] = len(
        protein_entities
    )
    base["Number_All_Polymer_Entities"] = len(
        entities
    )
    base["RCSB_Experimental_Method"] = join_values(
        entry_info.get(
            "experimental_method"
        )
        or []
    )
    base["RCSB_Resolution_Combined"] = join_values(
        entry_info.get(
            "resolution_combined"
        )
        or []
    )

    if not matched_entities:
        base["Needs_Manual_Review"] = True
        return base

    entity_rows = [
        entity_to_row(
            base["PDB_ID"],
            entity,
        )
        for entity in matched_entities
    ]

    base["Matched_Entity_IDs"] = join_values(
        row["Entity_ID"]
        for row in entity_rows
    )
    base["Matched_RCSB_Entity_IDs"] = join_values(
        row["RCSB_Entity_ID"]
        for row in entity_rows
    )
    base["Matched_Auth_Asym_IDs"] = join_values(
        row["Auth_Asym_IDs"]
        for row in entity_rows
    )
    base["Matched_Label_Asym_IDs"] = join_values(
        row["Label_Asym_IDs"]
        for row in entity_rows
    )
    base["Polymer_Types"] = join_values(
        row["Polymer_Type"]
        for row in entity_rows
    )
    base["PDB_Descriptions"] = join_values(
        row["PDB_Description"]
        for row in entity_rows
    )
    base["UniProt_IDs"] = join_values(
        row["UniProt_IDs"]
        for row in entity_rows
    )
    base["UniProt_Protein_Names"] = join_values(
        row["UniProt_Protein_Names"]
        for row in entity_rows
    )
    base["RCSB_Sequence_Lengths"] = join_values(
        row["Sequence_Length"]
        for row in entity_rows
    )
    base["RCSB_Formula_Weights"] = join_values(
        row["Formula_Weight"]
        for row in entity_rows
    )
    base["EC_Numbers"] = join_values(
        row["EC_Numbers"]
        for row in entity_rows
    )
    base["Organism_Names"] = join_values(
        row["Organism_Names"]
        for row in entity_rows
    )
    base["NCBI_Taxonomy_IDs"] = join_values(
        row["NCBI_Taxonomy_IDs"]
        for row in entity_rows
    )

    confident_statuses = {
        "PRIMARY_CHAIN_MATCH",
        "CONTACT_CHAIN_FALLBACK_MATCH",
    }

    base["Needs_Manual_Review"] = (
        mapping_status not in confident_statuses
        or len(matched_entities) != 1
        or not bool(base["UniProt_IDs"])
    )

    return base


def write_csv(
    rows: Sequence[Dict[str, object]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())

    with open(
        path,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch RCSB annotations and map PDBbind "
            "contact chains to polymer entities."
        )
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N rows for testing.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
    )
    parser.add_argument(
        "--request-interval",
        type=float,
        default=DEFAULT_REQUEST_INTERVAL,
    )
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help=(
            "Retry entries whose existing cache records "
            "have a non-SUCCESS status."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore all existing RCSB cache records.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.timeout < 1:
        raise ValueError("--timeout must be at least 1.")
    if args.max_retries < 1:
        raise ValueError("--max-retries must be at least 1.")
    if args.request_interval < 0:
        raise ValueError(
            "--request-interval cannot be negative."
        )
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = read_input_rows(INPUT_FILE)

    non_success_rows = [
        row
        for row in all_rows
        if row.get("Extraction_Status") != "SUCCESS"
    ]

    if non_success_rows:
        raise RuntimeError(
            "The first-step CSV contains non-SUCCESS rows. "
            f"Count: {len(non_success_rows)}"
        )

    selected_rows = (
        all_rows[: args.limit]
        if args.limit is not None
        else all_rows
    )

    selected_ids = [
        normalize_pdb_id(row["PDB_ID"])
        for row in selected_rows
    ]

    ids_to_query = []

    for pdb_id in selected_ids:
        cache = load_cache(pdb_id)

        if args.overwrite or cache is None:
            ids_to_query.append(pdb_id)
            continue

        if (
            args.retry_failures
            and cache.get("Query_Status") != "SUCCESS"
        ):
            ids_to_query.append(pdb_id)

    print("=" * 78)
    print("RCSB PDB annotation retrieval")
    print(f"Input rows: {len(all_rows)}")
    print(f"Selected rows: {len(selected_rows)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Entries requiring queries: {len(ids_to_query)}")
    print(
        "Entries already cached: "
        f"{len(selected_ids) - len(ids_to_query)}"
    )
    print(f"RCSB endpoint: {RCSB_GRAPHQL_URL}")
    print("=" * 78)

    session = make_session()
    start_time = time.time()

    batch_list = list(
        chunks(ids_to_query, args.batch_size)
    )

    for batch_index, batch_ids in enumerate(
        tqdm(
            batch_list,
            desc="Querying RCSB batches",
        ),
        start=1,
    ):
        try:
            entry_map = fetch_batch(
                session=session,
                pdb_ids=batch_ids,
                timeout=args.timeout,
                max_retries=args.max_retries,
                request_interval=args.request_interval,
            )

            for pdb_id in batch_ids:
                entry = entry_map.get(pdb_id)

                if entry is None:
                    cache_failure(
                        pdb_id,
                        "NOT_RETURNED",
                        (
                            "The PDB ID was not returned by "
                            "the RCSB GraphQL response."
                        ),
                    )
                else:
                    cache_entry(pdb_id, entry)

        except Exception as error:
            message = (
                f"Batch {batch_index} failed: "
                f"{type(error).__name__}: {error}"
            )
            print(message)

            for pdb_id in batch_ids:
                cache_failure(
                    pdb_id,
                    "BATCH_REQUEST_FAILED",
                    message,
                )

    target_rows = []
    entity_rows = []
    failure_rows = []

    for input_row in selected_rows:
        pdb_id = normalize_pdb_id(
            input_row["PDB_ID"]
        )
        cache_record = load_cache(pdb_id)

        target_row = target_annotation_row(
            input_row,
            cache_record,
        )
        target_rows.append(target_row)

        if (
            cache_record is None
            or cache_record.get(
                "Query_Status"
            ) != "SUCCESS"
        ):
            failure_rows.append(
                {
                    "PDB_ID": pdb_id,
                    "RCSB_Query_Status": (
                        target_row[
                            "RCSB_Query_Status"
                        ]
                    ),
                    "Target_Mapping_Status": (
                        target_row[
                            "Target_Mapping_Status"
                        ]
                    ),
                    "Error_Message": (
                        target_row[
                            "Error_Message"
                        ]
                    ),
                }
            )
            continue

        entry = (
            cache_record.get("RCSB_Entry")
            or {}
        )

        for entity in (
            entry.get("polymer_entities")
            or []
        ):
            entity_rows.append(
                entity_to_row(pdb_id, entity)
            )

    write_csv(target_rows, TARGET_OUTPUT)
    write_csv(entity_rows, ENTITY_OUTPUT)
    write_csv(failure_rows, FAILURE_OUTPUT)

    query_status_counts = Counter(
        str(row["RCSB_Query_Status"])
        for row in target_rows
    )
    mapping_status_counts = Counter(
        str(row["Target_Mapping_Status"])
        for row in target_rows
    )
    manual_review_count = sum(
        parse_bool(row["Needs_Manual_Review"])
        for row in target_rows
    )
    uniprot_mapped_count = sum(
        bool(str(row["UniProt_IDs"]).strip())
        for row in target_rows
    )

    elapsed_seconds = time.time() - start_time

    summary_lines = [
        "=" * 78,
        "RCSB target annotation summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"Input file: {INPUT_FILE}",
        f"Selected rows: {len(selected_rows)}",
        f"Run limit: {args.limit if args.limit is not None else 'None (full dataset)'}",
        f"RCSB endpoint: {RCSB_GRAPHQL_URL}",
        f"Batch size: {args.batch_size}",
        "",
        "RCSB query status:",
    ]

    for status, count in sorted(
        query_status_counts.items()
    ):
        summary_lines.append(
            f"  {status}: {count}"
        )

    summary_lines.append("")
    summary_lines.append(
        "Target chain-to-entity mapping status:"
    )

    for status, count in sorted(
        mapping_status_counts.items()
    ):
        summary_lines.append(
            f"  {status}: {count}"
        )

    summary_lines.extend(
        [
            "",
            (
                "Entries with at least one mapped UniProt ID: "
                f"{uniprot_mapped_count}"
            ),
            (
                "Entries flagged for later review: "
                f"{manual_review_count}"
            ),
            (
                "Total polymer-entity rows: "
                f"{len(entity_rows)}"
            ),
            (
                "Elapsed time: "
                f"{elapsed_seconds / 60.0:.2f} minutes"
            ),
            f"Target output: {TARGET_OUTPUT}",
            f"Entity output: {ENTITY_OUTPUT}",
            f"Failure output: {FAILURE_OUTPUT}",
            f"Cache directory: {CACHE_DIR}",
            "=" * 78,
        ]
    )

    summary_text = "\n".join(
        summary_lines
    ) + "\n"

    SUMMARY_OUTPUT.write_text(
        summary_text,
        encoding="utf-8",
    )

    print()
    print(summary_text)


if __name__ == "__main__":
    main()
