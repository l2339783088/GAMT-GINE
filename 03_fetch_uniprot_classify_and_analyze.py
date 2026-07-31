#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
03_fetch_uniprot_classify_and_analyze.py

目标类别分析的最后一步。

本脚本会完成以下工作：
1. 读取第二步生成的 RCSB 靶链注释；
2. 提取并去重 UniProt accession；
3. 通过 UniProt REST API 分批查询蛋白名称、长度、分子量、EC号、
   功能、催化活性、亚细胞定位、跨膜区、关键词、蛋白家族和GO注释；
4. 对疑似GPCR条目使用GPCRdb官方REST接口进行二次确认；
5. 将每个PDBbind复合物分类为：
   GPCR、Ion channel、Nuclear receptor、Kinase、Protease、
   Other enzyme、Other membrane protein、Other soluble protein、
   Unclassified；
6. 额外生成膜蛋白和小型可溶性蛋白标志；
7. 比较Raw-All与Structure-Filtered数据集的靶点类别组成；
8. 分别分析NMR过滤和分辨率>3.0 A过滤造成的类别偏移；
9. 在复合物层面和唯一UniProt靶点层面生成统计表；
10. 进行Fisher精确检验、BH校正、Mann-Whitney U检验和Cliff's delta。

默认输入：
processed_data/target_class_analysis/
└── 02_rcsb_target_annotations.csv

默认输出：
processed_data/target_class_analysis/
├── 03_uniprot_annotations.csv
├── 03_gpcrdb_checks.csv
├── 03_combined_target_annotations.csv
├── 03_target_class_counts_complex.csv
├── 03_target_class_counts_unique_uniprot.csv
├── 03_class_enrichment_tests.csv
├── 03_small_soluble_analysis.csv
├── 03_manual_review.csv
└── 03_target_class_analysis_summary.txt

运行：
python .\03_fetch_uniprot_classify_and_analyze.py

测试前50个UniProt：
python .\03_fetch_uniprot_classify_and_analyze.py --limit-uniprot 50

断点续跑：
再次执行同一命令即可。成功注释的UniProt和GPCRdb结果会自动跳过。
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact, mannwhitneyu
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
)

INPUT_FILE = (
    ANALYSIS_DIR
    / "02_rcsb_target_annotations.csv"
)

UNIPROT_CACHE_DIR = (
    ANALYSIS_DIR
    / "cache"
    / "uniprot_entries"
)

GPCRDB_CACHE_DIR = (
    ANALYSIS_DIR
    / "cache"
    / "gpcrdb_checks"
)

UNIPROT_OUTPUT = (
    ANALYSIS_DIR
    / "03_uniprot_annotations.csv"
)

GPCRDB_OUTPUT = (
    ANALYSIS_DIR
    / "03_gpcrdb_checks.csv"
)

COMBINED_OUTPUT = (
    ANALYSIS_DIR
    / "03_combined_target_annotations.csv"
)

COMPLEX_COUNTS_OUTPUT = (
    ANALYSIS_DIR
    / "03_target_class_counts_complex.csv"
)

UNIQUE_TARGET_COUNTS_OUTPUT = (
    ANALYSIS_DIR
    / "03_target_class_counts_unique_uniprot.csv"
)

ENRICHMENT_OUTPUT = (
    ANALYSIS_DIR
    / "03_class_enrichment_tests.csv"
)

SMALL_SOLUBLE_OUTPUT = (
    ANALYSIS_DIR
    / "03_small_soluble_analysis.csv"
)

MANUAL_REVIEW_OUTPUT = (
    ANALYSIS_DIR
    / "03_manual_review.csv"
)

SUMMARY_OUTPUT = (
    ANALYSIS_DIR
    / "03_target_class_analysis_summary.txt"
)

UNIPROT_SEARCH_URL = (
    "https://rest.uniprot.org/uniprotkb/search"
)

UNIPROT_ENTRY_URL = (
    "https://rest.uniprot.org/uniprotkb/{accession}.json"
)

GPCRDB_PROTEIN_URL = (
    "https://gpcrdb.org/services/protein/{entry_name}/"
)

DEFAULT_BATCH_SIZE = 50
DEFAULT_TIMEOUT = 90
DEFAULT_MAX_RETRIES = 5
DEFAULT_REQUEST_INTERVAL = 0.5

UNIPROT_FIELDS = [
    "accession",
    "id",
    "protein_name",
    "gene_names",
    "organism_name",
    "length",
    "mass",
    "ec",
    "cc_function",
    "cc_catalytic_activity",
    "cc_subcellular_location",
    "ft_transmem",
    "ft_intramem",
    "keyword",
    "protein_families",
    "go_f",
    "go_c",
]

CLASS_ORDER = [
    "GPCR",
    "Ion channel",
    "Other membrane protein",
    "Nuclear receptor",
    "Kinase",
    "Protease",
    "Other enzyme",
    "Other soluble protein",
    "Unclassified",
]

# 判定时采用“特异类别优先”，避免把受体激酶归入泛膜蛋白。
CLASSIFICATION_PRIORITY = [
    "GPCR",
    "Ion channel",
    "Nuclear receptor",
    "Kinase",
    "Protease",
    "Other enzyme",
    "Other membrane protein",
    "Other soluble protein",
    "Unclassified",
]

STRONG_GPCR_PATTERNS = [
    r"\bg[\s-]*protein[\s-]*coupled receptor\b",
    r"\bgpcr\b",
    r"\brhodopsin[- ]like receptor\b",
    r"\b7[- ]transmembrane receptor\b",
    r"\bseven[- ]transmembrane receptor\b",
    r"\badhesion g protein[- ]coupled receptor\b",
    r"\bolfactory receptor\b",
    r"\btaste receptor type [12]\b",
    r"\bfrizzled(?: family)? receptor\b",
    r"\bsmoothened homolog\b",
]

ION_CHANNEL_PATTERNS = [
    r"\bion channel\b",
    r"\bligand[- ]gated .*channel\b",
    r"\bvoltage[- ]gated .*channel\b",
    r"\bpotassium channel\b",
    r"\bsodium channel\b",
    r"\bcalcium channel\b",
    r"\bchloride channel\b",
    r"\bproton channel\b",
    r"\btransient receptor potential channel\b",
    r"\bcyclic nucleotide[- ]gated channel\b",
    r"\bmechanosensitive channel\b",
]

NUCLEAR_RECEPTOR_PATTERNS = [
    r"\bnuclear receptor\b",
    r"\bsteroid hormone receptor\b",
    r"\bestrogen receptor\b",
    r"\bandrogen receptor\b",
    r"\bglucocorticoid receptor\b",
    r"\bmineralocorticoid receptor\b",
    r"\bprogesterone receptor\b",
    r"\bthyroid hormone receptor\b",
    r"\bretinoic acid receptor\b",
    r"\bretinoid x receptor\b",
    r"\bvitamin d receptor\b",
    r"\bperoxisome proliferator[- ]activated receptor\b",
    r"\bfarnesoid x receptor\b",
    r"\bliver x receptor\b",
]

KINASE_PATTERNS = [
    r"\bprotein kinase\b",
    r"\btyrosine kinase\b",
    r"\bserine/threonine[- ]protein kinase\b",
    r"\bkinase family\b",
    r"\bphosphotransferase\b",
]

PROTEASE_PATTERNS = [
    r"\bprotease\b",
    r"\bproteinase\b",
    r"\bpeptidase\b",
    r"\bendopeptidase\b",
    r"\bexopeptidase\b",
    r"\bmetalloprotease\b",
    r"\bmetallopeptidase\b",
]

MEMBRANE_PATTERNS = [
    r"\bintegral component of membrane\b",
    r"\bintegral membrane protein\b",
    r"\bcell membrane\b",
    r"\bplasma membrane\b",
    r"\bmembrane-bound\b",
    r"\btransmembrane\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch UniProt/GPCRdb annotations, classify "
            "PDBbind targets and analyze filtering bias."
        )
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
        "--limit-uniprot",
        type=int,
        default=None,
        help=(
            "Only annotate the first N unique UniProt IDs. "
            "Use only for testing."
        ),
    )
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help="Retry cached non-SUCCESS UniProt/GPCRdb records.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore all existing UniProt and GPCRdb caches.",
    )
    parser.add_argument(
        "--skip-gpcrdb",
        action="store_true",
        help=(
            "Skip GPCRdb confirmation. UniProt evidence "
            "will still be used for GPCR classification."
        ),
    )
    return parser.parse_args()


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


def normalize_text(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    return str(value).strip()


def parse_bool(value: object) -> bool:
    return normalize_text(value).lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def split_pipe(value: object) -> List[str]:
    text = normalize_text(value)

    if not text:
        return []

    result = []

    for item in text.split("|"):
        item = item.strip()

        if item and item not in result:
            result.append(item)

    return result


def join_unique(values: Iterable[object]) -> str:
    result = []

    for value in values:
        if isinstance(value, (list, tuple, set)):
            candidates = value
        else:
            candidates = [value]

        for candidate in candidates:
            text = normalize_text(candidate)

            if text and text not in result:
                result.append(text)

    return "|".join(result)


def chunks(
    values: Sequence[str],
    size: int,
) -> Iterable[List[str]]:
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


def flatten_text(value: object) -> List[str]:
    texts: List[str] = []

    if isinstance(value, dict):
        for item in value.values():
            texts.extend(flatten_text(item))
    elif isinstance(value, list):
        for item in value:
            texts.extend(flatten_text(item))
    elif isinstance(value, (str, int, float)):
        text = normalize_text(value)

        if text:
            texts.append(text)

    return texts


def contains_pattern(
    text: str,
    patterns: Sequence[str],
) -> bool:
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def safe_float(value: object) -> Optional[float]:
    text = normalize_text(value)

    if not text:
        return None

    try:
        number = float(text)
    except ValueError:
        return None

    return number if math.isfinite(number) else None


def safe_int(value: object) -> Optional[int]:
    number = safe_float(value)

    if number is None:
        return None

    return int(round(number))


def read_rcsb_rows() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"RCSB annotation file not found: {INPUT_FILE}"
        )

    dataframe = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        "PDB_ID",
        "Structure_Filter_Group",
        "Resolution_Raw",
        "Primary_Chain_Total_Residues",
        "RCSB_Query_Status",
        "Target_Mapping_Status",
        "PDB_Descriptions",
        "UniProt_IDs",
        "EC_Numbers",
        "Needs_Manual_Review",
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise RuntimeError(
            "Missing columns in RCSB CSV: "
            + ", ".join(sorted(missing))
        )

    if dataframe["PDB_ID"].str.lower().duplicated().any():
        raise RuntimeError(
            "Duplicate PDB IDs were found in the RCSB CSV."
        )

    dataframe["PDB_ID"] = (
        dataframe["PDB_ID"]
        .str.strip()
        .str.lower()
    )

    return dataframe


def collect_uniprot_ids(
    dataframe: pd.DataFrame,
) -> List[str]:
    accessions = set()

    for value in dataframe["UniProt_IDs"]:
        for accession in split_pipe(value):
            accessions.add(accession)

    return sorted(accessions)


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "GAMT-GINE-target-class-analysis/1.0 "
                "(academic research)"
            ),
            "Accept": "application/json",
        }
    )
    return session


def request_json_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    timeout: int,
    max_retries: int,
    request_interval: float,
    **kwargs,
) -> Tuple[int, object]:
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            response = session.request(
                method,
                url,
                timeout=timeout,
                **kwargs,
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
                time.sleep(wait_seconds)
                continue

            if response.status_code == 404:
                time.sleep(request_interval)
                return 404, {}

            response.raise_for_status()
            payload = response.json()
            time.sleep(request_interval)

            return response.status_code, payload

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
                f"Request failed "
                f"({attempt}/{max_retries}): "
                f"{type(error).__name__}: {error}"
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"Request failed after {max_retries} attempts: "
        f"{last_error}"
    )


def protein_name_from_json(
    entry: Dict[str, object],
) -> str:
    description = entry.get("proteinDescription") or {}

    candidate_paths = [
        (
            description.get("recommendedName")
            or {}
        ).get("fullName"),
        (
            description.get("submissionNames")
            or [{}]
        )[0].get("fullName")
        if description.get("submissionNames")
        else None,
    ]

    names = []

    for candidate in candidate_paths:
        if isinstance(candidate, dict):
            names.append(candidate.get("value"))
        else:
            names.append(candidate)

    if not any(normalize_text(name) for name in names):
        names.extend(flatten_text(description))

    return join_unique(names)


def genes_from_json(
    entry: Dict[str, object],
) -> str:
    names = []

    for gene in entry.get("genes") or []:
        gene_name = gene.get("geneName") or {}

        if isinstance(gene_name, dict):
            names.append(gene_name.get("value"))

        for synonym in gene.get("synonyms") or []:
            if isinstance(synonym, dict):
                names.append(synonym.get("value"))

    return join_unique(names)


def comments_by_type(
    entry: Dict[str, object],
    wanted_types: Sequence[str],
) -> str:
    wanted = {
        item.upper()
        for item in wanted_types
    }
    texts = []

    for comment in entry.get("comments") or []:
        comment_type = normalize_text(
            comment.get("commentType")
        ).upper()

        if comment_type in wanted:
            texts.extend(flatten_text(comment))

    return join_unique(texts)


def extract_go_terms(
    entry: Dict[str, object],
) -> Tuple[str, str]:
    go_function = []
    go_component = []

    for reference in (
        entry.get("uniProtKBCrossReferences")
        or []
    ):
        if normalize_text(
            reference.get("database")
        ).upper() != "GO":
            continue

        for prop in reference.get("properties") or []:
            value = normalize_text(prop.get("value"))

            if value.startswith("F:"):
                go_function.append(value[2:])
            elif value.startswith("C:"):
                go_component.append(value[2:])

    return (
        join_unique(go_function),
        join_unique(go_component),
    )


def extract_ec_numbers(
    entry: Dict[str, object],
) -> str:
    values = []

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "ecNumbers" and isinstance(
                    child,
                    list,
                ):
                    for item in child:
                        if isinstance(item, dict):
                            values.append(
                                item.get("value")
                            )
                        else:
                            values.append(item)
                else:
                    walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(entry.get("proteinDescription") or {})

    return join_unique(values)


def parse_uniprot_entry(
    requested_accession: str,
    entry: Dict[str, object],
) -> Dict[str, object]:
    primary_accession = normalize_text(
        entry.get("primaryAccession")
    )
    secondary_accessions = (
        entry.get("secondaryAccessions")
        or []
    )
    entry_name = normalize_text(
        entry.get("uniProtkbId")
    )

    sequence = entry.get("sequence") or {}
    organism = entry.get("organism") or {}

    keywords = []

    for keyword in entry.get("keywords") or []:
        if isinstance(keyword, dict):
            keywords.extend(
                [
                    keyword.get("name"),
                    keyword.get("id"),
                    keyword.get("category"),
                ]
            )

    features = entry.get("features") or []
    transmembrane_features = []
    intramembrane_features = []

    for feature in features:
        feature_type = normalize_text(
            feature.get("type")
        ).lower()

        if feature_type == "transmembrane":
            transmembrane_features.append(feature)
        elif feature_type == "intramembrane":
            intramembrane_features.append(feature)

    go_function, go_component = extract_go_terms(
        entry
    )

    family_text = comments_by_type(
        entry,
        ["SIMILARITY"],
    )
    function_text = comments_by_type(
        entry,
        ["FUNCTION"],
    )
    catalytic_text = comments_by_type(
        entry,
        ["CATALYTIC ACTIVITY"],
    )
    subcellular_text = comments_by_type(
        entry,
        ["SUBCELLULAR LOCATION"],
    )

    all_text = " ".join(
        flatten_text(entry)
    )

    return {
        "Requested_UniProt_ID": requested_accession,
        "Query_Status": "SUCCESS",
        "Primary_Accession": primary_accession,
        "Secondary_Accessions": join_unique(
            secondary_accessions
        ),
        "Entry_Name": entry_name,
        "Reviewed": (
            normalize_text(
                entry.get("entryType")
            ).lower().startswith(
                "uniprotkb reviewed"
            )
        ),
        "Protein_Name": protein_name_from_json(
            entry
        ),
        "Gene_Names": genes_from_json(entry),
        "Organism_Name": normalize_text(
            organism.get("scientificName")
        ),
        "NCBI_Taxonomy_ID": normalize_text(
            organism.get("taxonId")
        ),
        "Sequence_Length": sequence.get("length"),
        "Molecular_Weight_Da": sequence.get(
            "molWeight"
        ),
        "EC_Numbers": extract_ec_numbers(entry),
        "Function_Text": function_text,
        "Catalytic_Activity_Text": catalytic_text,
        "Subcellular_Location_Text": (
            subcellular_text
        ),
        "Protein_Family_Text": family_text,
        "Keywords": join_unique(keywords),
        "GO_Molecular_Function": go_function,
        "GO_Cellular_Component": go_component,
        "Transmembrane_Count": len(
            transmembrane_features
        ),
        "Intramembrane_Count": len(
            intramembrane_features
        ),
        "Transmembrane_Features_JSON": (
            json.dumps(
                transmembrane_features,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ),
        "Intramembrane_Features_JSON": (
            json.dumps(
                intramembrane_features,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ),
        "Annotation_Text": all_text,
        "Error_Message": "",
    }


def uniprot_cache_path(accession: str) -> Path:
    safe_accession = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        accession,
    )
    return (
        UNIPROT_CACHE_DIR
        / f"{safe_accession}.json"
    )


def load_uniprot_cache(
    accession: str,
) -> Optional[Dict[str, object]]:
    path = uniprot_cache_path(accession)

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def save_uniprot_failure(
    accession: str,
    status: str,
    message: str,
) -> None:
    atomic_write_json(
        {
            "Requested_UniProt_ID": accession,
            "Query_Status": status,
            "Primary_Accession": "",
            "Secondary_Accessions": "",
            "Entry_Name": "",
            "Reviewed": False,
            "Protein_Name": "",
            "Gene_Names": "",
            "Organism_Name": "",
            "NCBI_Taxonomy_ID": "",
            "Sequence_Length": None,
            "Molecular_Weight_Da": None,
            "EC_Numbers": "",
            "Function_Text": "",
            "Catalytic_Activity_Text": "",
            "Subcellular_Location_Text": "",
            "Protein_Family_Text": "",
            "Keywords": "",
            "GO_Molecular_Function": "",
            "GO_Cellular_Component": "",
            "Transmembrane_Count": 0,
            "Intramembrane_Count": 0,
            "Transmembrane_Features_JSON": "[]",
            "Intramembrane_Features_JSON": "[]",
            "Annotation_Text": "",
            "Error_Message": message,
        },
        uniprot_cache_path(accession),
    )


def fetch_uniprot_batch(
    session: requests.Session,
    accessions: Sequence[str],
    args: argparse.Namespace,
) -> None:
    query = "(" + " OR ".join(
        f"accession:{accession}"
        for accession in accessions
    ) + ")"

    params = {
        "query": query,
        "format": "json",
        "fields": ",".join(UNIPROT_FIELDS),
        "size": max(500, len(accessions)),
    }

    try:
        _, payload = request_json_with_retry(
            session=session,
            method="GET",
            url=UNIPROT_SEARCH_URL,
            timeout=args.timeout,
            max_retries=args.max_retries,
            request_interval=args.request_interval,
            params=params,
        )
    except Exception as selected_error:
        # 某些UniProt部署可能临时不接受某个fields名称。
        # 回退为完整JSON查询，保证流程仍可继续。
        print(
            "Selected-field UniProt query failed; "
            "retrying with full JSON."
        )

        fallback_params = {
            "query": query,
            "format": "json",
            "size": max(500, len(accessions)),
        }

        try:
            _, payload = request_json_with_retry(
                session=session,
                method="GET",
                url=UNIPROT_SEARCH_URL,
                timeout=args.timeout,
                max_retries=args.max_retries,
                request_interval=args.request_interval,
                params=fallback_params,
            )
        except Exception as full_error:
            message = (
                f"Selected-fields error: {selected_error}; "
                f"full-JSON error: {full_error}"
            )

            for accession in accessions:
                save_uniprot_failure(
                    accession,
                    "BATCH_REQUEST_FAILED",
                    message,
                )
            return

    results = (
        payload.get("results")
        if isinstance(payload, dict)
        else []
    ) or []

    accession_to_entry: Dict[
        str,
        Dict[str, object],
    ] = {}

    for entry in results:
        primary = normalize_text(
            entry.get("primaryAccession")
        )
        secondary = [
            normalize_text(item)
            for item in (
                entry.get("secondaryAccessions")
                or []
            )
        ]

        for key in [primary, *secondary]:
            if key:
                accession_to_entry[key] = entry

    for accession in accessions:
        entry = accession_to_entry.get(accession)

        if entry is None:
            # 对旧accession、secondary accession或isoform进行单条回退查询。
            single_url = UNIPROT_ENTRY_URL.format(
                accession=accession
            )

            try:
                status_code, single_payload = (
                    request_json_with_retry(
                        session=session,
                        method="GET",
                        url=single_url,
                        timeout=args.timeout,
                        max_retries=args.max_retries,
                        request_interval=(
                            args.request_interval
                        ),
                    )
                )

                if (
                    status_code == 404
                    or not isinstance(
                        single_payload,
                        dict,
                    )
                    or not single_payload
                ):
                    save_uniprot_failure(
                        accession,
                        "NOT_RETURNED",
                        (
                            "The accession was absent from "
                            "both batch and single-entry queries."
                        ),
                    )
                    continue

                entry = single_payload

            except Exception as error:
                save_uniprot_failure(
                    accession,
                    "SINGLE_QUERY_FAILED",
                    (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                )
                continue

        annotation = parse_uniprot_entry(
            accession,
            entry,
        )
        atomic_write_json(
            annotation,
            uniprot_cache_path(accession),
        )


def fetch_uniprot_annotations(
    accessions: Sequence[str],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    session = make_session()
    to_query = []

    for accession in accessions:
        cached = load_uniprot_cache(accession)

        if args.overwrite or cached is None:
            to_query.append(accession)
        elif (
            args.retry_failures
            and cached.get("Query_Status") != "SUCCESS"
        ):
            to_query.append(accession)

    print(
        f"Unique UniProt IDs selected: {len(accessions)}"
    )
    print(
        f"UniProt IDs requiring queries: {len(to_query)}"
    )
    print(
        "UniProt IDs already cached: "
        f"{len(accessions) - len(to_query)}"
    )

    batch_list = list(
        chunks(to_query, args.batch_size)
    )

    for batch in tqdm(
        batch_list,
        desc="Querying UniProt batches",
    ):
        fetch_uniprot_batch(
            session,
            batch,
            args,
        )

    annotations = []

    for accession in accessions:
        cached = load_uniprot_cache(accession)

        if cached is None:
            save_uniprot_failure(
                accession,
                "CACHE_MISSING",
                "No readable cache was generated.",
            )
            cached = load_uniprot_cache(accession)

        annotations.append(cached or {})

    return annotations


def preliminary_gpcr_candidate(
    annotation: Dict[str, object],
) -> bool:
    text = " ".join(
        [
            normalize_text(
                annotation.get("Protein_Name")
            ),
            normalize_text(
                annotation.get("Protein_Family_Text")
            ),
            normalize_text(
                annotation.get("Keywords")
            ),
            normalize_text(
                annotation.get("Function_Text")
            ),
            normalize_text(
                annotation.get("Annotation_Text")
            ),
        ]
    ).lower()

    if contains_pattern(
        text,
        STRONG_GPCR_PATTERNS,
    ):
        return True

    tm_count = safe_int(
        annotation.get("Transmembrane_Count")
    ) or 0

    return (
        tm_count >= 5
        and "receptor" in text
        and "g protein" in text
    )


def gpcrdb_cache_path(accession: str) -> Path:
    safe_accession = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        accession,
    )
    return (
        GPCRDB_CACHE_DIR
        / f"{safe_accession}.json"
    )


def load_gpcrdb_cache(
    accession: str,
) -> Optional[Dict[str, object]]:
    path = gpcrdb_cache_path(accession)

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def fetch_gpcrdb_checks(
    annotations: Sequence[Dict[str, object]],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    candidates = [
        annotation
        for annotation in annotations
        if (
            annotation.get("Query_Status")
            == "SUCCESS"
            and preliminary_gpcr_candidate(
                annotation
            )
        )
    ]

    session = make_session()
    rows = []

    for annotation in tqdm(
        candidates,
        desc="Checking GPCRdb candidates",
    ):
        accession = normalize_text(
            annotation.get(
                "Requested_UniProt_ID"
            )
        )
        entry_name = normalize_text(
            annotation.get("Entry_Name")
        ).lower()

        cached = load_gpcrdb_cache(accession)

        need_query = (
            args.overwrite
            or cached is None
            or (
                args.retry_failures
                and cached.get("GPCRdb_Status")
                not in {
                    "CONFIRMED",
                    "NOT_FOUND",
                }
            )
        )

        if args.skip_gpcrdb:
            record = {
                "UniProt_ID": accession,
                "Entry_Name": entry_name,
                "GPCRdb_Status": "SKIPPED",
                "GPCRdb_Entry_Name": "",
                "GPCRdb_Family": "",
                "Error_Message": "",
            }
            rows.append(record)
            continue

        if need_query:
            if not entry_name:
                record = {
                    "UniProt_ID": accession,
                    "Entry_Name": "",
                    "GPCRdb_Status": (
                        "NO_ENTRY_NAME"
                    ),
                    "GPCRdb_Entry_Name": "",
                    "GPCRdb_Family": "",
                    "Error_Message": (
                        "UniProt entry name is missing."
                    ),
                }
            else:
                url = GPCRDB_PROTEIN_URL.format(
                    entry_name=entry_name
                )

                try:
                    status_code, payload = (
                        request_json_with_retry(
                            session=session,
                            method="GET",
                            url=url,
                            timeout=args.timeout,
                            max_retries=(
                                args.max_retries
                            ),
                            request_interval=(
                                args.request_interval
                            ),
                        )
                    )

                    if status_code == 404:
                        record = {
                            "UniProt_ID": accession,
                            "Entry_Name": entry_name,
                            "GPCRdb_Status": (
                                "NOT_FOUND"
                            ),
                            "GPCRdb_Entry_Name": "",
                            "GPCRdb_Family": "",
                            "Error_Message": "",
                        }
                    else:
                        family = ""

                        if isinstance(payload, dict):
                            family_value = payload.get(
                                "family"
                            )

                            if isinstance(
                                family_value,
                                dict,
                            ):
                                family = join_unique(
                                    flatten_text(
                                        family_value
                                    )
                                )
                            else:
                                family = normalize_text(
                                    family_value
                                )

                        record = {
                            "UniProt_ID": accession,
                            "Entry_Name": entry_name,
                            "GPCRdb_Status": (
                                "CONFIRMED"
                            ),
                            "GPCRdb_Entry_Name": (
                                normalize_text(
                                    payload.get(
                                        "entry_name"
                                    )
                                )
                                if isinstance(
                                    payload,
                                    dict,
                                )
                                else ""
                            ),
                            "GPCRdb_Family": family,
                            "Error_Message": "",
                        }

                except Exception as error:
                    record = {
                        "UniProt_ID": accession,
                        "Entry_Name": entry_name,
                        "GPCRdb_Status": (
                            "REQUEST_FAILED"
                        ),
                        "GPCRdb_Entry_Name": "",
                        "GPCRdb_Family": "",
                        "Error_Message": (
                            f"{type(error).__name__}: "
                            f"{error}"
                        ),
                    }

            atomic_write_json(
                record,
                gpcrdb_cache_path(accession),
            )
            cached = record

        rows.append(cached or {})

    return rows


def extract_ec_list(value: object) -> List[str]:
    text = normalize_text(value)

    if not text:
        return []

    candidates = re.split(
        r"[|,; ]+",
        text,
    )

    return [
        candidate
        for candidate in candidates
        if re.match(
            r"^\d+(?:\.\d+|-){1,3}",
            candidate,
        )
    ]


def classify_single_uniprot(
    annotation: Dict[str, object],
    gpcrdb_record: Optional[
        Dict[str, object]
    ],
) -> Dict[str, object]:
    protein_name = normalize_text(
        annotation.get("Protein_Name")
    )
    family_text = normalize_text(
        annotation.get("Protein_Family_Text")
    )
    keywords = normalize_text(
        annotation.get("Keywords")
    )
    function_text = normalize_text(
        annotation.get("Function_Text")
    )
    catalytic_text = normalize_text(
        annotation.get(
            "Catalytic_Activity_Text"
        )
    )
    location_text = normalize_text(
        annotation.get(
            "Subcellular_Location_Text"
        )
    )
    go_function = normalize_text(
        annotation.get(
            "GO_Molecular_Function"
        )
    )
    go_component = normalize_text(
        annotation.get(
            "GO_Cellular_Component"
        )
    )
    annotation_text = normalize_text(
        annotation.get("Annotation_Text")
    )

    text = " ".join(
        [
            protein_name,
            family_text,
            keywords,
            function_text,
            catalytic_text,
            location_text,
            go_function,
            go_component,
            annotation_text,
        ]
    ).lower()

    tm_count = (
        safe_int(
            annotation.get(
                "Transmembrane_Count"
            )
        )
        or 0
    )
    intramembrane_count = (
        safe_int(
            annotation.get(
                "Intramembrane_Count"
            )
        )
        or 0
    )

    ec_numbers = extract_ec_list(
        annotation.get("EC_Numbers")
    )

    gpcrdb_confirmed = (
        gpcrdb_record is not None
        and gpcrdb_record.get(
            "GPCRdb_Status"
        ) == "CONFIRMED"
    )

    strong_gpcr = contains_pattern(
        text,
        STRONG_GPCR_PATTERNS,
    )
    ion_channel = contains_pattern(
        text,
        ION_CHANNEL_PATTERNS,
    )
    nuclear_receptor = contains_pattern(
        text,
        NUCLEAR_RECEPTOR_PATTERNS,
    )

    kinase_ec = any(
        ec.startswith("2.7")
        for ec in ec_numbers
    )
    kinase_text = contains_pattern(
        " ".join(
            [
                protein_name,
                family_text,
                function_text,
                catalytic_text,
                go_function,
            ]
        ).lower(),
        KINASE_PATTERNS,
    )

    protease_ec = any(
        ec.startswith("3.4")
        for ec in ec_numbers
    )
    protease_text = contains_pattern(
        " ".join(
            [
                protein_name,
                family_text,
                function_text,
                catalytic_text,
                go_function,
            ]
        ).lower(),
        PROTEASE_PATTERNS,
    )
    inhibitor_only = (
        "protease inhibitor" in text
        or "peptidase inhibitor" in text
    ) and not protease_ec

    has_enzyme_evidence = bool(
        ec_numbers
        or catalytic_text
    )

    membrane_text = contains_pattern(
        " ".join(
            [
                location_text,
                go_component,
                keywords,
                family_text,
                protein_name,
            ]
        ).lower(),
        MEMBRANE_PATTERNS,
    )

    is_membrane = bool(
        tm_count > 0
        or intramembrane_count > 0
        or membrane_text
    )

    if gpcrdb_confirmed:
        target_class = "GPCR"
        evidence = "GPCRdb confirmed"
        confidence = "HIGH"
    elif strong_gpcr:
        target_class = "GPCR"
        evidence = (
            "Strong UniProt GPCR family/name evidence"
        )
        confidence = "HIGH"
    elif ion_channel:
        target_class = "Ion channel"
        evidence = (
            "UniProt ion-channel name/family/GO evidence"
        )
        confidence = "HIGH"
    elif nuclear_receptor:
        target_class = "Nuclear receptor"
        evidence = (
            "UniProt nuclear-receptor name/family evidence"
        )
        confidence = "HIGH"
    elif kinase_ec:
        target_class = "Kinase"
        evidence = (
            "EC 2.7 phosphotransferase evidence"
        )
        confidence = "HIGH"
    elif kinase_text:
        target_class = "Kinase"
        evidence = (
            "UniProt kinase name/family/function evidence"
        )
        confidence = "MEDIUM"
    elif protease_ec:
        target_class = "Protease"
        evidence = "EC 3.4 peptidase evidence"
        confidence = "HIGH"
    elif protease_text and not inhibitor_only:
        target_class = "Protease"
        evidence = (
            "UniProt protease/peptidase "
            "name/family/function evidence"
        )
        confidence = "MEDIUM"
    elif has_enzyme_evidence:
        target_class = "Other enzyme"
        evidence = (
            "EC number or catalytic-activity evidence"
        )
        confidence = "HIGH"
    elif is_membrane:
        target_class = "Other membrane protein"
        evidence = (
            "Transmembrane feature or membrane-location evidence"
        )
        confidence = "HIGH" if tm_count > 0 else "MEDIUM"
    elif annotation.get("Query_Status") == "SUCCESS":
        target_class = "Other soluble protein"
        evidence = (
            "No membrane or enzyme evidence in "
            "retrieved UniProt annotation"
        )
        confidence = "MEDIUM"
    else:
        target_class = "Unclassified"
        evidence = "UniProt annotation unavailable"
        confidence = "LOW"

    return {
        "Target_Class": target_class,
        "Classification_Evidence": evidence,
        "Classification_Confidence": confidence,
        "Is_GPCR": target_class == "GPCR",
        "Is_Ion_Channel": (
            target_class == "Ion channel"
        ),
        "Is_Nuclear_Receptor": (
            target_class == "Nuclear receptor"
        ),
        "Is_Kinase": target_class == "Kinase",
        "Is_Protease": target_class == "Protease",
        "Is_Enzyme": target_class in {
            "Kinase",
            "Protease",
            "Other enzyme",
        },
        "Is_Membrane": is_membrane,
        "Transmembrane_Count": tm_count,
        "Intramembrane_Count": (
            intramembrane_count
        ),
        "GPCRdb_Confirmed": gpcrdb_confirmed,
    }


def annotation_lookup(
    annotations: Sequence[Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    return {
        normalize_text(
            row.get("Requested_UniProt_ID")
        ): row
        for row in annotations
        if normalize_text(
            row.get("Requested_UniProt_ID")
        )
    }


def gpcrdb_lookup(
    rows: Sequence[Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    return {
        normalize_text(
            row.get("UniProt_ID")
        ): row
        for row in rows
        if normalize_text(
            row.get("UniProt_ID")
        )
    }


def choose_class(
    classes: Sequence[str],
) -> str:
    class_set = set(classes)

    for target_class in (
        CLASSIFICATION_PRIORITY
    ):
        if target_class in class_set:
            return target_class

    return "Unclassified"


def combine_pdb_annotations(
    rcsb_dataframe: pd.DataFrame,
    uni_lookup: Dict[
        str,
        Dict[str, object],
    ],
    gpcr_lookup: Dict[
        str,
        Dict[str, object],
    ],
) -> pd.DataFrame:
    rows = []

    for _, source in rcsb_dataframe.iterrows():
        pdb_id = normalize_text(
            source["PDB_ID"]
        ).lower()
        accessions = split_pipe(
            source.get("UniProt_IDs", "")
        )

        per_accession = []
        accession_classes = []

        for accession in accessions:
            annotation = uni_lookup.get(
                accession
            )

            if annotation is None:
                annotation = {
                    "Requested_UniProt_ID": (
                        accession
                    ),
                    "Query_Status": (
                        "ANNOTATION_MISSING"
                    ),
                }

            classification = (
                classify_single_uniprot(
                    annotation,
                    gpcr_lookup.get(accession),
                )
            )
            accession_classes.append(
                classification["Target_Class"]
            )

            per_accession.append(
                {
                    "UniProt_ID": accession,
                    "Annotation": annotation,
                    "Classification": (
                        classification
                    ),
                }
            )

        if accession_classes:
            target_class = choose_class(
                accession_classes
            )
        else:
            target_class = "Unclassified"

        selected_items = [
            item
            for item in per_accession
            if (
                item["Classification"][
                    "Target_Class"
                ]
                == target_class
            )
        ]

        selected_item = (
            selected_items[0]
            if selected_items
            else None
        )

        selected_annotation = (
            selected_item["Annotation"]
            if selected_item
            else {}
        )
        selected_classification = (
            selected_item["Classification"]
            if selected_item
            else {
                "Target_Class": "Unclassified",
                "Classification_Evidence": (
                    "No mapped UniProt accession"
                ),
                "Classification_Confidence": (
                    "LOW"
                ),
                "Is_GPCR": False,
                "Is_Ion_Channel": False,
                "Is_Nuclear_Receptor": False,
                "Is_Kinase": False,
                "Is_Protease": False,
                "Is_Enzyme": False,
                "Is_Membrane": False,
                "Transmembrane_Count": 0,
                "Intramembrane_Count": 0,
                "GPCRdb_Confirmed": False,
            }
        )

        classes_unique = sorted(
            set(accession_classes)
        )
        class_conflict = (
            len(classes_unique) > 1
        )

        construct_length = safe_int(
            source.get(
                "Primary_Chain_Total_Residues"
            )
        )
        uniprot_length = safe_int(
            selected_annotation.get(
                "Sequence_Length"
            )
        )
        molecular_weight = safe_float(
            selected_annotation.get(
                "Molecular_Weight_Da"
            )
        )

        is_membrane = bool(
            selected_classification[
                "Is_Membrane"
            ]
        )

        is_small_150 = bool(
            not is_membrane
            and construct_length is not None
            and construct_length <= 150
        )
        is_small_200 = bool(
            not is_membrane
            and construct_length is not None
            and construct_length <= 200
        )
        is_small_250 = bool(
            not is_membrane
            and construct_length is not None
            and construct_length <= 250
        )

        review_reasons = []

        if not accessions:
            review_reasons.append(
                "No UniProt mapping"
            )
        if class_conflict:
            review_reasons.append(
                "Multiple UniProt IDs have conflicting classes"
            )
        if target_class == "Unclassified":
            review_reasons.append(
                "Target class unclassified"
            )
        if (
            selected_classification[
                "Classification_Confidence"
            ]
            == "LOW"
        ):
            review_reasons.append(
                "Low classification confidence"
            )
        if parse_bool(
            source.get(
                "Needs_Manual_Review"
            )
        ):
            review_reasons.append(
                "RCSB mapping flagged for review"
            )
        if (
            selected_classification[
                "Target_Class"
            ]
            == "GPCR"
            and preliminary_gpcr_candidate(
                selected_annotation
            )
            and not selected_classification[
                "GPCRdb_Confirmed"
            ]
        ):
            review_reasons.append(
                "GPCR not confirmed by GPCRdb"
            )

        rows.append(
            {
                **source.to_dict(),
                "Selected_UniProt_ID": (
                    normalize_text(
                        selected_annotation.get(
                            "Requested_UniProt_ID"
                        )
                    )
                ),
                "Selected_UniProt_Primary_Accession": (
                    normalize_text(
                        selected_annotation.get(
                            "Primary_Accession"
                        )
                    )
                ),
                "Selected_UniProt_Entry_Name": (
                    normalize_text(
                        selected_annotation.get(
                            "Entry_Name"
                        )
                    )
                ),
                "Selected_Protein_Name": (
                    normalize_text(
                        selected_annotation.get(
                            "Protein_Name"
                        )
                    )
                ),
                "Selected_Gene_Names": (
                    normalize_text(
                        selected_annotation.get(
                            "Gene_Names"
                        )
                    )
                ),
                "UniProt_Sequence_Length": (
                    uniprot_length
                ),
                "UniProt_Molecular_Weight_Da": (
                    molecular_weight
                ),
                "UniProt_EC_Numbers": (
                    normalize_text(
                        selected_annotation.get(
                            "EC_Numbers"
                        )
                    )
                ),
                "UniProt_Protein_Family": (
                    normalize_text(
                        selected_annotation.get(
                            "Protein_Family_Text"
                        )
                    )
                ),
                "UniProt_Keywords": (
                    normalize_text(
                        selected_annotation.get(
                            "Keywords"
                        )
                    )
                ),
                "UniProt_Subcellular_Location": (
                    normalize_text(
                        selected_annotation.get(
                            "Subcellular_Location_Text"
                        )
                    )
                ),
                "UniProt_GO_Molecular_Function": (
                    normalize_text(
                        selected_annotation.get(
                            "GO_Molecular_Function"
                        )
                    )
                ),
                "UniProt_GO_Cellular_Component": (
                    normalize_text(
                        selected_annotation.get(
                            "GO_Cellular_Component"
                        )
                    )
                ),
                "Target_Class": target_class,
                "All_Mapped_Target_Classes": (
                    "|".join(classes_unique)
                ),
                "Multiple_UniProt_Class_Conflict": (
                    class_conflict
                ),
                "Classification_Evidence": (
                    selected_classification[
                        "Classification_Evidence"
                    ]
                ),
                "Classification_Confidence": (
                    selected_classification[
                        "Classification_Confidence"
                    ]
                ),
                "Is_GPCR": (
                    selected_classification[
                        "Is_GPCR"
                    ]
                ),
                "Is_Ion_Channel": (
                    selected_classification[
                        "Is_Ion_Channel"
                    ]
                ),
                "Is_Nuclear_Receptor": (
                    selected_classification[
                        "Is_Nuclear_Receptor"
                    ]
                ),
                "Is_Kinase": (
                    selected_classification[
                        "Is_Kinase"
                    ]
                ),
                "Is_Protease": (
                    selected_classification[
                        "Is_Protease"
                    ]
                ),
                "Is_Enzyme": (
                    selected_classification[
                        "Is_Enzyme"
                    ]
                ),
                "Is_Membrane": is_membrane,
                "Transmembrane_Count": (
                    selected_classification[
                        "Transmembrane_Count"
                    ]
                ),
                "GPCRdb_Confirmed": (
                    selected_classification[
                        "GPCRdb_Confirmed"
                    ]
                ),
                "PDB_Construct_Length": (
                    construct_length
                ),
                "Is_Small_Soluble_150": (
                    is_small_150
                ),
                "Is_Small_Soluble_200": (
                    is_small_200
                ),
                "Is_Small_Soluble_250": (
                    is_small_250
                ),
                "Manual_Review": bool(
                    review_reasons
                ),
                "Manual_Review_Reasons": (
                    "|".join(review_reasons)
                ),
            }
        )

    return pd.DataFrame(rows)


def bh_adjust(
    p_values: Sequence[float],
) -> List[float]:
    array = np.asarray(
        p_values,
        dtype=float,
    )
    count = len(array)

    if count == 0:
        return []

    order = np.argsort(array)
    adjusted = np.empty(
        count,
        dtype=float,
    )
    running_min = 1.0

    for reverse_rank in range(
        count - 1,
        -1,
        -1,
    ):
        original_index = order[
            reverse_rank
        ]
        rank = reverse_rank + 1
        value = (
            array[original_index]
            * count
            / rank
        )
        running_min = min(
            running_min,
            value,
        )
        adjusted[original_index] = min(
            running_min,
            1.0,
        )

    return adjusted.tolist()


def complex_count_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    raw_total = len(dataframe)
    retained_mask = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    nmr_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    resolution_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )

    rows = []

    for target_class in CLASS_ORDER:
        class_mask = (
            dataframe["Target_Class"]
            == target_class
        )

        raw_n = int(class_mask.sum())
        retained_n = int(
            (class_mask & retained_mask).sum()
        )
        nmr_removed_n = int(
            (class_mask & nmr_mask).sum()
        )
        resolution_removed_n = int(
            (
                class_mask
                & resolution_mask
            ).sum()
        )
        removed_n = (
            nmr_removed_n
            + resolution_removed_n
        )

        rows.append(
            {
                "Target_Class": target_class,
                "Raw_N": raw_n,
                "Retained_N": retained_n,
                "Removed_N": removed_n,
                "NMR_Removed_N": nmr_removed_n,
                "Resolution_GT_3A_Removed_N": (
                    resolution_removed_n
                ),
                "Retention_Rate": (
                    retained_n / raw_n
                    if raw_n > 0
                    else np.nan
                ),
                "Raw_Percent": (
                    raw_n / raw_total
                    if raw_total > 0
                    else np.nan
                ),
                "Retained_Percent": (
                    retained_n
                    / int(retained_mask.sum())
                    if retained_mask.sum() > 0
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def explode_unique_targets(
    combined: pd.DataFrame,
    uni_lookup: Dict[
        str,
        Dict[str, object],
    ],
    gpcr_lookup: Dict[
        str,
        Dict[str, object],
    ],
) -> pd.DataFrame:
    rows = []

    for _, source in combined.iterrows():
        for accession in split_pipe(
            source.get("UniProt_IDs", "")
        ):
            annotation = uni_lookup.get(
                accession,
                {
                    "Requested_UniProt_ID": (
                        accession
                    ),
                    "Query_Status": (
                        "ANNOTATION_MISSING"
                    ),
                },
            )
            classification = (
                classify_single_uniprot(
                    annotation,
                    gpcr_lookup.get(accession),
                )
            )

            rows.append(
                {
                    "PDB_ID": source["PDB_ID"],
                    "UniProt_ID": accession,
                    "Target_Class": (
                        classification[
                            "Target_Class"
                        ]
                    ),
                    "Structure_Filter_Group": (
                        source[
                            "Structure_Filter_Group"
                        ]
                    ),
                }
            )

    return pd.DataFrame(rows)


def unique_target_count_table(
    exploded: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for target_class in CLASS_ORDER:
        subset = exploded[
            exploded["Target_Class"]
            == target_class
        ]

        raw_targets = set(
            subset["UniProt_ID"]
        )
        retained_targets = set(
            subset.loc[
                subset[
                    "Structure_Filter_Group"
                ]
                == "retained",
                "UniProt_ID",
            ]
        )
        nmr_targets = set(
            subset.loc[
                subset[
                    "Structure_Filter_Group"
                ]
                == "removed_nmr",
                "UniProt_ID",
            ]
        )
        resolution_targets = set(
            subset.loc[
                subset[
                    "Structure_Filter_Group"
                ]
                == "removed_resolution_gt_3A",
                "UniProt_ID",
            ]
        )

        removed_only = (
            raw_targets - retained_targets
        )

        rows.append(
            {
                "Target_Class": target_class,
                "Raw_Unique_UniProt_N": len(
                    raw_targets
                ),
                "Retained_Unique_UniProt_N": (
                    len(retained_targets)
                ),
                "Removed_Only_Unique_UniProt_N": (
                    len(removed_only)
                ),
                "Any_NMR_Removed_UniProt_N": (
                    len(nmr_targets)
                ),
                "Any_Resolution_GT_3A_Removed_UniProt_N": (
                    len(resolution_targets)
                ),
                "Unique_Target_Retention_Rate": (
                    len(retained_targets)
                    / len(raw_targets)
                    if raw_targets
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def fisher_row(
    target_class: str,
    comparison: str,
    class_case: int,
    class_control: int,
    nonclass_case: int,
    nonclass_control: int,
) -> Dict[str, object]:
    table = [
        [class_case, class_control],
        [nonclass_case, nonclass_control],
    ]

    odds_ratio, p_value = fisher_exact(
        table,
        alternative="two-sided",
    )

    return {
        "Target_Class": target_class,
        "Comparison": comparison,
        "Class_Case_N": class_case,
        "Class_Control_N": class_control,
        "Nonclass_Case_N": nonclass_case,
        "Nonclass_Control_N": (
            nonclass_control
        ),
        "Odds_Ratio": odds_ratio,
        "P_Value": p_value,
    }


def class_enrichment_tests(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    retained_mask = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    removed_mask = ~retained_mask
    nmr_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    non_nmr_mask = ~nmr_mask
    resolution_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )
    non_nmr_non_resolution_mask = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )

    rows = []

    for target_class in CLASS_ORDER:
        class_mask = (
            dataframe["Target_Class"]
            == target_class
        )
        nonclass_mask = ~class_mask

        rows.append(
            fisher_row(
                target_class,
                "Any structure-filter removal vs retained",
                int(
                    (
                        class_mask
                        & removed_mask
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & retained_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & removed_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & retained_mask
                    ).sum()
                ),
            )
        )

        rows.append(
            fisher_row(
                target_class,
                "NMR vs non-NMR",
                int(
                    (
                        class_mask
                        & nmr_mask
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & non_nmr_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & nmr_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & non_nmr_mask
                    ).sum()
                ),
            )
        )

        rows.append(
            fisher_row(
                target_class,
                (
                    "Resolution >3.0 A vs retained "
                    "among non-NMR"
                ),
                int(
                    (
                        class_mask
                        & resolution_mask
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & non_nmr_non_resolution_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & resolution_mask
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & non_nmr_non_resolution_mask
                    ).sum()
                ),
            )
        )

    result = pd.DataFrame(rows)
    result["BH_Adjusted_P"] = np.nan

    for comparison in result[
        "Comparison"
    ].unique():
        mask = (
            result["Comparison"]
            == comparison
        )
        result.loc[
            mask,
            "BH_Adjusted_P",
        ] = bh_adjust(
            result.loc[
                mask,
                "P_Value",
            ].to_numpy(
                dtype=float
            )
        )

    return result


def cliffs_delta_from_u(
    u_statistic: float,
    n_x: int,
    n_y: int,
) -> float:
    if n_x == 0 or n_y == 0:
        return float("nan")

    return (
        2.0
        * u_statistic
        / (n_x * n_y)
        - 1.0
    )


def small_soluble_analysis(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    nmr_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    retained_mask = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    resolution_mask = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )

    for threshold in [150, 200, 250]:
        column = (
            f"Is_Small_Soluble_{threshold}"
        )
        flag = dataframe[column].map(parse_bool)

        nmr_small = int(
            (nmr_mask & flag).sum()
        )
        nmr_not_small = int(
            (nmr_mask & ~flag).sum()
        )
        non_nmr_small = int(
            (~nmr_mask & flag).sum()
        )
        non_nmr_not_small = int(
            (~nmr_mask & ~flag).sum()
        )

        odds_ratio, p_value = fisher_exact(
            [
                [nmr_small, nmr_not_small],
                [
                    non_nmr_small,
                    non_nmr_not_small,
                ],
            ],
            alternative="two-sided",
        )

        rows.append(
            {
                "Analysis": (
                    "Small soluble enrichment in NMR"
                ),
                "Threshold_AA": threshold,
                "Raw_N": int(flag.sum()),
                "Retained_N": int(
                    (
                        retained_mask
                        & flag
                    ).sum()
                ),
                "NMR_Removed_N": nmr_small,
                "Resolution_GT_3A_Removed_N": int(
                    (
                        resolution_mask
                        & flag
                    ).sum()
                ),
                "Odds_Ratio": odds_ratio,
                "P_Value": p_value,
                "Statistic": np.nan,
                "Cliffs_Delta": np.nan,
                "Group_1_Median": np.nan,
                "Group_2_Median": np.nan,
            }
        )

    length_values = pd.to_numeric(
        dataframe["PDB_Construct_Length"],
        errors="coerce",
    )

    nmr_lengths = length_values[
        nmr_mask
    ].dropna().to_numpy()
    retained_lengths = length_values[
        retained_mask
    ].dropna().to_numpy()

    if (
        len(nmr_lengths) > 0
        and len(retained_lengths) > 0
    ):
        u_statistic, p_value = mannwhitneyu(
            nmr_lengths,
            retained_lengths,
            alternative="two-sided",
        )
        delta = cliffs_delta_from_u(
            u_statistic,
            len(nmr_lengths),
            len(retained_lengths),
        )
    else:
        u_statistic = np.nan
        p_value = np.nan
        delta = np.nan

    rows.append(
        {
            "Analysis": (
                "PDB construct length: NMR vs retained"
            ),
            "Threshold_AA": np.nan,
            "Raw_N": len(dataframe),
            "Retained_N": len(
                retained_lengths
            ),
            "NMR_Removed_N": len(
                nmr_lengths
            ),
            "Resolution_GT_3A_Removed_N": (
                np.nan
            ),
            "Odds_Ratio": np.nan,
            "P_Value": p_value,
            "Statistic": u_statistic,
            "Cliffs_Delta": delta,
            "Group_1_Median": (
                float(
                    np.median(nmr_lengths)
                )
                if len(nmr_lengths)
                else np.nan
            ),
            "Group_2_Median": (
                float(
                    np.median(
                        retained_lengths
                    )
                )
                if len(retained_lengths)
                else np.nan
            ),
        }
    )

    result = pd.DataFrame(rows)
    result["BH_Adjusted_P"] = bh_adjust(
        result["P_Value"]
        .fillna(1.0)
        .to_numpy(dtype=float)
    )

    return result


def write_dataframe(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError(
            "--batch-size must be at least 1."
        )
    if args.timeout < 1:
        raise ValueError(
            "--timeout must be at least 1."
        )
    if args.max_retries < 1:
        raise ValueError(
            "--max-retries must be at least 1."
        )
    if args.request_interval < 0:
        raise ValueError(
            "--request-interval cannot be negative."
        )
    if (
        args.limit_uniprot is not None
        and args.limit_uniprot < 1
    ):
        raise ValueError(
            "--limit-uniprot must be at least 1."
        )

    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    UNIPROT_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    GPCRDB_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    start_time = time.time()

    rcsb_dataframe = read_rcsb_rows()
    all_accessions = collect_uniprot_ids(
        rcsb_dataframe
    )

    selected_accessions = (
        all_accessions[
            : args.limit_uniprot
        ]
        if args.limit_uniprot
        is not None
        else all_accessions
    )

    print("=" * 78)
    print("UniProt annotation and target-class analysis")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"RCSB input rows: {len(rcsb_dataframe)}")
    print(
        "Unique UniProt IDs in RCSB file: "
        f"{len(all_accessions)}"
    )
    print(
        "Unique UniProt IDs selected: "
        f"{len(selected_accessions)}"
    )
    print("=" * 78)

    annotations = fetch_uniprot_annotations(
        selected_accessions,
        args,
    )

    gpcrdb_rows = fetch_gpcrdb_checks(
        annotations,
        args,
    )

    uniprot_dataframe = pd.DataFrame(
        annotations
    )
    gpcrdb_dataframe = pd.DataFrame(
        gpcrdb_rows
    )

    write_dataframe(
        uniprot_dataframe,
        UNIPROT_OUTPUT,
    )
    write_dataframe(
        gpcrdb_dataframe,
        GPCRDB_OUTPUT,
    )

    # 测试模式只对部分UniProt做了注释，仍会生成预览结果，
    # 但不能作为正式论文统计。
    uni_lookup = annotation_lookup(
        annotations
    )
    gpcr_lookup = gpcrdb_lookup(
        gpcrdb_rows
    )

    combined = combine_pdb_annotations(
        rcsb_dataframe,
        uni_lookup,
        gpcr_lookup,
    )

    complex_counts = complex_count_table(
        combined
    )
    exploded = explode_unique_targets(
        combined,
        uni_lookup,
        gpcr_lookup,
    )
    unique_counts = unique_target_count_table(
        exploded
    )
    enrichment = class_enrichment_tests(
        combined
    )
    small_soluble = (
        small_soluble_analysis(
            combined
        )
    )
    manual_review = combined[
        combined["Manual_Review"].map(
            parse_bool
        )
    ].copy()

    write_dataframe(
        combined,
        COMBINED_OUTPUT,
    )
    write_dataframe(
        complex_counts,
        COMPLEX_COUNTS_OUTPUT,
    )
    write_dataframe(
        unique_counts,
        UNIQUE_TARGET_COUNTS_OUTPUT,
    )
    write_dataframe(
        enrichment,
        ENRICHMENT_OUTPUT,
    )
    write_dataframe(
        small_soluble,
        SMALL_SOLUBLE_OUTPUT,
    )
    write_dataframe(
        manual_review,
        MANUAL_REVIEW_OUTPUT,
    )

    uniprot_status_counts = Counter(
        normalize_text(
            row.get("Query_Status")
        )
        for row in annotations
    )
    gpcrdb_status_counts = Counter(
        normalize_text(
            row.get("GPCRdb_Status")
        )
        for row in gpcrdb_rows
    )
    class_counts = Counter(
        combined["Target_Class"]
    )

    elapsed = time.time() - start_time

    summary_lines = [
        "=" * 78,
        "Target-class analysis summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"RCSB input complexes: {len(rcsb_dataframe)}",
        (
            "Unique UniProt IDs in RCSB input: "
            f"{len(all_accessions)}"
        ),
        (
            "Unique UniProt IDs processed in this run: "
            f"{len(selected_accessions)}"
        ),
        (
            "Run mode: "
            + (
                "TEST / INCOMPLETE"
                if args.limit_uniprot
                is not None
                else "FULL"
            )
        ),
        "",
        "UniProt query status:",
    ]

    for status, count in sorted(
        uniprot_status_counts.items()
    ):
        summary_lines.append(
            f"  {status or '<blank>'}: {count}"
        )

    summary_lines.append("")
    summary_lines.append(
        "GPCRdb candidate-check status:"
    )

    if gpcrdb_status_counts:
        for status, count in sorted(
            gpcrdb_status_counts.items()
        ):
            summary_lines.append(
                f"  {status or '<blank>'}: {count}"
            )
    else:
        summary_lines.append(
            "  No candidates were checked."
        )

    summary_lines.append("")
    summary_lines.append(
        "Complex-level target classes:"
    )

    for target_class in CLASS_ORDER:
        summary_lines.append(
            f"  {target_class}: "
            f"{class_counts.get(target_class, 0)}"
        )

    summary_lines.extend(
        [
            "",
            (
                "Complexes flagged for manual review: "
                f"{len(manual_review)}"
            ),
            (
                "Elapsed time: "
                f"{elapsed / 60.0:.2f} minutes"
            ),
            "",
            f"UniProt output: {UNIPROT_OUTPUT}",
            f"GPCRdb output: {GPCRDB_OUTPUT}",
            f"Combined output: {COMBINED_OUTPUT}",
            (
                "Complex count table: "
                f"{COMPLEX_COUNTS_OUTPUT}"
            ),
            (
                "Unique-target count table: "
                f"{UNIQUE_TARGET_COUNTS_OUTPUT}"
            ),
            (
                "Enrichment tests: "
                f"{ENRICHMENT_OUTPUT}"
            ),
            (
                "Small-soluble analysis: "
                f"{SMALL_SOLUBLE_OUTPUT}"
            ),
            (
                "Manual-review table: "
                f"{MANUAL_REVIEW_OUTPUT}"
            ),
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

    if args.limit_uniprot is not None:
        print(
            "WARNING: --limit-uniprot was used. "
            "The generated class statistics are incomplete "
            "and must not be used in the manuscript."
        )


if __name__ == "__main__":
    main()
