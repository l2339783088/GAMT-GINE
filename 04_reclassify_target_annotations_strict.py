#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
04_reclassify_target_annotations_strict.py

对03步已经下载完成的RCSB/UniProt/GPCRdb注释进行离线严格重分类。

为什么需要这一步
----------------
03步初版分类器把UniProt完整注释文本和GO关联词也用于类别判定，
容易把“与GPCR/离子通道/核受体发生作用的蛋白”误判成这些靶点本身。
本脚本不再联网，也不重新查询UniProt。它只使用更直接的证据：

1. PDB实际接触链的RCSB描述和RCSB EC号；
2. UniProt蛋白名称、家族、关键词和EC号；
3. GPCRdb中“受体家族”记录；
4. UniProt跨膜区仅作为膜蛋白辅助证据。

脚本明确不使用：
- UniProt完整Annotation_Text；
- GO中“binding/regulator”等间接关系词；
- GPCRdb中的G蛋白（100_*）和arrestin（200_*）记录作为GPCR证据；
- 所有EC 2.7.*一律视为激酶的粗糙规则。

默认输入
--------
processed_data/target_class_analysis/
├── 03_combined_target_annotations.csv
└── 03_gpcrdb_checks.csv

默认输出
--------
processed_data/target_class_analysis/
├── 04_combined_target_annotations_strict.csv
├── 04_target_class_counts_complex_strict.csv
├── 04_target_class_counts_unique_uniprot_strict.csv
├── 04_class_enrichment_tests_strict.csv
├── 04_small_soluble_analysis_strict.csv
├── 04_reclassification_changes.csv
├── 04_manual_review_strict.csv
└── 04_strict_target_class_summary.txt

运行
----
python .\04_reclassify_target_annotations_strict.py
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu


PROJECT_ROOT = Path(__file__).resolve().parent

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
)

COMBINED_INPUT = (
    ANALYSIS_DIR
    / "03_combined_target_annotations.csv"
)

GPCRDB_INPUT = (
    ANALYSIS_DIR
    / "03_gpcrdb_checks.csv"
)

STRICT_COMBINED_OUTPUT = (
    ANALYSIS_DIR
    / "04_combined_target_annotations_strict.csv"
)

COMPLEX_COUNTS_OUTPUT = (
    ANALYSIS_DIR
    / "04_target_class_counts_complex_strict.csv"
)

UNIQUE_COUNTS_OUTPUT = (
    ANALYSIS_DIR
    / "04_target_class_counts_unique_uniprot_strict.csv"
)

ENRICHMENT_OUTPUT = (
    ANALYSIS_DIR
    / "04_class_enrichment_tests_strict.csv"
)

SMALL_SOLUBLE_OUTPUT = (
    ANALYSIS_DIR
    / "04_small_soluble_analysis_strict.csv"
)

CHANGES_OUTPUT = (
    ANALYSIS_DIR
    / "04_reclassification_changes.csv"
)

MANUAL_REVIEW_OUTPUT = (
    ANALYSIS_DIR
    / "04_manual_review_strict.csv"
)

SUMMARY_OUTPUT = (
    ANALYSIS_DIR
    / "04_strict_target_class_summary.txt"
)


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


# ---------------------------------------------------------------------------
# High-specificity patterns
# ---------------------------------------------------------------------------

GPCR_PATTERNS = [
    r"\bg[\s-]*protein[\s-]*coupled receptor\b",
    r"\bgpcr\b",
    r"\brhodopsin(?:\b|[- ]like)",
    r"\b7[- ]transmembrane receptor\b",
    r"\bseven[- ]transmembrane receptor\b",
    r"\badhesion g protein[- ]coupled receptor\b",
    r"\bolfactory receptor\b",
    r"\btaste receptor type [12]\b",
    r"\bfrizzled(?: family)? receptor\b",
    r"\bsmoothened homolog\b",
    r"\bmuscarinic acetylcholine receptor\b",
    r"\badrenergic receptor\b",
    r"\bdopamine receptor\b",
    r"\bserotonin receptor\b",
    r"\b5-hydroxytryptamine receptor\b",
    r"\bopioid receptor\b",
    r"\bchemokine receptor\b",
    r"\bpurinergic receptor p2y\b",
    r"\bmetabotropic glutamate receptor\b",
    r"\badenosine receptor\b",
    r"\bangiotensin ii receptor\b",
    r"\bcannabinoid receptor\b",
    r"\bprostaglandin .* receptor\b",
    r"\borexin receptor\b",
    r"\bendothelin receptor\b",
    r"\bneurotensin receptor\b",
    r"\bmelatonin receptor\b",
    r"\bfree fatty acid receptor\b",
    r"\bcalcitonin receptor[- ]like receptor\b",
    r"\bglucagon[- ]like peptide 1 receptor\b",
    r"\bcorticotropin[- ]releasing .* receptor\b",
    r"\bsphingosine 1[- ]phosphate receptor\b",
    r"\bprotease[- ]activated receptor\b",
]

GPCR_NONRECEPTOR_PATTERNS = [
    r"\bg[\s-]*protein[\s-]*coupled receptor kinase\b",
    r"\bgpcr kinase\b",
    r"\brhodopsin kinase\b",
    r"\brhodopsin[- ]sensitive .*phosphodiesterase\b",
    r"\barrestin\b",
    r"\bg protein subunit\b",
    r"\bguanine nucleotide[- ]binding protein\b",
    r"\breceptor activity[- ]modifying protein\b",
    r"\bgpcr[- ]interacting\b",
    r"\breceptor[- ]interacting protein\b",
    r"\breceptor[- ]binding protein\b",
]

ION_CHANNEL_PATTERNS = [
    r"\bion channel\b",
    r"\bpotassium channel\b",
    r"\bsodium channel\b",
    r"\bcalcium channel\b",
    r"\bchloride channel\b",
    r"\bproton channel\b",
    r"\bvoltage[- ]gated .*channel\b",
    r"\bligand[- ]gated .*channel\b",
    r"\btransient receptor potential\b",
    r"\bcyclic nucleotide[- ]gated channel\b",
    r"\bmechanosensitive channel\b",
    r"\bryanodine receptor\b",
    r"\binositol 1,4,5[- ]trisphosphate receptor\b",
    r"\bnicotinic acetylcholine receptor\b",
    r"\bgabaa? receptor .*subunit\b",
    r"\bglycine receptor .*subunit\b",
    r"\bglutamate receptor .*subunit\b",
]

ION_CHANNEL_NONCHANNEL_PATTERNS = [
    r"\bchannel regulator\b",
    r"\bchannel inhibitor\b",
    r"\bchannel blocker\b",
    r"\bchannel[- ]binding\b",
    r"\btoxin\b",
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
    r"\bvitamin d3? receptor\b",
    r"\bperoxisome proliferator[- ]activated receptor\b",
    r"\bfarnesoid x receptor\b",
    r"\bliver x receptor\b",
    r"\borphan nuclear receptor\b",
]

NUCLEAR_RECEPTOR_NONRECEPTOR_PATTERNS = [
    r"\bnuclear receptor coactivator\b",
    r"\bnuclear receptor corepressor\b",
    r"\bnuclear receptor[- ]interacting protein\b",
    r"\bsteroid receptor coactivator\b",
    r"\bsteroid receptor corepressor\b",
]

PROTEASE_PATTERNS = [
    r"\bprotease\b",
    r"\bproteinase\b",
    r"\bpeptidase\b",
    r"\bendopeptidase\b",
    r"\bexopeptidase\b",
    r"\bmetalloprotease\b",
    r"\bmetallopeptidase\b",
    r"\bthrombin\b",
    r"\btrypsin\b",
    r"\bchymotrypsin\b",
    r"\bcathepsin\b",
    r"\bcaspase\b",
    r"\brenin\b",
    r"\bplasmin\b",
    r"\bpepsin\b",
    r"\bthermolysin\b",
    r"\belastase\b",
    r"\bsubtilisin\b",
    r"\bpapain\b",
]

PROTEASE_INHIBITOR_PATTERNS = [
    r"\bprotease inhibitor\b",
    r"\bproteinase inhibitor\b",
    r"\bpeptidase inhibitor\b",
]

OTHER_ENZYME_PATTERNS = [
    r"\bdehydrogenase\b",
    r"\breductase\b",
    r"\boxidase\b",
    r"\boxygenase\b",
    r"\btransferase\b",
    r"\bhydrolase\b",
    r"\bisomerase\b",
    r"\bligase\b",
    r"\bsynthetase\b",
    r"\bsynthase\b",
    r"\bphosphatase\b",
    r"\bpolymerase\b",
    r"\btranscriptase\b",
    r"\bnuclease\b",
    r"\besterase\b",
    r"\blipase\b",
    r"\bphosphodiesterase\b",
    r"\bcyclase\b",
    r"\bdeaminase\b",
    r"\bdecarboxylase\b",
    r"\bcarboxylase\b",
    r"\batpase\b",
]

OTHER_MEMBRANE_PATTERNS = [
    r"\btransporter\b",
    r"\bpump\b",
    r"\bporin\b",
    r"\bpermease\b",
    r"\bmembrane protein\b",
    r"\bmembrane subunit\b",
    r"\bphotosystem\b",
    r"\breaction center\b",
    r"\bcytochrome c oxidase\b",
    r"\batp synthase\b",
    r"\bhemagglutinin\b",
    r"\benvelope glycoprotein\b",
    r"\bcell[- ]surface receptor\b",
]

MEMBRANE_FALSE_POSITIVE_PATTERNS = [
    r"\bimmunoglobulin\b",
    r"\bantibody\b",
    r"\bfab\b",
    r"\bfc fragment\b",
    r"\bperipheral membrane protein\b",
]

# EC 2.7.7.* includes polymerases/reverse transcriptases and must not be
# automatically interpreted as a kinase.
KINASE_EC_PREFIXES = (
    "2.7.1.",
    "2.7.3.",
    "2.7.4.",
    "2.7.10.",
    "2.7.11.",
    "2.7.12.",
    "2.7.13.",
    "2.7.99.",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def normalize_text(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    return str(value).strip()


def lower_text(value: object) -> str:
    return normalize_text(value).lower()


def parse_bool(value: object) -> bool:
    return lower_text(value) in {
        "true",
        "1",
        "yes",
        "y",
    }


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


def contains_pattern(
    text: str,
    patterns: Sequence[str],
) -> bool:
    return any(
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )
        for pattern in patterns
    )


def split_ec_numbers(value: object) -> List[str]:
    text = normalize_text(value)

    if not text:
        return []

    candidates = re.split(
        r"[|,;\s]+",
        text,
    )

    return [
        candidate
        for candidate in candidates
        if re.match(
            r"^\d+(?:\.(?:\d+|-)){1,3}$",
            candidate,
        )
    ]


def bh_adjust(
    p_values: Sequence[float],
) -> List[float]:
    values = np.asarray(
        p_values,
        dtype=float,
    )
    count = len(values)

    if count == 0:
        return []

    order = np.argsort(values)
    adjusted = np.empty(
        count,
        dtype=float,
    )
    running_minimum = 1.0

    for reverse_index in range(
        count - 1,
        -1,
        -1,
    ):
        original_index = order[
            reverse_index
        ]
        rank = reverse_index + 1

        adjusted_value = (
            values[original_index]
            * count
            / rank
        )
        running_minimum = min(
            running_minimum,
            adjusted_value,
        )
        adjusted[original_index] = min(
            running_minimum,
            1.0,
        )

    return adjusted.tolist()


def cliffs_delta_from_u(
    u_statistic: float,
    first_n: int,
    second_n: int,
) -> float:
    if first_n == 0 or second_n == 0:
        return float("nan")

    return (
        2.0
        * u_statistic
        / (first_n * second_n)
        - 1.0
    )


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


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def read_inputs() -> Tuple[
    pd.DataFrame,
    Dict[str, Dict[str, str]],
]:
    if not COMBINED_INPUT.exists():
        raise FileNotFoundError(
            f"Missing input: {COMBINED_INPUT}"
        )

    if not GPCRDB_INPUT.exists():
        raise FileNotFoundError(
            f"Missing input: {GPCRDB_INPUT}"
        )

    combined = pd.read_csv(
        COMBINED_INPUT,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    gpcrdb = pd.read_csv(
        GPCRDB_INPUT,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        "PDB_ID",
        "Structure_Filter_Group",
        "PDB_Descriptions",
        "EC_Numbers",
        "Selected_UniProt_ID",
        "Selected_Protein_Name",
        "UniProt_EC_Numbers",
        "UniProt_Protein_Family",
        "UniProt_Keywords",
        "Transmembrane_Count",
        "PDB_Construct_Length",
        "UniProt_Sequence_Length",
        "Target_Class",
    }

    missing = required_columns - set(
        combined.columns
    )

    if missing:
        raise RuntimeError(
            "03_combined_target_annotations.csv "
            "is missing columns: "
            + ", ".join(sorted(missing))
        )

    combined["PDB_ID"] = (
        combined["PDB_ID"]
        .str.strip()
        .str.lower()
    )

    if combined["PDB_ID"].duplicated().any():
        raise RuntimeError(
            "Duplicate PDB IDs were found."
        )

    gpcr_lookup: Dict[
        str,
        Dict[str, str],
    ] = {}

    for _, row in gpcrdb.iterrows():
        accession = normalize_text(
            row.get("UniProt_ID")
        )

        if accession:
            gpcr_lookup[accession] = (
                row.to_dict()
            )

    return combined, gpcr_lookup


# ---------------------------------------------------------------------------
# Strict classification
# ---------------------------------------------------------------------------

def gpcrdb_is_receptor(
    record: Optional[Dict[str, str]],
) -> bool:
    if not record:
        return False

    if (
        record.get("GPCRdb_Status")
        != "CONFIRMED"
    ):
        return False

    family = normalize_text(
        record.get("GPCRdb_Family")
    )
    prefix = (
        family.split("_", 1)[0]
        if family
        else ""
    )

    # GPCRdb also contains signalling proteins:
    # 100_* = G proteins; 200_* = arrestins.
    return prefix not in {
        "",
        "100",
        "200",
    }


def direct_gpcr_evidence(
    pdb_text: str,
    protein_name: str,
    family_text: str,
    keyword_text: str,
) -> bool:
    primary_text = " ".join(
        [
            pdb_text,
            protein_name,
            family_text,
        ]
    )

    if contains_pattern(
        primary_text,
        GPCR_NONRECEPTOR_PATTERNS,
    ):
        return False

    if contains_pattern(
        primary_text,
        GPCR_PATTERNS,
    ):
        return True

    # UniProt keyword is useful only when the protein itself is named
    # as a receptor. This prevents GPCR kinases, G proteins and
    # receptor-binding proteins from being classified as GPCRs.
    return (
        "g protein-coupled receptor"
        in keyword_text
        and "receptor" in protein_name
        and not contains_pattern(
            protein_name,
            GPCR_NONRECEPTOR_PATTERNS,
        )
    )


def direct_ion_channel_evidence(
    primary_text: str,
) -> bool:
    if contains_pattern(
        primary_text,
        ION_CHANNEL_NONCHANNEL_PATTERNS,
    ):
        return False

    return contains_pattern(
        primary_text,
        ION_CHANNEL_PATTERNS,
    )


def direct_kinase_name(
    text: str,
) -> bool:
    if not re.search(
        r"\bkinase\b",
        text,
        flags=re.IGNORECASE,
    ):
        return False

    return not re.search(
        (
            r"\bkinase "
            r"(?:inhibitor|binding|regulatory|"
            r"anchoring|interacting)\b"
        ),
        text,
        flags=re.IGNORECASE,
    )


def classify_record(
    row: pd.Series,
    gpcr_lookup: Dict[
        str,
        Dict[str, str],
    ],
) -> Dict[str, object]:
    pdb_text = lower_text(
        row.get("PDB_Descriptions")
    )
    protein_name = lower_text(
        row.get("Selected_Protein_Name")
    )
    family_text = lower_text(
        row.get("UniProt_Protein_Family")
    )
    keyword_text = lower_text(
        row.get("UniProt_Keywords")
    )

    primary_text = " ".join(
        [
            pdb_text,
            protein_name,
            family_text,
        ]
    )

    rcsb_ec = split_ec_numbers(
        row.get("EC_Numbers")
    )
    uniprot_ec = split_ec_numbers(
        row.get("UniProt_EC_Numbers")
    )

    accession = normalize_text(
        row.get("Selected_UniProt_ID")
    )
    gpcr_record = gpcr_lookup.get(
        accession
    )
    gpcrdb_receptor = gpcrdb_is_receptor(
        gpcr_record
    )

    tm_count = (
        safe_int(
            row.get("Transmembrane_Count")
        )
        or 0
    )

    pdb_construct_length = safe_int(
        row.get("PDB_Construct_Length")
    )
    uniprot_length = safe_int(
        row.get("UniProt_Sequence_Length")
    )

    if (
        pdb_construct_length is not None
        and uniprot_length is not None
        and uniprot_length > 0
    ):
        construct_coverage = (
            pdb_construct_length
            / uniprot_length
        )
    else:
        construct_coverage = None

    # Direct PDB/target-family evidence has priority over whole-UniProt
    # multi-domain annotations.
    if gpcrdb_receptor:
        target_class = "GPCR"
        evidence = (
            "GPCRdb receptor-family confirmation"
        )
        confidence = "HIGH"

    elif direct_gpcr_evidence(
        pdb_text,
        protein_name,
        family_text,
        keyword_text,
    ):
        target_class = "GPCR"
        evidence = (
            "Direct receptor name/family/keyword evidence"
        )
        confidence = "MEDIUM"

    elif direct_ion_channel_evidence(
        primary_text
    ):
        target_class = "Ion channel"
        evidence = (
            "Direct ion-channel name/family evidence"
        )
        confidence = "HIGH"

    elif (
        contains_pattern(
            primary_text,
            NUCLEAR_RECEPTOR_PATTERNS,
        )
        and not contains_pattern(
            primary_text,
            NUCLEAR_RECEPTOR_NONRECEPTOR_PATTERNS,
        )
    ):
        target_class = "Nuclear receptor"
        evidence = (
            "Direct nuclear-receptor name/family evidence"
        )
        confidence = "HIGH"

    elif (
        direct_kinase_name(pdb_text)
        or any(
            ec.startswith(
                KINASE_EC_PREFIXES
            )
            for ec in rcsb_ec
        )
        or (
            direct_kinase_name(
                protein_name
            )
            and any(
                ec.startswith(
                    KINASE_EC_PREFIXES
                )
                for ec in uniprot_ec
            )
        )
    ):
        target_class = "Kinase"
        evidence = (
            "PDB target-chain kinase description "
            "or kinase-compatible EC evidence"
        )
        confidence = "HIGH"

    elif (
        (
            contains_pattern(
                pdb_text,
                PROTEASE_PATTERNS,
            )
            and not contains_pattern(
                pdb_text,
                PROTEASE_INHIBITOR_PATTERNS,
            )
        )
        or any(
            ec.startswith("3.4.")
            for ec in rcsb_ec
        )
    ):
        target_class = "Protease"
        evidence = (
            "PDB target-chain protease description "
            "or RCSB EC 3.4 evidence"
        )
        confidence = "HIGH"

    else:
        pdb_other_enzyme = (
            contains_pattern(
                pdb_text,
                OTHER_ENZYME_PATTERNS,
            )
        )

        uniprot_protease = (
            contains_pattern(
                " ".join(
                    [
                        protein_name,
                        family_text,
                    ]
                ),
                PROTEASE_PATTERNS,
            )
            and not contains_pattern(
                " ".join(
                    [
                        protein_name,
                        family_text,
                    ]
                ),
                PROTEASE_INHIBITOR_PATTERNS,
            )
        ) or any(
            ec.startswith("3.4.")
            for ec in uniprot_ec
        )

        if (
            uniprot_protease
            and not pdb_other_enzyme
        ):
            target_class = "Protease"
            evidence = (
                "UniProt protease family/EC evidence "
                "without a conflicting PDB enzyme-domain description"
            )
            confidence = "MEDIUM"

        elif (
            bool(rcsb_ec)
            or pdb_other_enzyme
            or bool(uniprot_ec)
        ):
            target_class = "Other enzyme"
            evidence = (
                "RCSB/UniProt EC evidence or direct "
                "PDB enzyme description"
            )
            confidence = (
                "HIGH"
                if bool(rcsb_ec)
                or pdb_other_enzyme
                else "MEDIUM"
            )

        else:
            membrane_context = (
                tm_count > 0
                and contains_pattern(
                    primary_text,
                    OTHER_MEMBRANE_PATTERNS,
                )
                and not contains_pattern(
                    primary_text,
                    MEMBRANE_FALSE_POSITIVE_PATTERNS,
                )
            )

            if membrane_context:
                target_class = (
                    "Other membrane protein"
                )
                evidence = (
                    "UniProt transmembrane feature plus "
                    "direct membrane-target name evidence"
                )
                confidence = "HIGH"

            elif accession:
                target_class = (
                    "Other soluble protein"
                )
                evidence = (
                    "Mapped protein without direct "
                    "enzyme or membrane-target evidence"
                )
                confidence = "MEDIUM"

            elif normalize_text(
                row.get("PDB_Descriptions")
            ):
                target_class = (
                    "Other soluble protein"
                )
                evidence = (
                    "PDB chain description available "
                    "but no UniProt mapping"
                )
                confidence = "LOW"

            else:
                target_class = "Unclassified"
                evidence = (
                    "No sufficient target annotation"
                )
                confidence = "LOW"

    is_membrane_class = target_class in {
        "GPCR",
        "Ion channel",
        "Other membrane protein",
    }

    native_tm_flag = tm_count > 0

    small_soluble_flags = {}

    for threshold in [150, 200, 250]:
        small_soluble_flags[
            f"Strict_Is_Small_Soluble_{threshold}"
        ] = bool(
            not native_tm_flag
            and not is_membrane_class
            and pdb_construct_length
            is not None
            and pdb_construct_length
            <= threshold
        )

    review_reasons = []

    if not accession:
        review_reasons.append(
            "No UniProt mapping"
        )

    if confidence == "LOW":
        review_reasons.append(
            "Low classification confidence"
        )

    if (
        target_class == "GPCR"
        and not gpcrdb_receptor
    ):
        review_reasons.append(
            "GPCR classified without GPCRdb receptor confirmation"
        )

    if len(
        {
            ec.split(".", 1)[0]
            for ec in uniprot_ec
        }
    ) > 1 and not (
        contains_pattern(
            pdb_text,
            PROTEASE_PATTERNS,
        )
        or direct_kinase_name(
            pdb_text
        )
        or contains_pattern(
            pdb_text,
            OTHER_ENZYME_PATTERNS,
        )
    ):
        review_reasons.append(
            "Multi-function UniProt entry lacks a decisive PDB domain description"
        )

    if parse_bool(
        row.get(
            "Multiple_UniProt_Class_Conflict"
        )
    ):
        review_reasons.append(
            "Multiple mapped UniProt IDs"
        )

    return {
        "Strict_Target_Class": target_class,
        "Strict_Classification_Evidence": (
            evidence
        ),
        "Strict_Classification_Confidence": (
            confidence
        ),
        "Strict_GPCRdb_Receptor_Confirmed": (
            gpcrdb_receptor
        ),
        "Strict_Is_Membrane_Class": (
            is_membrane_class
        ),
        "Strict_Has_UniProt_Transmembrane_Feature": (
            native_tm_flag
        ),
        "Strict_PDB_Construct_Coverage": (
            construct_coverage
        ),
        **small_soluble_flags,
        "Strict_Manual_Review": bool(
            review_reasons
        ),
        "Strict_Manual_Review_Reasons": (
            "|".join(review_reasons)
        ),
    }


# ---------------------------------------------------------------------------
# Tables and statistics
# ---------------------------------------------------------------------------

def make_complex_count_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    retained = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    nmr = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    low_resolution = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )

    rows = []

    for target_class in CLASS_ORDER:
        class_mask = (
            dataframe["Strict_Target_Class"]
            == target_class
        )

        raw_n = int(class_mask.sum())
        retained_n = int(
            (class_mask & retained).sum()
        )
        nmr_n = int(
            (class_mask & nmr).sum()
        )
        low_resolution_n = int(
            (
                class_mask
                & low_resolution
            ).sum()
        )
        removed_n = (
            nmr_n + low_resolution_n
        )

        rows.append(
            {
                "Target_Class": target_class,
                "Raw_N": raw_n,
                "Retained_N": retained_n,
                "Removed_N": removed_n,
                "NMR_Removed_N": nmr_n,
                "Resolution_GT_3A_Removed_N": (
                    low_resolution_n
                ),
                "Retention_Rate": (
                    retained_n / raw_n
                    if raw_n > 0
                    else np.nan
                ),
                "Raw_Percent": (
                    raw_n / len(dataframe)
                    if len(dataframe) > 0
                    else np.nan
                ),
                "Retained_Percent": (
                    retained_n
                    / int(retained.sum())
                    if retained.sum() > 0
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def make_unique_target_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    subset = dataframe[
        dataframe[
            "Selected_UniProt_ID"
        ].str.strip()
        != ""
    ].copy()

    rows = []

    for target_class in CLASS_ORDER:
        class_subset = subset[
            subset["Strict_Target_Class"]
            == target_class
        ]

        raw_ids = set(
            class_subset[
                "Selected_UniProt_ID"
            ]
        )
        retained_ids = set(
            class_subset.loc[
                class_subset[
                    "Structure_Filter_Group"
                ]
                == "retained",
                "Selected_UniProt_ID",
            ]
        )
        nmr_ids = set(
            class_subset.loc[
                class_subset[
                    "Structure_Filter_Group"
                ]
                == "removed_nmr",
                "Selected_UniProt_ID",
            ]
        )
        low_resolution_ids = set(
            class_subset.loc[
                class_subset[
                    "Structure_Filter_Group"
                ]
                == "removed_resolution_gt_3A",
                "Selected_UniProt_ID",
            ]
        )

        rows.append(
            {
                "Target_Class": target_class,
                "Raw_Unique_UniProt_N": (
                    len(raw_ids)
                ),
                "Retained_Unique_UniProt_N": (
                    len(retained_ids)
                ),
                "Removed_Only_Unique_UniProt_N": (
                    len(
                        raw_ids
                        - retained_ids
                    )
                ),
                "Any_NMR_Removed_UniProt_N": (
                    len(nmr_ids)
                ),
                "Any_Resolution_GT_3A_Removed_UniProt_N": (
                    len(low_resolution_ids)
                ),
                "Unique_Target_Retention_Rate": (
                    len(retained_ids)
                    / len(raw_ids)
                    if raw_ids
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
    odds_ratio, p_value = fisher_exact(
        [
            [
                class_case,
                class_control,
            ],
            [
                nonclass_case,
                nonclass_control,
            ],
        ],
        alternative="two-sided",
    )

    return {
        "Target_Class": target_class,
        "Comparison": comparison,
        "Class_Case_N": class_case,
        "Class_Control_N": class_control,
        "Nonclass_Case_N": (
            nonclass_case
        ),
        "Nonclass_Control_N": (
            nonclass_control
        ),
        "Odds_Ratio": odds_ratio,
        "P_Value": p_value,
    }


def make_enrichment_tests(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    retained = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    removed = ~retained

    nmr = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    non_nmr = ~nmr

    low_resolution = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )

    rows = []

    for target_class in CLASS_ORDER:
        class_mask = (
            dataframe["Strict_Target_Class"]
            == target_class
        )
        nonclass_mask = ~class_mask

        rows.append(
            fisher_row(
                target_class,
                (
                    "Any structure-filter removal "
                    "vs retained"
                ),
                int(
                    (
                        class_mask
                        & removed
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & retained
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & removed
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & retained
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
                        & nmr
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & non_nmr
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & nmr
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & non_nmr
                    ).sum()
                ),
            )
        )

        rows.append(
            fisher_row(
                target_class,
                (
                    "Resolution >3.0 A vs "
                    "retained among non-NMR"
                ),
                int(
                    (
                        class_mask
                        & low_resolution
                    ).sum()
                ),
                int(
                    (
                        class_mask
                        & retained
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & low_resolution
                    ).sum()
                ),
                int(
                    (
                        nonclass_mask
                        & retained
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


def make_small_soluble_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    nmr = (
        dataframe["Structure_Filter_Group"]
        == "removed_nmr"
    )
    retained = (
        dataframe["Structure_Filter_Group"]
        == "retained"
    )
    low_resolution = (
        dataframe["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )

    rows = []

    for threshold in [150, 200, 250]:
        column = (
            f"Strict_Is_Small_Soluble_{threshold}"
        )
        flag = dataframe[column].map(
            parse_bool
        )

        nmr_small = int(
            (nmr & flag).sum()
        )
        nmr_other = int(
            (nmr & ~flag).sum()
        )
        non_nmr_small = int(
            (~nmr & flag).sum()
        )
        non_nmr_other = int(
            (~nmr & ~flag).sum()
        )

        odds_ratio, p_value = (
            fisher_exact(
                [
                    [
                        nmr_small,
                        nmr_other,
                    ],
                    [
                        non_nmr_small,
                        non_nmr_other,
                    ],
                ],
                alternative="two-sided",
            )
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
                        retained
                        & flag
                    ).sum()
                ),
                "NMR_Removed_N": (
                    nmr_small
                ),
                "Resolution_GT_3A_Removed_N": int(
                    (
                        low_resolution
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

    lengths = pd.to_numeric(
        dataframe["PDB_Construct_Length"],
        errors="coerce",
    )

    nmr_lengths = lengths[
        nmr
    ].dropna().to_numpy()

    retained_lengths = lengths[
        retained
    ].dropna().to_numpy()

    if (
        len(nmr_lengths) > 0
        and len(retained_lengths) > 0
    ):
        u_statistic, p_value = (
            mannwhitneyu(
                nmr_lengths,
                retained_lengths,
                alternative="two-sided",
            )
        )
        cliff_delta = (
            cliffs_delta_from_u(
                u_statistic,
                len(nmr_lengths),
                len(retained_lengths),
            )
        )
    else:
        u_statistic = np.nan
        p_value = np.nan
        cliff_delta = np.nan

    rows.append(
        {
            "Analysis": (
                "PDB construct length: "
                "NMR vs retained"
            ),
            "Threshold_AA": np.nan,
            "Raw_N": len(dataframe),
            "Retained_N": (
                len(retained_lengths)
            ),
            "NMR_Removed_N": (
                len(nmr_lengths)
            ),
            "Resolution_GT_3A_Removed_N": (
                np.nan
            ),
            "Odds_Ratio": np.nan,
            "P_Value": p_value,
            "Statistic": u_statistic,
            "Cliffs_Delta": (
                cliff_delta
            ),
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
                if len(
                    retained_lengths
                )
                else np.nan
            ),
        }
    )

    result = pd.DataFrame(rows)
    result["BH_Adjusted_P"] = (
        bh_adjust(
            result["P_Value"]
            .fillna(1.0)
            .to_numpy(
                dtype=float
            )
        )
    )

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    start_time = time.time()

    combined, gpcr_lookup = (
        read_inputs()
    )

    strict_rows = []

    for _, row in combined.iterrows():
        strict_rows.append(
            classify_record(
                row,
                gpcr_lookup,
            )
        )

    strict = pd.DataFrame(
        strict_rows
    )

    result = pd.concat(
        [
            combined.reset_index(
                drop=True
            ),
            strict.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    result[
        "Target_Class_Changed_By_Strict_Review"
    ] = (
        result["Target_Class"]
        != result["Strict_Target_Class"]
    )

    complex_counts = (
        make_complex_count_table(
            result
        )
    )
    unique_counts = (
        make_unique_target_table(
            result
        )
    )
    enrichment = (
        make_enrichment_tests(
            result
        )
    )
    small_soluble = (
        make_small_soluble_table(
            result
        )
    )

    changes = result[
        result[
            "Target_Class_Changed_By_Strict_Review"
        ].map(parse_bool)
    ].copy()

    manual_review = result[
        result[
            "Strict_Manual_Review"
        ].map(parse_bool)
    ].copy()

    write_dataframe(
        result,
        STRICT_COMBINED_OUTPUT,
    )
    write_dataframe(
        complex_counts,
        COMPLEX_COUNTS_OUTPUT,
    )
    write_dataframe(
        unique_counts,
        UNIQUE_COUNTS_OUTPUT,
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
        changes,
        CHANGES_OUTPUT,
    )
    write_dataframe(
        manual_review,
        MANUAL_REVIEW_OUTPUT,
    )

    class_counts = Counter(
        result["Strict_Target_Class"]
    )
    old_class_counts = Counter(
        result["Target_Class"]
    )

    elapsed = (
        time.time() - start_time
    )

    summary_lines = [
        "=" * 78,
        "Strict target-class reclassification summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"Input complexes: {len(result)}",
        (
            "Reclassified complexes: "
            f"{len(changes)}"
        ),
        (
            "Strict manual-review entries: "
            f"{len(manual_review)}"
        ),
        "",
        "Old class counts -> strict class counts:",
    ]

    for target_class in CLASS_ORDER:
        summary_lines.append(
            f"  {target_class}: "
            f"{old_class_counts.get(target_class, 0)} "
            f"-> {class_counts.get(target_class, 0)}"
        )

    summary_lines.extend(
        [
            "",
            (
                "Strict GPCRdb receptor-confirmed complexes: "
                f"{int(result['Strict_GPCRdb_Receptor_Confirmed'].map(parse_bool).sum())}"
            ),
            (
                "Entries with UniProt transmembrane features: "
                f"{int(result['Strict_Has_UniProt_Transmembrane_Feature'].map(parse_bool).sum())}"
            ),
            (
                "Elapsed time: "
                f"{elapsed / 60.0:.2f} minutes"
            ),
            "",
            f"Combined strict output: {STRICT_COMBINED_OUTPUT}",
            f"Complex counts: {COMPLEX_COUNTS_OUTPUT}",
            f"Unique target counts: {UNIQUE_COUNTS_OUTPUT}",
            f"Enrichment tests: {ENRICHMENT_OUTPUT}",
            f"Small-soluble analysis: {SMALL_SOLUBLE_OUTPUT}",
            f"Changed classifications: {CHANGES_OUTPUT}",
            f"Strict manual review: {MANUAL_REVIEW_OUTPUT}",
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

    print(summary_text)


if __name__ == "__main__":
    main()
