"""Finding ontology and MRI sequence definitions.

The twelve findings mirror the abnormality set of an RSNA-style knee MRI
reading task: ligaments, menisci, cartilage, bone, joint space and tendon.
Keeping them in one module guarantees that data preparation, training,
inference and submission writing always agree on label order.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sequence:
    """An MRI sequence acquired for every study."""

    key: str
    name: str
    plane: str
    weighting: str


@dataclass(frozen=True)
class Finding:
    """One clinically important abnormality that the model predicts."""

    key: str
    name: str
    group: str
    sequences: tuple[str, ...]
    description: str


SEQUENCES: tuple[Sequence, ...] = (
    Sequence("sag_pd_fs", "Sagittal PD fat-sat", "sagittal", "PD FS"),
    Sequence("cor_pd_fs", "Coronal PD fat-sat", "coronal", "PD FS"),
    Sequence("ax_t2_fs", "Axial T2 fat-sat", "axial", "T2 FS"),
)

FINDINGS: tuple[Finding, ...] = (
    Finding(
        "acl_tear",
        "ACL tear",
        "ligament",
        ("sag_pd_fs",),
        "Discontinuity or abnormal hyperintensity of the anterior cruciate ligament.",
    ),
    Finding(
        "mcl_injury",
        "MCL injury",
        "ligament",
        ("cor_pd_fs",),
        "Sprain or tear of the medial collateral ligament with periligamentous oedema.",
    ),
    Finding(
        "lcl_injury",
        "LCL injury",
        "ligament",
        ("cor_pd_fs",),
        "Sprain or tear of the lateral collateral ligament complex.",
    ),
    Finding(
        "medial_meniscus_tear",
        "Medial meniscus tear",
        "meniscus",
        ("sag_pd_fs", "cor_pd_fs"),
        "Linear signal reaching an articular surface of the medial meniscus.",
    ),
    Finding(
        "lateral_meniscus_tear",
        "Lateral meniscus tear",
        "meniscus",
        ("sag_pd_fs", "cor_pd_fs"),
        "Linear signal reaching an articular surface of the lateral meniscus.",
    ),
    Finding(
        "cartilage_defect",
        "Cartilage defect",
        "cartilage",
        ("sag_pd_fs", "cor_pd_fs"),
        "Focal chondral fissuring, thinning or full-thickness cartilage loss.",
    ),
    Finding(
        "bone_marrow_edema",
        "Bone marrow oedema",
        "bone",
        ("sag_pd_fs", "ax_t2_fs"),
        "Ill-defined marrow hyperintensity on fluid-sensitive sequences.",
    ),
    Finding(
        "fracture",
        "Fracture",
        "bone",
        ("sag_pd_fs", "ax_t2_fs"),
        "Cortical break or impaction line, usually with adjacent marrow oedema.",
    ),
    Finding(
        "joint_effusion",
        "Joint effusion",
        "joint",
        ("ax_t2_fs", "sag_pd_fs"),
        "Distension of the suprapatellar bursa by fluid.",
    ),
    Finding(
        "bakers_cyst",
        "Baker's cyst",
        "joint",
        ("ax_t2_fs", "sag_pd_fs"),
        "Fluid collection in the posteromedial popliteal fossa.",
    ),
    Finding(
        "patellar_tendinopathy",
        "Patellar tendinopathy",
        "tendon",
        ("sag_pd_fs",),
        "Thickening and intrasubstance hyperintensity of the patellar tendon.",
    ),
    Finding(
        "osteoarthritis",
        "Osteoarthritis",
        "degenerative",
        ("sag_pd_fs", "cor_pd_fs"),
        "Composite degenerative change: cartilage loss, osteophytes, effusion.",
    ),
)

LABELS: tuple[str, ...] = tuple(f.key for f in FINDINGS)
NUM_LABELS: int = len(LABELS)
LABEL_INDEX: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

SEQUENCE_KEYS: tuple[str, ...] = tuple(s.key for s in SEQUENCES)
SEQUENCE_INDEX: dict[str, int] = {key: i for i, key in enumerate(SEQUENCE_KEYS)}
NUM_SEQUENCES: int = len(SEQUENCE_KEYS)

FINDING_BY_KEY: dict[str, Finding] = {f.key: f for f in FINDINGS}

#: Groups used when reporting metrics, so a report reads like a radiology summary.
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(f.group for f in FINDINGS))


def display_name(label: str) -> str:
    """Human readable name for a label key, falling back to the key itself."""
    finding = FINDING_BY_KEY.get(label)
    return finding.name if finding else label


def validate_labels(labels: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Check that ``labels`` covers exactly the expected finding set."""
    missing = [label for label in LABELS if label not in labels]
    unknown = [label for label in labels if label not in LABEL_INDEX]
    if missing or unknown:
        raise ValueError(f"label mismatch: missing={missing} unknown={unknown}")
    return tuple(labels)
