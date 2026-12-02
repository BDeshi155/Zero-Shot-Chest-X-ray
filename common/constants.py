"""Fixed protocol constants (class lists, prompt templates, blacklists, proxy folds).

Everything here is decided BEFORE training and must not be tuned on test data.
"""

# ----------------------------------------------------------------------------------------------
# Classes (CXR-LT 2024).  Order of ALL_CLASSES is re-verified against labels.csv at runtime.
# ----------------------------------------------------------------------------------------------
UNSEEN_CLASSES = ["Hilum", "Scoliosis", "Cardiomyopathy", "Bulla", "Osteopenia"]

SEEN_CLASSES = [
    "Adenopathy", "Atelectasis", "Azygos Lobe", "Calcification of the Aorta", "Cardiomegaly",
    "Clavicle Fracture", "Consolidation", "Edema", "Emphysema", "Enlarged Cardiomediastinum",
    "Fibrosis", "Fissure", "Fracture", "Granuloma", "Hernia", "Hydropneumothorax", "Infarction",
    "Infiltration", "Kyphosis", "Lobar Atelectasis", "Lung Lesion", "Lung Opacity", "Mass", "Nodule",
    "Normal", "Pleural Effusion", "Pleural Other", "Pleural Thickening", "Pneumomediastinum",
    "Pneumonia", "Pneumoperitoneum", "Pneumothorax", "Pulmonary Embolism", "Pulmonary Hypertension",
    "Rib Fracture", "Round(ed) Atelectasis", "Subcutaneous Emphysema", "Support Devices",
    "Tortuous Aorta", "Tuberculosis",
]
assert len(SEEN_CLASSES) == 40 and len(UNSEEN_CLASSES) == 5
assert not set(SEEN_CLASSES) & set(UNSEEN_CLASSES)

ALL_CLASSES_SET = set(SEEN_CLASSES) | set(UNSEEN_CLASSES)

META_COLUMNS = ["dicom_id", "subject_id", "study_id", "ViewPosition",
                "ViewCodeSequence_CodeMeaning", "fpath"]

# ----------------------------------------------------------------------------------------------
# R1 blacklists (lower-case, matched as SUBSTRINGS -> stricter than word match)
# ----------------------------------------------------------------------------------------------
BLACKLIST_V1 = ["hilum", "hilar", "scoliosis", "cardiomyopathy", "bulla", "bullae", "bullous",
                "osteopenia", "osteopenic"]
# v1.5 (free-text reports) extended list, kept here so both versions share one source of truth
BLACKLIST_EXTENDED = BLACKLIST_V1 + ["hila", "perihilar", "scoliotic", "curvature of the spine",
                                     "cardiomyopathic", "demineralization", "demineralized",
                                     "bone density"]

# ----------------------------------------------------------------------------------------------
# Prompt text (Section 3)
# ----------------------------------------------------------------------------------------------
CLASS_TEXT_SPECIAL = {
    "Round(ed) Atelectasis": "rounded atelectasis",
    "Pleural Other": "other pleural abnormality",
    "Calcification of the Aorta": "calcification of the aorta",
    "Enlarged Cardiomediastinum": "enlarged cardiomediastinum",
    "Support Devices": "support devices",
    "Hilum": "hilar enlargement",          # main run; ablation 6 uses "hilum"
}


def class_text(name: str, hilum_text: str = "hilar enlargement") -> str:
    if name == "Hilum":
        return hilum_text
    return CLASS_TEXT_SPECIAL.get(name, name.lower())


# (positive, negative) template pairs, K = 6
TEMPLATE_PAIRS = [
    ("{} is present.", "{} is absent."),
    ("There is {}.", "There is no {}."),
    ("Findings consistent with {}.", "No findings consistent with {}."),
    ("Evidence of {}.", "No evidence of {}."),
    ("{} is seen.", "{} is not seen."),
    ("Chest radiograph shows {}.", "Chest radiograph shows no {}."),
]
NORMAL_PAIRS = [
    ("normal chest radiograph", "abnormal chest radiograph"),
    ("no acute cardiopulmonary abnormality", "acute cardiopulmonary abnormality is present"),
    ("the chest radiograph is normal", "the chest radiograph is abnormal"),
    ("unremarkable chest radiograph", "chest radiograph shows abnormal findings"),
    ("no radiographic abnormality", "radiographic abnormality is present"),
    ("the lungs and heart are normal", "the lungs or heart are abnormal"),
]
N_TEMPLATES = len(TEMPLATE_PAIRS)
assert len(NORMAL_PAIRS) == N_TEMPLATES

# ----------------------------------------------------------------------------------------------
# Proxy-unseen folds (Section 7)
# ----------------------------------------------------------------------------------------------
# Word-clean folds: no hidden class shares a whole content word with any of the 35 that stay.
# (The shipped folds hid "Atelectasis" while "Lobar/Round(ed) Atelectasis" stayed in training,
#  "Fracture" while "Rib/Clavicle Fracture" stayed, etc. -> proxy H was optimistic, so every
#  hyperparameter selected on it was biased. The real unseen 5 have no such overlap.)
# Residual SUBWORD overlap only ("cardio" <- Cardiomediastinum, "pneumo" <- Pneumothorax).
# Frontal-train prevalence vs the real unseen set {26.5, 2.9, 0.36, 0.21, 0.13} %:
#   P1  Edema 14.4 | Nodule 2.9 | Granuloma 1.15 | Kyphosis 0.30 | Infarction 0.28
#   P2  Cardiomegaly 28.9 | Consolidation 5.9 | Tuberculosis 0.80 | Fibrosis 0.45 | Pneumoperitoneum 0.20
PROXY_FOLDS = {
    "P1": ["Edema", "Nodule", "Granuloma", "Kyphosis", "Infarction"],
    "P2": ["Cardiomegaly", "Consolidation", "Tuberculosis", "Fibrosis", "Pneumoperitoneum"],
}
# v6: words that name a proxy-hidden class (or a direct synonym). Used to scrub the REPORT CAPTIONS of a
# proxy run exactly the way the real unseen five are scrubbed (whole sentence dropped). Prefix matching,
# case-insensitive. Stricter is safer: a dropped sentence costs a little signal, a kept one leaks the class.
PROXY_LEXICON = {
    "Edema": r"\bo?edema|\bedematous|\bcongesti",
    "Nodule": r"\bnodul",
    "Granuloma": r"\bgranulom",
    "Kyphosis": r"\bkyphos|\bkyphotic",
    "Infarction": r"\binfarct",
    "Cardiomegaly": r"\bcardiomegal|\benlarged (?:heart|cardiac)|\bcardiac enlargement|"
                    r"\bheart (?:size )?(?:is |appears )?(?:\w+ )?enlarged|\benlargement of the (?:heart|cardiac)",
    "Consolidation": r"\bconsolidat",
    "Tuberculosis": r"\btubercul|\btb\b",
    "Fibrosis": r"\bfibros|\bfibrotic",
    "Pneumoperitoneum": r"\bpneumoperitone|\bfree (?:intraperitoneal |intra-abdominal |subdiaphragmatic )?air\b",
}
NON_DISEASE = ("Normal", "Support Devices")     # left out of the class-contrastive reference set


def proxy_hidden_regex(fold):
    """Compiled regex matching any proxy-hidden class word of `fold` (None for the main run)."""
    import re as _re
    if not fold:
        return None
    return _re.compile("|".join(f"(?:{PROXY_LEXICON[c]})" for c in PROXY_FOLDS[fold]), _re.I)


PROXY_FOLDS_LEGACY = {      # the originals, kept so the change is reproducible/citable
    "P1": ["Atelectasis", "Rib Fracture", "Emphysema", "Kyphosis", "Pneumomediastinum"],
    "P2": ["Pleural Effusion", "Nodule", "Fracture", "Pneumoperitoneum", "Azygos Lobe"],
}
for _f, _cls in PROXY_FOLDS.items():
    assert len(_cls) == 5 and set(_cls) <= set(SEEN_CLASSES), _f

# ----------------------------------------------------------------------------------------------
# Numbers quoted by CXR-CML (as reported, different split -> never a direct claim)
# ----------------------------------------------------------------------------------------------
REPORTED_ROWS = [
    {"method": "CheXzero (as reported in CXR-CML)", "total_auc": 0.644, "base_auc": 0.647, "rare_auc": 0.631},
    {"method": "CXR-CML (as reported)", "total_auc": 0.715, "base_auc": 0.711, "rare_auc": 0.720},
]

for _f, _cls in PROXY_FOLDS.items():
    assert set(_cls) <= set(PROXY_LEXICON), f"proxy fold {_f}: lexicon missing for {set(_cls) - set(PROXY_LEXICON)}"
