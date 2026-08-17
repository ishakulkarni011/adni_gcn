import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_COHORT = os.path.join(HERE, "cohort_pairs.csv")
DEFAULT_CONFIG = os.path.join(HERE, "dcm2bids_config.json")


def participant_label(subject_id: str) -> str:
    return subject_id.replace("_", "")


def image_dirname(image_id: str) -> str:
    image_id = str(image_id).strip()
    return image_id if image_id.startswith("I") else f"I{image_id}"


def find_image_dir(adni_root: str, subject_id: str, image_id: str):
    pattern = os.path.join(adni_root, subject_id, "**", image_dirname(image_id))
    hits = [d for d in glob.glob(pattern, recursive=True) if os.path.isdir(d)]
    return hits[0] if hits else None
