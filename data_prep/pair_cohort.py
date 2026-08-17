import re
from pathlib import Path

import pandas as pd

# Paths are resolved against the project root, so this runs from any directory.
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "adni_new.csv"
PAIRS_OUT = ROOT / "cohort_pairs.csv"
IDS_OUT = ROOT / "download_image_ids.csv"

# --- required columns guard: refuse to run on an incomplete export ------------
REQUIRED = ["Subject ID", "Study Date", "Image ID", "Description"]
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip().strip('"') for c in df.columns]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise SystemExit(f"Export is missing required columns: {missing} — re-export from IDA.")

# --- classify each series -----------------------------------------------------
T1_RE   = re.compile(r"mp[\s\-_]?rage", re.IGNORECASE)                 # MPRAGE / MP-RAGE / ...
FMRI_RE = re.compile(r"fmri|fcmri|resting\s*state", re.IGNORECASE)     # rsfMRI / fcMRI

def classify(d: str) -> str:
    d = str(d)
    if T1_RE.search(d):   return "T1"
    if FMRI_RE.search(d): return "fMRI"
    return "other"

df["mod_class"] = df["Description"].apply(classify)
df["Study Date"] = pd.to_datetime(df["Study Date"], errors="coerce")

t1   = df[df.mod_class == "T1"].copy()
fmri = df[df.mod_class == "fMRI"].copy()

# --- pick ONE series per (subject, date), preferring non-repeat/non-rescan ----
def pick_one(g: pd.DataFrame) -> pd.Series:
    is_repeat = g["Description"].str.contains("repeat|rescan|re-scan", case=False, na=False)
    g = g.assign(_rep=is_repeat).sort_values(["_rep", "Image ID"])  # non-repeat first, then lowest Image ID
    return g.iloc[0]

t1_pick   = t1.groupby(["Subject ID", "Study Date"], as_index=False).apply(pick_one, include_groups=False)
fmri_pick = fmri.groupby(["Subject ID", "Study Date"], as_index=False).apply(pick_one, include_groups=False)

# --- same-session join, then one session (earliest = baseline) per subject ----
pairs = t1_pick.merge(
    fmri_pick, on=["Subject ID", "Study Date"], suffixes=("_T1", "_fMRI")
)
pairs = pairs.sort_values(["Subject ID", "Study Date"]).groupby("Subject ID", as_index=False).first()

out = pairs[[
    "Subject ID", "Research Group_T1", "Study Date",
    "Image ID_T1", "Description_T1", "Image ID_fMRI", "Description_fMRI",
]].rename(columns={
    "Research Group_T1": "Research Group",
    "Image ID_T1": "T1_Image_ID", "Description_T1": "T1_Description",
    "Image ID_fMRI": "fMRI_Image_ID", "Description_fMRI": "fMRI_Description",
})
out.to_csv(PAIRS_OUT, index=False)

# flat Image ID list to select in IDA (T1 + fMRI together)
ids = pd.concat([out["T1_Image_ID"], out["fMRI_Image_ID"]]).astype(int).sort_values().unique()
pd.Series(ids, name="Image ID").to_csv(IDS_OUT, index=False)

# --- report -------------------------------------------------------------------
print(f"Subjects paired: {len(out)}")
print(f"Image IDs to download: {len(ids)}  (should be ~2x subjects: 1 T1 + 1 fMRI each)")
print("\n--- cohort by Research Group ---")
print(out["Research Group"].value_counts().to_string())
print(f"\nWrote {PAIRS_OUT} and {IDS_OUT}")
