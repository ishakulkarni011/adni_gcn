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

# Split the export into the two modalities we need to pair.
t1   = df[df.mod_class == "T1"].copy()
fmri = df[df.mod_class == "fMRI"].copy()

# --- pick ONE series per (subject, date), preferring non-repeat/non-rescan ----
def pick_one(g: pd.DataFrame) -> pd.Series:
    is_repeat = g["Description"].str.contains("repeat|rescan|re-scan", case=False, na=False)
    g = g.assign(_rep=is_repeat).sort_values(["_rep", "Image ID"])  # non-repeat first, then lowest Image ID
    return g.iloc[0]

# Collapse to one T1 and one fMRI series per session.
t1_pick   = t1.groupby(["Subject ID", "Study Date"], as_index=False).apply(pick_one, include_groups=False)
fmri_pick = fmri.groupby(["Subject ID", "Study Date"], as_index=False).apply(pick_one, include_groups=False)

# --- same-session join, then one session (earliest = baseline) per subject ----
pairs = t1_pick.merge(
    fmri_pick, on=["Subject ID", "Study Date"], suffixes=("_T1", "_fMRI")
)
pairs = pairs.sort_values(["Subject ID", "Study Date"]).groupby("Subject ID", as_index=False).first()

# Keep only the columns the BIDS conversion and label scripts read.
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

# --- screening counts, for the CONSORT figure ---------------------------------
# Figure 3.1 needs the exclusions ABOVE the paired cohort, which nothing used to
# record. Written to its own file so re-running this script overwrites rather
# than appends; analysis/plot_cohort_flow.py reads it.
REPO = Path(__file__).resolve().parents[1]
SCREEN_OUT = REPO / "results" / "SCREENING_COUNTS.txt"

subj_all  = set(df["Subject ID"])
subj_t1   = set(t1["Subject ID"])
subj_fmri = set(fmri["Subject ID"])
subj_both = subj_t1 & subj_fmri

SCREEN_OUT.parent.mkdir(exist_ok=True)
SCREEN_OUT.write_text(
    "Screening counts from data_prep/pair_cohort.py (inputs to Figure 3.1).\n"
    f"series rows in export                    : {len(df)}\n"
    f"unique subjects in export                : {len(subj_all)}\n"
    f"subjects with >=1 qualifying T1          : {len(subj_t1)}\n"
    f"subjects with >=1 qualifying rs-fMRI     : {len(subj_fmri)}\n"
    f"subjects with both modalities            : {len(subj_both)}\n"
    f"subjects paired (same-session, baseline) : {len(out)}\n"
)

# --- report -------------------------------------------------------------------
print(f"Screened: {len(df)} series over {len(subj_all)} subjects")
print(f"  with both modalities: {len(subj_both)}  "
      f"(lacking one or both: {len(subj_all) - len(subj_both)})")
print(f"  of those, never same session: {len(subj_both) - len(out)}")
print(f"Subjects paired: {len(out)}")
print(f"Image IDs to download: {len(ids)}  (should be ~2x subjects: 1 T1 + 1 fMRI each)")
print("\n--- cohort by Research Group ---")
print(out["Research Group"].value_counts().to_string())
print(f"\nWrote {PAIRS_OUT} and {IDS_OUT}")
