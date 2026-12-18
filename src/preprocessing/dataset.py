from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocessing.features import FEATURES, build_features
from src.modeling.models import participant_folds


def load(folder):
    folder = Path(folder)
    t = pd.read_csv(folder / "trials.csv")
    required = {
        "subject_id",
        "trial_id",
        "site",
        "visualization",
        "rt",
        "correctness",
        "temporal_anchor",
        "image",
        "question",
        "encoding",
        "difficulty",
    }
    if not required.issubset(t):
        raise ValueError(f"Missing trial columns: {sorted(required - set(t))}")
    if t.duplicated(["subject_id", "trial_id"]).any():
        raise ValueError("Duplicate trials")
    t["trial_key"] = t.subject_id + "::" + t.trial_id.astype(str)
    t["valid_rt"] = t.get("valid_rt", True) & t.rt.notna() & t.rt.gt(0) & t.rt.le(10)
    t["has_rt"] = t.valid_rt
    t["valid_correctness"] = t.get("valid_correctness", True) & t.correctness.isin(
        [0, 1]
    )
    t["labeled"] = t.valid_correctness
    t["incorrect"] = 1 - t.correctness
    t["inc"] = t.incorrect.where(t.labeled, 0.0)
    t["incorrect_all"] = t.inc
    t["logrt"] = np.log(t.rt.where(t.has_rt, 1.0))
    t["item"] = t.site + "|" + t.image + "|" + t.question
    t = t.merge(
        participant_folds(t, 5, 42)[["subject_id", "outer_fold"]],
        on="subject_id",
        validate="many_to_one",
    )
    m = t.rename(columns={"rt": "rt_analysis"}).assign(timing_valid=True)
    f = pd.read_parquet(folder / "fixations.parquet")
    x = build_features(m, f)
    metadata = pd.get_dummies(
        t[["visualization", "difficulty", "encoding"]].astype("category"),
        drop_first=True,
        dtype=float,
    )
    metadata.columns = ["meta__" + c for c in metadata]
    t = pd.concat([t, metadata], axis=1)
    meta_cols = list(metadata.columns)
    frames = {}
    for h, z in x.groupby("horizon", sort=True):
        z = z[z.eligible & z.correctness.isin([0, 1])].copy()
        z = z[["trial_key", *FEATURES]].merge(t, on="trial_key", validate="one_to_one")
        z["target"] = z.correctness.astype(int)
        frames[h] = z
    t = t.sort_values(["subject_id", "temporal_anchor", "trial_id"]).reset_index(
        drop=True
    )
    t["chron_index"] = t.groupby("subject_id").cumcount()
    t["N"] = t.labeled.groupby(t.subject_id).cumsum() - t.labeled.astype(int)
    if t.duplicated(["subject_id", "item"]).any():
        raise ValueError(
            "Repeated participant-item pairs require grouped leave-participant-out item estimation"
        )
    return (t, frames, meta_cols)
