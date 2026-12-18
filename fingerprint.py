import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from features import FEATURES

B = 2000
SEED = 42


def model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=4, random_state=2027
        ),
    )


def run_h(t, frame, meta_cols, h):
    z = frame.rename(columns={"outer_fold": "pfold"})
    sets = {"G": FEATURES, "M": meta_cols, "GM": FEATURES + meta_cols}
    rows = []
    for (site, vis), s in z.groupby(["site", "visualization"]):
        n_img = s.image.nunique()
        for f in sorted(s.pfold.unique()):
            (tr, te) = (s[s.pfold != f], s[s.pfold == f])
            maj = tr.image.value_counts().idxmax()
            out = pd.DataFrame(
                dict(
                    trial_key=te.trial_key.to_numpy(),
                    subject_id=te.subject_id.to_numpy(),
                    horizon=h,
                    stratum=f"{site}|{vis}",
                    n_img=n_img,
                    chance=1 / n_img,
                    majority=(te.image == maj).astype(float).to_numpy(),
                )
            )
            for k, cols in sets.items():
                m = model().fit(tr[cols].to_numpy(), tr.image.to_numpy())
                P = m.predict_proba(te[cols].to_numpy())
                cls = m.classes_
                y = te.image.to_numpy()
                ranked = cls[np.argsort(-P, axis=1, kind="stable")]
                out[f"top1_{k}"] = (ranked[:, 0] == y).astype(float)
                out[f"top5_{k}"] = (
                    (ranked[:, :5] == y[:, None]).any(axis=1).astype(float)
                )
            rows.append(out)
        print(h, site, vis, n_img, "images", flush=True)
    return pd.concat(rows, ignore_index=True)


def boot(d, cols):
    rng = np.random.default_rng(SEED)
    subj = d.subject_id.unique()
    g = d.groupby("subject_id")[cols].agg(["sum", "count"])
    S = np.stack([g[c, "sum"].reindex(subj).to_numpy() for c in cols], 1)
    N = g[cols[0], "count"].reindex(subj).to_numpy()
    reps = np.empty((B, len(cols)))
    for b in range(B):
        i = rng.integers(0, len(subj), len(subj))
        reps[b] = S[i].sum(0) / N[i].sum()
    return reps
