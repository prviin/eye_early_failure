import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from features import FEATURES as F
from holdout import gaze_model


def variant(z, tr_mask, kind, order):
    X = z[F].to_numpy(float)
    if kind == "raw":
        return X
    trX = X[tr_mask]
    if kind == "site":
        out = X.copy()
        for s in z.site.unique():
            (m, mt) = ((z.site == s).to_numpy(), (z.site == s).to_numpy() & tr_mask)
            (mu, sd) = (np.nanmean(X[mt], 0), np.nanstd(X[mt], 0) + 1e-09)
            out[m] = (X[m] - mu) / sd
        return out
    (gmean, gsd) = (np.nanmean(trX, 0), np.nanstd(trX, 0) + 1e-09)
    df = pd.DataFrame(X, columns=F).assign(
        image=z.image.to_numpy(), subj=z.subject_id.to_numpy(), tr=tr_mask
    )
    T = df[df.tr]
    s_img = T.groupby("image")[F].sum(min_count=1)
    n_img = T.groupby("image")[F].count()
    s_iu = T.groupby(["image", "subj"])[F].sum(min_count=1)
    n_iu = T.groupby(["image", "subj"])[F].count()
    S = s_img.reindex(df.image).to_numpy()
    N = n_img.reindex(df.image).to_numpy()
    own = pd.MultiIndex.from_arrays([df.image, df.subj])
    S = (
        np.nan_to_num(S)
        - np.nan_to_num(s_iu.reindex(own).to_numpy()) * df.tr.to_numpy()[:, None]
    )
    N = (
        np.nan_to_num(N)
        - np.nan_to_num(n_iu.reindex(own).to_numpy()) * df.tr.to_numpy()[:, None]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        img_mean = np.where(N > 0, S / np.maximum(N, 1), gmean)
    rel = X - img_mean
    rdf = pd.DataFrame(rel, columns=F).assign(subj=z.subject_id.to_numpy(), o=order)
    rdf = rdf.sort_values(["subj", "o"])
    g = rdf.groupby("subj")[F]
    cnt = g.cumcount().to_numpy()[:, None]
    m_prev = g.transform(lambda c: c.shift().expanding().mean()).to_numpy()
    s_prev = g.transform(lambda c: c.shift().expanding().std()).to_numpy()
    rs = rdf[F].to_numpy()
    m_prev = np.where(np.isfinite(m_prev), m_prev, 0.0)
    s_use = np.where((cnt >= 5) & np.isfinite(s_prev) & (s_prev > 0), s_prev, gsd)
    out_sorted = (rs - m_prev) / s_use
    out = np.empty_like(out_sorted)
    out[rdf.index.to_numpy()] = out_sorted
    return out


def fit_scores(X, y, tr, te, groups):
    p_tr = np.zeros(tr.sum())
    (Xtr, ytr, gtr) = (X[tr], y[tr], groups[tr])
    for a, b in GroupKFold(n_splits=5).split(Xtr, groups=gtr):
        p_tr[b] = gaze_model().fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
    p_te = gaze_model().fit(Xtr, ytr).predict_proba(X[te])[:, 1]
    return (p_tr, p_te)


def lg(p):
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return np.log(p / (1 - p))


def evaluate(t, frames, scores, h=3):
    z = frames[h]
    pos = pd.Series(np.arange(len(t)), index=t.trial_key)
    results = []
    for kind in ["raw", "relative"]:
        for fold in range(1, 6):
            tr = z.outer_fold.ne(fold).to_numpy()
            te = ~tr
            X = variant(z, tr, kind, z.trial_key.map(pos).to_numpy())
            (ptr, pte) = fit_scores(
                X, z.incorrect.to_numpy(), tr, te, z.subject_id.to_numpy()
            )
            for base in ["R2", "R3"]:
                saved = scores[
                    (scores.horizon == h)
                    & (scores.outer_fold == fold)
                    & (scores.arm == base)
                ]
                saved = saved.copy()
                saved["p"] += 1e-09 * saved.trial_key.map(
                    lambda k: (
                        int(hashlib.sha256(k.encode()).hexdigest()[:13], 16) / 16**13
                    )
                )
                dtr = (
                    z.loc[tr, ["trial_key", "subject_id", "incorrect"]]
                    .assign(pg=ptr)
                    .merge(
                        saved[saved.split == "train"][["trial_key", "p", "N"]],
                        on="trial_key",
                        validate="one_to_one",
                    )
                )
                dte = (
                    z.loc[te, ["trial_key", "subject_id", "incorrect"]]
                    .assign(pg=pte)
                    .merge(
                        saved[saved.split == "test"][["trial_key", "p", "N"]],
                        on="trial_key",
                        validate="one_to_one",
                    )
                )
                dtr = dtr[dtr.N.ge(10)]
                dte = dte[dte.N.ge(10)]
                xa = np.c_[lg(dtr.p), lg(dtr.pg)]
                xb = np.c_[lg(dte.p), lg(dte.pg)]
                for name, width in [(base, 1), (base + "G", 2)]:
                    model = LogisticRegression(C=1.0, max_iter=2000).fit(
                        xa[:, :width], dtr.incorrect
                    )
                    results.append(
                        dte[["trial_key", "subject_id", "incorrect"]].assign(
                            variant=kind,
                            arm=name,
                            p=model.predict_proba(xb[:, :width])[:, 1],
                        )
                    )
    return pd.concat(results, ignore_index=True)
