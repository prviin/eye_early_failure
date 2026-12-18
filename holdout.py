import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from features import FEATURES
from context import logit, shrink, _prior_cumsum as prior_sum

H = (1, 2, 3, 4, 5)
K_MIN = 10
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]
CFG = {
    "seed": 2027,
    "gaze_model": {
        "params": {
            "n_estimators": 300,
            "max_depth": 8,
            "max_features": 1.0,
            "min_samples_leaf": 5,
        }
    },
    "metadata_model": {"C": 1.0},
}
HIST = ["lg_user_err", "lg_user_haz", "lg_user_surv"]
ITEM = ["lg_item_err", "lg_item_surv"]
FUSIONS = {
    "unseen": {"C": ["lg_M"] + HIST, "CG": ["lg_M"] + HIST + ["lg_G"]},
    "seen": {
        "C": ["lg_M"] + HIST,
        "CG": ["lg_M"] + HIST + ["lg_G"],
        "CI": ["lg_M"] + HIST + ITEM,
        "CIG": ["lg_M"] + HIST + ITEM + ["lg_G"],
    },
}


def user_features(t, train_mask):
    (subj, lab, inc) = (t.subject_id.to_numpy(), t.labeled.to_numpy(), t.inc.to_numpy())
    (rtok, rt) = (t.has_rt.to_numpy(), t.rt.to_numpy())
    p_all = inc[lab & train_mask].mean()
    n_lab = prior_sum(lab, subj)
    err = logit(shrink(prior_sum(lab * inc, subj), n_lab, p_all))
    out = {}
    for h in H:
        run = rtok & (rt > h)
        p_h = inc[lab & run & train_mask].mean()
        s_h = run[rtok & train_mask].mean()
        ulab = lab & run
        out[h] = pd.DataFrame(
            dict(
                trial_key=t.trial_key.to_numpy(),
                lg_user_err=err,
                lg_user_haz=logit(
                    shrink(prior_sum(ulab * inc, subj), prior_sum(ulab, subj), p_h)
                ),
                lg_user_surv=logit(
                    shrink(prior_sum(run, subj), prior_sum(rtok, subj), s_h)
                ),
            )
        )
    return out


def item_features(t, train_mask, h):
    (lab, rtok, inc, rt) = (
        t.labeled.to_numpy(),
        t.has_rt.to_numpy(),
        t.inc.to_numpy(),
        t.rt.to_numpy(),
    )
    run = rtok & (rt > h)
    own = train_mask.astype(float)
    trl = lab & run & train_mask
    (p_h, s_h) = (inc[trl].mean(), run[rtok & train_mask].mean())
    d = pd.DataFrame(
        dict(
            item=t.item,
            e=(trl * inc).astype(float),
            nl=trl.astype(float),
            sv=(run & train_mask).astype(float),
            nr=(rtok & train_mask).astype(float),
        )
    )
    tot = (
        d.groupby("item")[["e", "nl", "sv", "nr"]].transform("sum").to_numpy()
        - own[:, None] * d[["e", "nl", "sv", "nr"]].to_numpy()
    )
    return pd.DataFrame(
        dict(
            trial_key=t.trial_key.to_numpy(),
            lg_item_err=logit(shrink(tot[:, 0], tot[:, 1], p_h)),
            lg_item_surv=logit(shrink(tot[:, 2], tot[:, 3], s_h)),
        )
    )


def gaze_model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(**CFG["gaze_model"]["params"], n_jobs=1, random_state=0),
    )


def fit_gm(tr, meta_cols):
    g = gaze_model().fit(tr[FEATURES].to_numpy(), tr.incorrect.to_numpy())
    m = LogisticRegression(C=CFG["metadata_model"]["C"], max_iter=2000).fit(
        tr[meta_cols].to_numpy(), tr.incorrect.to_numpy()
    )
    return (g, m)


def score_gm(models, d, meta_cols):
    (g, m) = models
    return (
        g.predict_proba(d[FEATURES].to_numpy())[:, 1],
        m.predict_proba(d[meta_cols].to_numpy())[:, 1],
    )


def select_fusion(X, y, groups):
    best = None
    sp = list(GroupKFold(n_splits=5).split(X, groups=groups))
    for c in C_GRID:
        oof = np.zeros(len(y))
        for a, b in sp:
            oof[b] = (
                LogisticRegression(C=c, max_iter=2000)
                .fit(X[a], y[a])
                .predict_proba(X[b])[:, 1]
            )
        ll = log_loss(y, oof)
        if best is None or ll < best[1] - 1e-12:
            best = (c, ll, oof)
    return best


def run_cell(a, b, t, frames, monitored, meta_cols):
    c_seen = b - 1 if b > 1 else 5
    tm = ((t.pfold != a) & (t.image_fold != b)).to_numpy()
    uf = user_features(t, tm)
    pgrp = {s: i % 5 for (i, s) in enumerate(sorted(t[tm].subject_id.unique()))}
    rng = np.random.default_rng(CFG["seed"] + 10 * a + b)
    ims = sorted(t[tm].image.unique())
    igrp = dict(zip(ims, rng.permutation(len(ims)) % 5))
    (rows, coefs) = ([], [])
    for h in H:
        z = frames[h]
        z = z.merge(uf[h], on="trial_key").merge(
            item_features(t, tm, h), on="trial_key"
        )
        tr = z[(z.pfold != a) & (z.image_fold != b)].reset_index(drop=True)
        te = {
            "unseen": z[(z.pfold == a) & (z.image_fold == b)],
            "seen": z[(z.pfold == a) & (z.image_fold == c_seen)],
        }
        full = fit_gm(tr, meta_cols)
        (pg_, pm_) = ({}, {})
        for cond, d in te.items():
            (pg_[cond], pm_[cond]) = score_gm(full, d, meta_cols)
        pj = tr.subject_id.map(pgrp).to_numpy()
        ij = tr.image.map(igrp).to_numpy()
        oof = {
            "seen": (np.full(len(tr), np.nan), np.full(len(tr), np.nan)),
            "unseen": (np.full(len(tr), np.nan), np.full(len(tr), np.nan)),
        }
        for j in range(5):
            for cond, (val, fit_rows) in {
                "seen": (pj == j, pj != j),
                "unseen": ((pj == j) & (ij == j), (pj != j) & (ij != j)),
            }.items():
                mdl = fit_gm(tr[fit_rows], meta_cols)
                (g, m) = score_gm(mdl, tr[val], meta_cols)
                (oof[cond][0][val], oof[cond][1][val]) = (g, m)
        p_e = tr.incorrect.mean()
        for cond, fus in FUSIONS.items():
            ok = np.isfinite(oof[cond][0])
            trc = tr[ok].assign(
                lg_G=logit(oof[cond][0][ok]), lg_M=logit(oof[cond][1][ok])
            )
            tec = te[cond].assign(lg_G=logit(pg_[cond]), lg_M=logit(pm_[cond]))
            if cond == "unseen":
                assert not set(tec.image) & set(tr.image)
            keep_tr = trc.trial_key.isin(monitored) & trc.N.ge(K_MIN)
            base_cols = dict(condition=cond, cell_a=a, cell_b=b, horizon=h)
            out_te = tec[["trial_key", "subject_id", "incorrect", "rt", "N"]].assign(
                split="test", **base_cols
            )
            out_tr = trc.loc[
                keep_tr, ["trial_key", "subject_id", "incorrect", "rt", "N"]
            ].assign(split="train", **base_cols)
            arms_te = {"G": pg_[cond], "M": pm_[cond], "E": np.full(len(tec), p_e)}
            arms_tr = {
                "G": oof[cond][0][ok][keep_tr.to_numpy()],
                "M": oof[cond][1][ok][keep_tr.to_numpy()],
                "E": np.full(int(keep_tr.sum()), p_e),
            }
            for name, fs in fus.items():
                (Xtr, y) = (trc[fs].to_numpy(), trc.incorrect.to_numpy())
                (cc, ll, f_oof) = select_fusion(Xtr, y, trc.subject_id.to_numpy())
                fm = LogisticRegression(C=cc, max_iter=2000).fit(Xtr, y)
                coefs.append(
                    dict(
                        condition=cond,
                        arm=name,
                        cell_a=a,
                        cell_b=b,
                        horizon=h,
                        C=cc,
                        inner_logloss=ll,
                        n_fit=len(y),
                        intercept=fm.intercept_[0],
                        **{f"b_{f}": v for (f, v) in zip(fs, fm.coef_[0])},
                    )
                )
                arms_te[name] = fm.predict_proba(tec[fs].to_numpy())[:, 1]
                arms_tr[name] = f_oof[keep_tr.to_numpy()]
            for name in arms_te:
                rows.append(out_te.assign(arm=name, p=arms_te[name]))
                rows.append(out_tr.assign(arm=name, p=arms_tr[name]))
    return (pd.concat(rows, ignore_index=True), pd.DataFrame(coefs))
