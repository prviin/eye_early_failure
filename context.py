import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

H = (1, 2, 3, 4, 5, 7)
KAPPA = 10
CFG = {"fusion_C_grid": [0.001, 0.01, 0.1, 1, 10, 100]}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-06, 1 - 1e-06)
    return np.log(p / (1 - p))


def shrink(k, n, p0, kappa=KAPPA):
    return (k + kappa * p0) / (n + kappa)


def _prior_cumsum(x, subj):
    x = pd.Series(np.asarray(x, float))
    return (x.groupby(subj).cumsum() - x).to_numpy()


def fold_features(t, k):
    is_tr = (t.outer_fold != k).to_numpy()
    subj = t.subject_id.to_numpy()
    (lab, rtok, inc) = (t.labeled.to_numpy(), t.has_rt.to_numpy(), t.inc.to_numpy())
    (rt, logrt) = (t.rt.to_numpy(), t.logrt.to_numpy())
    own = is_tr.astype(float)
    g = pd.DataFrame(
        dict(
            item=t.item,
            w=(rtok & is_tr).astype(float),
            x=np.where(rtok & is_tr, logrt, 0.0),
        )
    )
    S = g.groupby("item").x.transform("sum").to_numpy() - own * g.x.to_numpy()
    n = g.groupby("item").w.transform("sum").to_numpy() - own * g.w.to_numpy()
    glob = logrt[rtok & is_tr].mean()
    item_mlog = np.where(n > 0, S / np.maximum(n, 1), glob)
    resid = np.where(rtok, logrt - item_mlog, 0.0)
    n_prev = _prior_cumsum(rtok, subj)
    user_resid = np.where(
        n_prev > 0, _prior_cumsum(resid, subj) / np.maximum(n_prev, 1), 0.0
    )
    out = []
    for h in H:
        run = rtok & (rt > h)
        trl = lab & run & is_tr
        p_h = inc[trl].mean()
        s_h = run[rtok & is_tr].mean()
        d = pd.DataFrame(
            dict(
                item=t.item,
                e=(trl * inc).astype(float),
                nl=trl.astype(float),
                sv=(run & is_tr).astype(float),
                nr=(rtok & is_tr).astype(float),
            )
        )
        tot = (
            d.groupby("item")[["e", "nl", "sv", "nr"]].transform("sum").to_numpy()
            - own[:, None] * d[["e", "nl", "sv", "nr"]].to_numpy()
        )
        item_err = shrink(tot[:, 0], tot[:, 1], p_h)
        item_surv = shrink(tot[:, 2], tot[:, 3], s_h)
        user_surv = shrink(_prior_cumsum(run, subj), n_prev, s_h)
        ulab = lab & run
        user_haz = shrink(
            _prior_cumsum(ulab * inc, subj), _prior_cumsum(ulab, subj), p_h
        )
        out.append(
            pd.DataFrame(
                dict(
                    outer_fold=k,
                    horizon=h,
                    trial_key=t.trial_key.to_numpy(),
                    lg_item_err=logit(item_err),
                    lg_item_surv=logit(item_surv),
                    lg_user_surv=logit(user_surv),
                    user_resid=user_resid,
                    lg_user_haz=logit(user_haz),
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


def select_C(X, y, groups):
    best = None
    folds = list(GroupKFold(n_splits=5).split(X, groups=groups))
    for C in CFG["fusion_C_grid"]:
        oof = np.zeros(len(y))
        for a, b in folds:
            oof[b] = fit(X[a], y[a], C).predict_proba(X[b])[:, 1]
        ll = log_loss(y, oof)
        if best is None or ll < best[1] - 1e-12:
            best = (C, ll, oof)
    return best


def history_features(t, p1, kappa, p0):
    d = t[["subject_id", "chron_index", "trial_key", "labeled", "incorrect_all"]].merge(
        p1, on="trial_key", how="left"
    )
    d = d.sort_values(["subject_id", "chron_index"])
    g = d.groupby("subject_id")
    lab = d.labeled.astype(float)
    d["N"] = g.labeled.cumsum() - lab
    d["O"] = (d.incorrect_all * lab).groupby(
        d.subject_id
    ).cumsum() - d.incorrect_all * lab
    has = d.p1.notna() & d.labeled
    d["NE"] = has.astype(float).groupby(d.subject_id).cumsum() - has
    d["OE"] = (d.incorrect_all * has).groupby(
        d.subject_id
    ).cumsum() - d.incorrect_all * has
    d["E"] = (d.p1.fillna(0) * has).groupby(d.subject_id).cumsum() - d.p1.fillna(
        0
    ) * has
    return d


def offset(hist, kappa, p0):
    (a, b) = (kappa * p0, kappa * (1 - p0))
    return logit((hist.OE + a) / (hist.NE + a + b)) - logit(
        (hist.E + a) / (hist.NE + a + b)
    )


FUSIONS = {
    "R1G": ["lg_meta", "lg_gaze"],
    "R2G": ["lg_hm", "lg_gaze"],
    "R3": ["lg_hm", "lg_item_err", "lg_item_surv"],
    "R3G": ["lg_hm", "lg_item_err", "lg_item_surv", "lg_gaze"],
    "R4": [
        "lg_hm",
        "lg_item_err",
        "lg_item_surv",
        "lg_user_surv",
        "user_resid",
        "lg_user_haz",
    ],
    "R4G": [
        "lg_hm",
        "lg_item_err",
        "lg_item_surv",
        "lg_user_surv",
        "user_resid",
        "lg_user_haz",
        "lg_gaze",
    ],
}
