import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

N_REP = 2000
SEED = 42


def weights(n_part, n_rep=N_REP, seed=SEED):
    rng = np.random.default_rng(seed)
    W = np.stack(
        [
            np.bincount(rng.integers(0, n_part, n_part), minlength=n_part)
            for _ in range(n_rep)
        ]
    )
    return np.vstack([np.ones(n_part), W]).astype(float)


def ci(a):
    a = a[1:]
    a = a[np.isfinite(a)]
    return (
        (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)
    )


def _grouped(y, s, pid, P):
    (u, g) = np.unique(s, return_inverse=True)
    (Mp, Mn) = (np.zeros((P, len(u))), np.zeros((P, len(u))))
    np.add.at(Mp, (pid[y == 1], g[y == 1]), 1)
    np.add.at(Mn, (pid[y == 0], g[y == 0]), 1)
    return (Mp, Mn)


def auc_ap(y, s, pid, W):
    (Mp, Mn) = _grouped(y, s, pid, W.shape[1])
    (Pg, Ng) = (W @ Mp, W @ Mn)
    cumN = np.cumsum(Ng, 1) - Ng
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (Pg * (cumN + 0.5 * Ng)).sum(1) / (Pg.sum(1) * Ng.sum(1))
        (Pd, Ad) = (Pg[:, ::-1], (Pg + Ng)[:, ::-1])
        cumulative = np.cumsum(Ad, 1)
        precision = np.divide(
            np.cumsum(Pd, 1),
            cumulative,
            out=np.zeros_like(cumulative),
            where=cumulative > 0,
        )
        ap = (Pd * precision).sum(1) / Pg.sum(1)
    return (auc, ap)


def disc_reps(y, s, pid, W):
    P = W.shape[1]
    (auc, ap) = auc_ap(y, s, pid, W)
    n_p = np.bincount(pid, minlength=P).astype(float)
    brier = W @ np.bincount(pid, weights=(s - y) ** 2, minlength=P) / (W @ n_p)
    (A, pairs) = (np.zeros(P), np.zeros(P))
    for p in range(P):
        m = pid == p
        npos = y[m].sum()
        nneg = m.sum() - npos
        if npos and nneg:
            (A[p], pairs[p]) = (roc_auc_score(y[m], s[m]), npos * nneg)
    with np.errstate(invalid="ignore", divide="ignore"):
        within = W @ (A * pairs) / (W @ pairs)
        mean_s = np.bincount(pid, weights=s, minlength=P) / n_p
        err = np.bincount(pid, weights=y, minlength=P) / n_p
        (between, _) = auc_ap(y, mean_s[pid], pid, W)
        w = W
        (mx, my) = (w @ mean_s / w.sum(1), w @ err / w.sum(1))
        cov = (w * (mean_s[None] - mx[:, None]) * (err[None] - my[:, None])).sum(1)
        r = cov / np.sqrt(
            (w * (mean_s[None] - mx[:, None]) ** 2).sum(1)
            * (w * (err[None] - my[:, None]) ** 2).sum(1)
        )
    return dict(
        roc_auc=auc,
        pr_auc=ap,
        brier=brier,
        within_auc=within,
        between_auc=between,
        between_r=r,
    )


def contributions(y, p, subject):
    rows = []
    for person in np.unique(subject):
        ix = np.flatnonzero(subject == person)
        a = y[ix].astype(bool)
        (n1, n0) = (a.sum(), (~a).sum())
        concordant = rankdata(p[ix])[a].sum() - n1 * (n1 + 1) / 2
        rows.append((person, float(concordant), int(n1 * n0)))
    return pd.DataFrame(rows, columns=["subject_id", "concordant", "pairs"])


def first_crossing_policy(scores: pd.DataFrame, threshold: float):
    S = scores.to_numpy(float)
    hs = np.asarray(scores.columns, float)
    above = np.isfinite(S) & (S > threshold)
    first = np.where(above.any(1), hs[np.argmax(above, 1)], np.nan)
    return pd.Series(first, index=scores.index)


def warning_metrics(warn_time, y, rt):
    w = np.isfinite(warn_time)
    y = np.asarray(y).astype(bool)
    left = np.asarray(rt) - np.nan_to_num(warn_time)
    return dict(
        alert_rate=w.mean(),
        precision=(w & y).sum() / max(w.sum(), 1),
        recall=(w & y).sum() / max(y.sum(), 1),
        mean_time_left=left[w].mean() if w.any() else np.nan,
        failures_warned_2s=(w & y & (left >= 2)).sum() / max(y.sum(), 1),
    )


def compare(d, arms=None):
    arms = sorted(d.arm.unique()) if arms is None else arms
    w = (
        d.pivot(
            index=["trial_key", "subject_id", "incorrect"], columns="arm", values="p"
        )
        .reindex(columns=arms)
        .dropna()
        .reset_index()
    )
    if w.empty:
        raise ValueError("No common scored trials")
    subjects = np.sort(w.subject_id.unique())
    pid = np.searchsorted(subjects, w.subject_id)
    boot = weights(len(subjects))
    values = {
        a: disc_reps(w.incorrect.to_numpy(), w[a].to_numpy(), pid, boot) for a in arms
    }
    rows = []
    for arm, result in values.items():
        for metric in ["within_auc", "roc_auc"]:
            (lo, hi) = ci(result[metric])
            rows.append(
                dict(
                    arm=arm,
                    metric=metric,
                    estimate=result[metric][0],
                    ci_low=lo,
                    ci_high=hi,
                    n_trials=len(w),
                )
            )
    for baseline in arms:
        gaze = baseline + "G"
        if gaze in values:
            for metric in ["within_auc", "roc_auc"]:
                delta = values[gaze][metric] - values[baseline][metric]
                (lo, hi) = ci(delta)
                rows.append(
                    dict(
                        arm=gaze + " - " + baseline,
                        metric=metric,
                        estimate=delta[0],
                        ci_low=lo,
                        ci_high=hi,
                        n_trials=len(w),
                    )
                )
    return pd.DataFrame(rows)


def policy_scores(d):
    u = d.trial_key.map(
        lambda k: int(hashlib.sha256(k.encode()).hexdigest()[:13], 16) / 16**13
    )
    return d.assign(p=d.p + 1e-09 * u)


def horizon_contrasts(scores, horizons=(3, 5, 7)):
    arms = [r + suffix for r in ["R0", "R1", "R2", "R3", "R4"] for suffix in ["", "G"]]
    d = scores[
        (scores.split == "test") & scores.N.ge(10) & scores.horizon.isin(horizons)
    ]
    common = (
        d.pivot(
            index=["trial_key", "subject_id", "incorrect"],
            columns=["horizon", "arm"],
            values="p",
        )
        .reindex(columns=pd.MultiIndex.from_product([horizons, arms]))
        .dropna()
        .sort_index()
    )
    if common.empty:
        raise ValueError("No common trials across sensitivity horizons")
    subject = common.index.get_level_values("subject_id").to_numpy()
    y = common.index.get_level_values("incorrect").to_numpy()
    boot = weights(len(np.unique(subject)))
    gains = {}
    for h in horizons:
        values = {}
        for arm in arms:
            con = contributions(y, common[h, arm].to_numpy(), subject)
            with np.errstate(invalid="ignore", divide="ignore"):
                values[arm] = (
                    boot @ con.concordant.to_numpy() / (boot @ con.pairs.to_numpy())
                )
        for rung in ["R0", "R1", "R2", "R3", "R4"]:
            gains[h, rung] = values[rung + "G"] - values[rung]
    rows = []
    for i, early in enumerate(horizons):
        for late in horizons[i + 1 :]:
            for rung in ["R0", "R1", "R2", "R3", "R4"]:
                delta = gains[late, rung] - gains[early, rung]
                lo, hi = ci(delta)
                rows.append(
                    dict(
                        earlier=early,
                        later=late,
                        rung=rung,
                        gaze_gain_difference=delta[0],
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return pd.DataFrame(rows)


def evaluate_policy(scores, budget=0.2):
    scores = policy_scores(
        scores[scores.horizon.isin([1, 2, 3, 4, 5]) & scores.N.ge(10)]
    )
    decisions = []
    for (arm, fold), g in scores.groupby(["arm", "outer_fold"]):
        tr = (
            g[g.split == "train"]
            .pivot(index="trial_key", columns="horizon", values="p")
            .reindex(columns=[1, 2, 3, 4, 5])
        )
        te = (
            g[g.split == "test"]
            .pivot(index="trial_key", columns="horizon", values="p")
            .reindex(columns=[1, 2, 3, 4, 5])
        )
        tr = tr[tr[1].notna()]
        te = te[te[1].notna()]
        threshold = float(np.quantile(np.nanmax(tr.to_numpy(), axis=1), 1 - budget))
        times = first_crossing_policy(te, threshold)
        info = (
            g[(g.split == "test") & (g.horizon == 1)]
            .set_index("trial_key")
            .loc[te.index]
        )
        decisions.append(
            info[["subject_id", "incorrect", "rt"]].assign(
                trial_key=te.index, arm=arm, trigger_time=times.to_numpy()
            )
        )
    decisions = pd.concat(decisions, ignore_index=True)
    return decisions


SUMS = [
    "n",
    "inc",
    "warned",
    "tp",
    "fp",
    "wt",
    "rem",
    "ge1",
    "ge2",
    "tp_ge1",
    "tp_ge2",
    "rem_tp",
    "rem_fp",
]


def participant_sums(pid, n_part, y, warn_time, rt):
    w = np.isfinite(warn_time)
    rem = np.where(w, rt - np.nan_to_num(warn_time), 0.0)
    cols = dict(
        n=np.ones_like(y, float),
        inc=y,
        warned=w,
        tp=w & (y == 1),
        fp=w & (y == 0),
        wt=np.nan_to_num(warn_time),
        rem=rem,
        ge1=w & (rem >= 1),
        ge2=w & (rem >= 2),
        tp_ge1=w & (y == 1) & (rem >= 1),
        tp_ge2=w & (y == 1) & (rem >= 2),
        rem_tp=np.where(w & (y == 1), rem, 0.0),
        rem_fp=np.where(w & (y == 0), rem, 0.0),
    )
    return np.stack(
        [
            np.bincount(pid, weights=np.asarray(cols[c], float), minlength=n_part)
            for c in SUMS
        ],
        1,
    )


def ratios(T):
    g = {c: T[:, i] for (i, c) in enumerate(SUMS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = g["tp"] / g["warned"]
        prev = g["inc"] / g["n"]
        return dict(
            alert_rate=g["warned"] / g["n"],
            precision=prec,
            recall=g["tp"] / g["inc"],
            fp_per100=100 * g["fp"] / g["n"],
            tp_per100=100 * g["tp"] / g["n"],
            lift=prec / prev,
            mean_warn_time=g["wt"] / g["warned"],
            mean_remaining=g["rem"] / g["warned"],
            frac_rem_ge1=g["ge1"] / g["warned"],
            frac_rem_ge2=g["ge2"] / g["warned"],
            recall_ge1=g["tp_ge1"] / g["inc"],
            recall_ge2=g["tp_ge2"] / g["inc"],
            mean_remaining_tp=g["rem_tp"] / g["tp"],
            mean_remaining_fp=g["rem_fp"] / g["fp"],
            prevalence=prev,
        )


def policy_intervals(decisions):
    arms = sorted(decisions.arm.unique())
    first = decisions[decisions.arm == arms[0]].sort_values("trial_key")
    parts = np.sort(first.subject_id.unique())
    pid = np.searchsorted(parts, first.subject_id)
    w = weights(len(parts))
    values = {}
    rows = []
    for arm in arms:
        d = decisions[decisions.arm == arm].set_index("trial_key").loc[first.trial_key]
        sums = participant_sums(
            pid,
            len(parts),
            d.incorrect.to_numpy(),
            d.trigger_time.to_numpy(),
            d.rt.to_numpy(),
        )
        values[arm] = ratios(w @ sums)
        for metric in ["precision", "mean_remaining", "mean_warn_time", "alert_rate"]:
            v = values[arm][metric]
            (lo, hi) = ci(v)
            rows.append(
                dict(arm=arm, metric=metric, estimate=v[0], ci_low=lo, ci_high=hi)
            )
    for arm in arms:
        if arm + "G" in values:
            for metric in ["precision", "mean_remaining", "mean_warn_time"]:
                d = values[arm + "G"][metric] - values[arm][metric]
                (lo, hi) = ci(d)
                rows.append(
                    dict(
                        arm=arm + "G - " + arm,
                        metric=metric,
                        estimate=d[0],
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return pd.DataFrame(rows)
