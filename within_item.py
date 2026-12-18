import numpy as np
import pandas as pd
from metrics import weights


def pair_indices(rows, columns):
    (pos, neg) = ([], [])
    counts = []
    for key, g in rows.groupby(columns, sort=True):
        ip = g.index[g.incorrect.eq(1)].to_numpy()
        ine = g.index[g.incorrect.eq(0)].to_numpy()
        if not len(ip) or not len(ine):
            continue
        (a, b) = (np.repeat(ip, len(ine)), np.tile(ine, len(ip)))
        assert (
            rows.loc[a, "subject_id"].to_numpy() != rows.loc[b, "subject_id"].to_numpy()
        ).all()
        pos.extend(a)
        neg.extend(b)
        counts.append(
            dict(
                stratum=str(key),
                item=g.item.iloc[0],
                n_trials=len(g),
                incorrect=len(ip),
                correct=len(ine),
                pairs=len(a),
            )
        )
    return (np.array(pos, dtype=int), np.array(neg, dtype=int), pd.DataFrame(counts))


def evaluate(scores, trials, horizon=3):
    d = scores[(scores.split == "test") & (scores.horizon == horizon) & scores.N.ge(10)]
    arms = sorted(d.arm.unique())
    ref = (
        d[d.arm == arms[0]][["trial_key", "subject_id", "outer_fold", "incorrect"]]
        .merge(trials[["trial_key", "item"]], on="trial_key", validate="one_to_one")
        .sort_values("trial_key")
        .reset_index(drop=True)
    )
    p = (
        d.pivot(index="trial_key", columns="arm", values="p")
        .loc[ref.trial_key, arms]
        .to_numpy()
    )
    (pos, neg, _) = pair_indices(ref, ["item", "outer_fold"])
    if not len(pos):
        raise ValueError("No within-item incorrect-correct pairs")
    delta = p[pos] - p[neg]
    concordance = np.where(delta > 0, 1.0, np.where(delta < 0, 0.0, 0.5))
    parts = np.sort(ref.subject_id.unique())
    pid = np.searchsorted(parts, ref.subject_id)
    w = weights(len(parts))[1:]
    boot = np.empty((len(w), len(arms)))
    for start in range(0, len(w), 100):
        counts = w[start : start + 100, pid[pos]] * w[start : start + 100, pid[neg]]
        boot[start : start + len(counts)] = (
            counts @ concordance / counts.sum(axis=1)[:, None]
        )
    rows = []
    for i, arm in enumerate(arms):
        rows.append(
            dict(
                arm=arm,
                estimate=concordance[:, i].mean(),
                ci_low=np.quantile(boot[:, i], 0.025),
                ci_high=np.quantile(boot[:, i], 0.975),
            )
        )
    for i, arm in enumerate(arms):
        if arm + "G" in arms:
            j = arms.index(arm + "G")
            d = boot[:, j] - boot[:, i]
            rows.append(
                dict(
                    arm=arm + "G - " + arm,
                    estimate=(concordance[:, j] - concordance[:, i]).mean(),
                    ci_low=np.quantile(d, 0.025),
                    ci_high=np.quantile(d, 0.975),
                )
            )
    return pd.DataFrame(rows)
