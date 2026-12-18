import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from context import logit
from metrics import compare
import relative


def evaluate(t, frames, scores, holdout_scores):
    tables = []
    warm = holdout_scores[
        (holdout_scores.split == "test")
        & (holdout_scores.horizon == 3)
        & holdout_scores.N.ge(10)
        & holdout_scores.rt.gt(1)
    ]
    for condition, d in warm.groupby("condition"):
        for base in ["C", "CI"]:
            if base not in set(d.arm):
                continue
            tables.append(
                compare(d[d.arm.isin([base, base + "G"])]).assign(
                    check="holdout_" + condition
                )
            )
    for horizon in [3]:
        d = scores[
            (scores.split == "test") & (scores.horizon == horizon) & scores.N.lt(10)
        ]
        tables.append(
            compare(d[d.arm.isin(["R0", "R0G", "R1", "R1G"])]).assign(
                check="cold_known"
            )
        )
    joint = []
    selected = holdout_scores[
        (holdout_scores.condition == "unseen")
        & (holdout_scores.horizon == 3)
        & holdout_scores.arm.isin(["E", "M", "G"])
    ]
    for _, cell in selected.groupby(["cell_a", "cell_b"]):
        cols = ["trial_key", "subject_id", "incorrect", "rt", "N"]
        tr = (
            cell[cell.split == "train"]
            .pivot(index=cols, columns="arm", values="p")
            .dropna()
            .reset_index()
        )
        te = (
            cell[(cell.split == "test") & cell.rt.gt(1)]
            .pivot(index=cols, columns="arm", values="p")
            .dropna()
            .reset_index()
        )
        x = np.c_[logit(tr.M), logit(tr.G)]
        y = tr.incorrect.to_numpy()
        best = (None, np.inf)
        for c in [0.001, 0.01, 0.1, 1, 10, 100]:
            p = np.empty(len(tr))
            for a, b in GroupKFold(5).split(x, groups=tr.subject_id):
                p[b] = (
                    LogisticRegression(C=c, max_iter=2000)
                    .fit(x[a], y[a])
                    .predict_proba(x[b])[:, 1]
                )
            loss = log_loss(y, p)
            if loss < best[1] - 1e-12:
                best = (c, loss)
        model = LogisticRegression(C=best[0], max_iter=2000).fit(x, y)
        te["MG"] = model.predict_proba(np.c_[logit(te.M), logit(te.G)])[:, 1]
        joint.append(
            te[te.N.lt(10)].melt(
                id_vars=cols,
                value_vars=["E", "G", "M", "MG"],
                var_name="arm",
                value_name="p",
            )
        )
    d = pd.concat(joint, ignore_index=True)
    d["arm"] = d.arm.map({"E": "R0", "G": "R0G", "M": "R1", "MG": "R1G"})
    tables.append(compare(d).assign(check="cold_unseen"))
    rel = relative.evaluate(t, frames, scores)
    for kind, d in rel.groupby("variant"):
        tables.append(compare(d).assign(check="relative_" + kind))
    return pd.concat(tables, ignore_index=True)
