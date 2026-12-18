import numpy as np
import pandas as pd
from features import FEATURES
from metrics import contributions


def feature_groups(features):
    groups = {
        name: []
        for name in [
            "Fixation count",
            "Fixation duration",
            "Fixation position",
            "Spatial dispersion",
            "Scanpath geometry",
            "Saccade amplitude",
            "Saccade direction",
            "Spatial entropy",
        ]
    }
    for f in features:
        if f in ("n_fixations", "fixation_rate") or f.startswith("fixation_count"):
            name = "Fixation count"
        elif "duration" in f:
            name = "Fixation duration"
        elif "dispersion" in f or f in (
            "x_sd",
            "y_sd",
            "x_range",
            "y_range",
            "bcea_68",
        ):
            name = "Spatial dispersion"
        elif f.startswith(("x_", "y_", "fixation_x", "fixation_y")):
            name = "Fixation position"
        elif "saccade_magnitude" in f:
            name = "Saccade amplitude"
        elif "direction" in f or f == "circular_resultant_length":
            name = "Saccade direction"
        elif f == "spatial_entropy":
            name = "Spatial entropy"
        elif f.startswith(("scanpath", "interfixation")) or f in (
            "path_efficiency",
            "first_last_displacement",
        ):
            name = "Scanpath geometry"
        else:
            raise ValueError(f"Unassigned feature: {f}")
        groups[name].append(f)
    assert sum(map(len, groups.values())) == 59
    return groups


def grouped(model, X, y, subjects, score=None, repeats=20, seed=20261216):
    groups = feature_groups(FEATURES)
    parts = np.sort(np.unique(subjects))
    transform = (lambda p: p) if score is None else score
    base = (
        contributions(y, transform(1 - model.predict_proba(X)[:, 1]), subjects)
        .set_index("subject_id")
        .loc[parts]
    )
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(subjects == p) for p in parts]
    plans = []
    for repeat in range(repeats):
        perm = np.arange(len(X))
        for ix in indices:
            perm[ix] = rng.permutation(ix)
        plans.append(perm)
    rows = []
    for group, columns in {**groups, "All gaze features": FEATURES}.items():
        for repeat, perm in enumerate(plans):
            xp = X.copy()
            xp.loc[:, columns] = X.iloc[perm][columns].to_numpy()
            con = contributions(
                y, transform(1 - model.predict_proba(xp)[:, 1]), subjects
            )
            rows.append(con.assign(group=group, repeat=repeat))
    return (base.reset_index(), pd.concat(rows, ignore_index=True))


def summarize(base, permuted, seed=20261216):
    base = base.set_index("subject_id").sort_index()
    parts = base.index
    w = np.random.default_rng(seed).multinomial(
        len(parts), np.full(len(parts), 1 / len(parts)), size=2000
    )
    result = []
    for name, g in permuted.groupby("group", sort=False):
        delta = base.concordant - g.groupby("subject_id").concordant.mean().reindex(
            parts
        )
        boot = w @ delta.to_numpy() / (w @ base.pairs.to_numpy())
        result.append(
            dict(
                group=name,
                auc_drop=delta.sum() / base.pairs.sum(),
                ci_low=np.quantile(boot, 0.025),
                ci_high=np.quantile(boot, 0.975),
            )
        )
    return pd.DataFrame(result)
