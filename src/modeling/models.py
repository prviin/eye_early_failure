import json
import subprocess
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    ParameterGrid,
    ParameterSampler,
    StratifiedKFold,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.preprocessing.features import finite

SEED = 42
FAST_MODE = True


def cuda_available():
    try:
        return (
            subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).returncode
            == 0
        )
    except Exception:
        return False


def pipeline(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def specs(task, n_jobs, use_xgb):
    trees = [200, 300] if FAST_MODE else [300, 600]
    d = {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=SEED
            ),
            {"C": [0.001, 0.01, 0.1, 1, 10, 100]},
            False,
        ),
        "RandomForestClassifier": (
            RandomForestClassifier(
                class_weight="balanced", random_state=SEED, n_jobs=n_jobs
            ),
            {
                "n_estimators": trees,
                "max_depth": [6, 10, 16, None],
                "min_samples_leaf": [1, 2, 5, 10],
                "max_features": ["sqrt", 0.5, 1.0],
            },
            True,
        ),
        "ExtraTreesClassifier": (
            ExtraTreesClassifier(
                class_weight="balanced", random_state=SEED, n_jobs=n_jobs
            ),
            {
                "n_estimators": trees,
                "max_depth": [8, 16, None],
                "min_samples_leaf": [1, 2, 5],
                "max_features": ["sqrt", 0.5, 1.0],
            },
            True,
        ),
        "SVC_RBF": (
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=SEED,
            ),
            {"C": [0.01, 0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1, 1]},
            True,
        ),
        "HistGradientBoostingClassifier": (
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
                "max_leaf_nodes": [15, 31, 63],
                "max_depth": [None, 6, 10],
                "min_samples_leaf": [10, 20, 40],
                "l2_regularization": [0, 0.1, 1, 10],
            },
            True,
        ),
    }
    if use_xgb:
        from xgboost import XGBClassifier, XGBRegressor

        common = dict(
            n_estimators=250 if FAST_MODE else 500,
            random_state=SEED,
            n_jobs=n_jobs,
            tree_method="hist",
            device="cuda" if cuda_available() else "cpu",
        )
        model = (
            XGBClassifier(**common, eval_metric="logloss")
            if task == "classification"
            else XGBRegressor(**common, objective="reg:absoluteerror")
        )
        d["XGBClassifier" if task == "classification" else "XGBRegressor"] = (
            model,
            {
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 8],
                "min_child_weight": [1, 5, 10],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.9, 1.0],
                "reg_lambda": [1, 5, 10],
            },
            True,
        )
    return d


def configs(grid, complex_model, n):
    return (
        list(
            ParameterSampler(
                grid, n_iter=min(n, len(list(ParameterGrid(grid)))), random_state=SEED
            )
        )
        if complex_model
        else list(ParameterGrid(grid))
    )


def participant_folds(trials, n_folds, seed):
    t = trials[trials.valid_correctness].copy()
    cells = t.groupby("subject_id")[["site", "visualization"]].nunique()
    assert cells.max().max() == 1, (
        "a participant spans more than one site/visualization cell"
    )
    p = t.groupby("subject_id").agg(
        site=("site", "first"),
        visualization=("visualization", "first"),
        error_rate=("correctness", lambda c: 1 - finite(c).mean()),
    )
    p = p.reset_index().sort_values("subject_id").reset_index(drop=True)
    cell_median = p.groupby(["site", "visualization"]).error_rate.transform("median")
    p["error_stratum"] = np.where(p.error_rate > cell_median, "high", "low")
    p["stratum"] = p.site + "_" + p.visualization + "_" + p.error_stratum
    p["outer_fold"] = -1
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for fold, (_, te) in enumerate(skf.split(p, p.stratum), 1):
        p.loc[te, "outer_fold"] = fold
    assert p.outer_fold.ge(1).all() and (not p.subject_id.duplicated().any())
    return p[
        [
            "subject_id",
            "site",
            "visualization",
            "error_rate",
            "error_stratum",
            "outer_fold",
        ]
    ]


def grouped_inner_splits(tr, n_splits, seed):
    strata = tr.site + "_" + tr.visualization + "_" + tr.target.astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(sgkf.split(tr, strata, groups=tr.subject_id))
    for a, b in splits:
        assert not set(tr.subject_id.iloc[a]) & set(tr.subject_id.iloc[b])
    return splits


def _oof_score(model, tr, features, splits):
    oof = np.full(len(tr), np.nan)
    scores = []
    for a, b in splits:
        (q, v) = (tr.iloc[a], tr.iloc[b])
        fitted = clone(model).fit(q[features], q.target)
        p = fitted.predict_proba(v[features])[:, 1]
        oof[b] = p
        scores.append(roc_auc_score(v.target, p))
    return (float(np.mean(scores)), oof)


def nested_family_search(tr, te, features, splits, n_candidates, n_jobs, use_xgb):
    import time

    (out, log) = ({}, [])
    for name, (base, grid, complex_model) in specs(
        "classification", n_jobs, use_xgb
    ).items():
        started = time.time()
        best = (-np.inf, None, None)
        for params in configs(grid, complex_model, n_candidates):
            model = pipeline(clone(base))
            model.set_params(**{"model__" + k: v for (k, v) in params.items()})
            (score, oof) = _oof_score(model, tr, features, splits)
            log.append(
                dict(
                    model=name,
                    params=json.dumps(params, sort_keys=True),
                    inner_score=score,
                )
            )
            if score > best[0]:
                best = (score, params, oof)
        model = pipeline(clone(base))
        model.set_params(**{"model__" + k: v for (k, v) in best[1].items()})
        model.fit(tr[features], tr.target)
        out[name] = dict(
            inner_score=best[0],
            params=best[1],
            oof_p_correct=best[2],
            test_p_correct=model.predict_proba(te[features])[:, 1],
        )
        for row in log:
            if row["model"] == name:
                row["selected"] = row["params"] == json.dumps(best[1], sort_keys=True)
        print(
            f"  {name}: inner {best[0]:.3f} ({time.time() - started:.0f}s)", flush=True
        )
    return (out, log)


def select_family(results):
    return max(results, key=lambda name: results[name]["inner_score"])
