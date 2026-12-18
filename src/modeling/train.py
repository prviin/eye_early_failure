import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss
from src.preprocessing.features import FEATURES
from src.modeling.models import (
    grouped_inner_splits,
    nested_family_search,
    select_family,
    specs,
    pipeline,
)
from src.modeling import context as C


def run(t, frames, meta_cols, output, jobs=1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (rows, selections) = ([], [])
    for fold in range(1, 6):
        for h, z in frames.items():
            tr = z[z.outer_fold.ne(fold)].reset_index(drop=True)
            te = z[z.outer_fold.eq(fold)].reset_index(drop=True)
            assert not set(tr.subject_id) & set(te.subject_id)
            for arm, cols in [("gaze", FEATURES), ("metadata", meta_cols)]:
                (results, search) = nested_family_search(
                    tr, te, cols, grouped_inner_splits(tr, 3, 42), 8, jobs, True
                )
                family = select_family(results)
                best = results[family]
                model = pipeline(clone(specs("classification", jobs, True)[family][0]))
                model.set_params(
                    **{"model__" + k: v for (k, v) in best["params"].items()}
                )
                model.fit(tr[cols], tr.target)
                joblib.dump(model, output / f"{arm}_h{h}_fold{fold}.joblib")
                selections.append(
                    dict(
                        outer_fold=fold,
                        horizon=h,
                        arm=arm,
                        family=family,
                        params=json.dumps(best["params"]),
                        inner_auc=best["inner_score"],
                    )
                )
                for split, d, p in [
                    ("train", tr, best["oof_p_correct"]),
                    ("test", te, best["test_p_correct"]),
                ]:
                    rows.append(
                        d[["trial_key", "subject_id", "incorrect", "rt"]].assign(
                            outer_fold=fold, horizon=h, arm=arm, split=split, p=1 - p
                        )
                    )
    base = pd.concat(rows, ignore_index=True)
    base.to_parquet(output / "components.parquet", index=False)
    pd.DataFrame(selections).to_csv(output / "selection.csv", index=False)
    build_ladder(t, base, output)


def build_ladder(t, base, output):
    output = Path(output)
    features = pd.concat(
        [C.fold_features(t, k) for k in range(1, 6)], ignore_index=True
    )
    features.to_parquet(output / "context_features.parquet", index=False)
    (rows, coefficients) = ([], [])
    for k in range(1, 6):
        histories = {}
        for split in ["train", "test"]:
            one = base[
                (base.outer_fold == k)
                & (base.horizon == 1)
                & (base.arm == "metadata")
                & (base.split == split)
            ]
            hist = C.history_features(
                t[t.subject_id.isin(one.subject_id)],
                one[["trial_key", "p"]].rename(columns={"p": "p1"}),
                None,
                None,
            )
            histories[split] = hist[["trial_key", "N", "NE", "OE", "E"]]
        p0 = base[
            (base.outer_fold == k)
            & (base.horizon == 1)
            & (base.arm == "metadata")
            & (base.split == "train")
        ].incorrect.mean()
        for h in sorted(base.horizon.unique()):
            data = {}
            for split in ["train", "test"]:
                sub = base[
                    (base.outer_fold == k) & (base.horizon == h) & (base.split == split)
                ]
                d = (
                    sub[sub.arm == "metadata"]
                    .drop(columns="arm")
                    .merge(histories[split], on="trial_key", validate="one_to_one")
                )
                d = d.rename(columns={"p": "meta"})
                d = d.merge(
                    sub[sub.arm == "gaze"][["trial_key", "p"]].rename(
                        columns={"p": "gaze"}
                    ),
                    on="trial_key",
                    validate="one_to_one",
                )
                data[split] = d
            (tr, te) = (data["train"], data["test"])
            kappa = min(
                [2, 5, 10, 20, 40, 80, 160, 320],
                key=lambda q: log_loss(
                    tr.incorrect,
                    1 / (1 + np.exp(-(C.logit(tr.meta) + C.offset(tr, q, p0)))),
                    labels=[0, 1],
                ),
            )
            prior = tr.incorrect.mean()
            for split, d in data.items():
                d = d.copy()
                d["history"] = 1 / (
                    1 + np.exp(-(C.logit(d.meta) + C.offset(d, kappa, p0)))
                )
                component_offset = 1e-09 * d.trial_key.map(
                    lambda k: (
                        int(hashlib.sha256(k.encode()).hexdigest()[:13], 16) / 16**13
                    )
                )
                d["lg_meta"] = C.logit(d.meta + component_offset)
                d["lg_gaze"] = C.logit(d.gaze + component_offset)
                d["lg_hm"] = C.logit(d.history + component_offset)
                data[split] = d.merge(
                    features,
                    on=["outer_fold", "horizon", "trial_key"],
                    validate="one_to_one",
                )
                for arm, col in [
                    ("R0", None),
                    ("R0G", "gaze"),
                    ("R1", "meta"),
                    ("R2", "history"),
                ]:
                    rows.append(
                        d[
                            [
                                "split",
                                "outer_fold",
                                "horizon",
                                "trial_key",
                                "subject_id",
                                "incorrect",
                                "rt",
                                "N",
                            ]
                        ].assign(arm=arm, p=prior if col is None else d[col])
                    )
            (tr, te) = (data["train"], data["test"])
            for arm, cols in C.FUSIONS.items():
                (c, loss, oof) = C.select_C(
                    tr[cols].to_numpy(),
                    tr.incorrect.to_numpy(),
                    tr.subject_id.to_numpy(),
                )
                model = C.fit(tr[cols].to_numpy(), tr.incorrect.to_numpy(), c)
                joblib.dump((model, cols), output / f"{arm}_h{h}_fold{k}.joblib")
                coefficients.append(
                    dict(
                        arm=arm,
                        outer_fold=k,
                        horizon=h,
                        C=c,
                        inner_logloss=loss,
                        kappa=kappa,
                        intercept=model.intercept_[0],
                        **{"b_" + f: v for (f, v) in zip(cols, model.coef_[0])},
                    )
                )
                for split, d, p in [
                    ("train", tr, oof),
                    ("test", te, model.predict_proba(te[cols].to_numpy())[:, 1]),
                ]:
                    rows.append(
                        d[
                            [
                                "split",
                                "outer_fold",
                                "horizon",
                                "trial_key",
                                "subject_id",
                                "incorrect",
                                "rt",
                                "N",
                            ]
                        ].assign(arm=arm, p=p)
                    )
    pd.concat(rows, ignore_index=True).to_parquet(
        output / "scores.parquet", index=False
    )
    pd.DataFrame(coefficients).to_csv(output / "fusion_coefficients.csv", index=False)
