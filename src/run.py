import argparse
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from src.modeling import context
from src.preprocessing import dataset
from src.evaluation import holdout
from src.evaluation import importance
from src.evaluation import metrics
from src.modeling import train
from src.evaluation import within_item
from src.preprocessing.features import FEATURES


def run_holdout(t, frames, meta_cols, output):
    output.mkdir(parents=True, exist_ok=False)
    t = t.copy().rename(columns={"outer_fold": "pfold"})
    rng = np.random.default_rng(2027)
    images = t.drop_duplicates("image")[["image", "visualization"]].sort_values("image")
    assignment = {}
    for _, g in images.groupby("visualization"):
        assignment.update(
            {
                im: i % 5 + 1
                for (i, im) in enumerate(rng.permutation(g.image.to_numpy()))
            }
        )
    t["image_fold"] = t.image.map(assignment)
    extra = t[["trial_key", "image_fold", "pfold", "N"]]
    fs = {
        h: frames[h].merge(extra, on="trial_key", validate="one_to_one")
        for h in holdout.H
    }
    scores = []
    coefs = []
    for a in range(1, 6):
        for b in range(1, 6):
            (s, c) = holdout.run_cell(a, b, t, fs, set(fs[1].trial_key), meta_cols)
            scores.append(s)
            coefs.append(c)
    pd.concat(scores, ignore_index=True).to_parquet(
        output / "holdout_scores.parquet", index=False
    )
    pd.concat(coefs, ignore_index=True).to_csv(
        output / "holdout_coefficients.csv", index=False
    )


def run_importance(frames, folder, output):
    s = pd.read_parquet(folder / "scores.parquet")
    s = s[(s.split == "test") & (s.horizon == 3) & s.N.ge(10)]
    features = pd.read_parquet(folder / "context_features.parquet")
    coefficients = pd.read_csv(folder / "fusion_coefficients.csv")
    base = []
    permuted = []
    for fold in range(1, 6):
        d = frames[3][frames[3].outer_fold == fold].set_index("trial_key")
        sf = s[s.outer_fold == fold]
        keys = sf[sf.arm == "R0G"].trial_key
        d = d.loc[keys]
        model = joblib.load(folder / f"gaze_h3_fold{fold}.joblib")
        values = sf.pivot(index="trial_key", columns="arm", values="p").loc[keys]
        x = (
            features[(features.outer_fold == fold) & (features.horizon == 3)]
            .set_index("trial_key")
            .loc[keys]
            .copy()
        )
        component_offset = (
            1e-09
            * keys.map(
                lambda k: int(hashlib.sha256(k.encode()).hexdigest()[:13], 16) / 16**13
            ).to_numpy()
        )
        x["lg_meta"] = context.logit(values.R1 + component_offset)
        x["lg_hm"] = context.logit(values.R2 + component_offset)
        for rung in ["R0", "R1", "R2", "R3", "R4"]:
            if rung == "R0":

                def transform(p):
                    return p
            else:
                c = coefficients[
                    (coefficients.outer_fold == fold)
                    & (coefficients.horizon == 3)
                    & (coefficients.arm == rung + "G")
                ].iloc[0]
                offset = np.full(len(keys), c.intercept)
                for name in c.index:
                    if (
                        name.startswith("b_")
                        and name != "b_lg_gaze"
                        and pd.notna(c[name])
                    ):
                        offset += c[name] * x[name[2:]].to_numpy()

                def transform(p, offset=offset, coef=c.b_lg_gaze):
                    return expit(offset + coef * context.logit(p + component_offset))

            (b, p) = importance.grouped(
                model,
                d[FEATURES],
                d.incorrect.to_numpy(),
                d.subject_id.to_numpy(),
                transform,
                seed=20261216 + fold,
            )
            base.append(b.assign(rung=rung))
            permuted.append(p.assign(rung=rung))
    base = pd.concat(base)
    permuted = pd.concat(permuted)
    result = pd.concat(
        [
            importance.summarize(
                base[base.rung == r], permuted[permuted.rung == r]
            ).assign(rung=r)
            for r in ["R0", "R1", "R2", "R3", "R4"]
        ],
        ignore_index=True,
    )
    result.to_csv(output / "importance.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "train",
            "holdout",
            "evaluate",
            "importance",
            "within-item",
            "durations",
            "table",
            "fingerprint",
        ],
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if (
        args.command in {"evaluate", "importance", "within-item", "table"}
        and args.models is None
    ):
        parser.error("--models is required for this command")
    if args.command == "table" and args.holdout is None:
        parser.error("--holdout is required for table")
    if args.jobs == 0:
        parser.error("--jobs must be nonzero")
    if args.command == "train":
        train.run(*dataset.load(args.data), args.output, args.jobs)
        return
    if args.command == "holdout":
        run_holdout(*dataset.load(args.data), args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "durations":
        t = pd.read_csv(args.data / "trials.csv")
        t = t[t.correctness.isin([0, 1]) & t.rt.gt(0) & t.rt.le(10)]
        t.rt.describe(percentiles=[0.25, 0.5, 0.75]).to_csv(
            args.output / "durations.csv"
        )
        pd.DataFrame(
            {
                "time": range(1, 11),
                "still_running": [t.rt.gt(h).mean() for h in range(1, 11)],
            }
        ).to_csv(args.output / "survival.csv", index=False)
        return
    if args.command == "fingerprint":
        from src.evaluation import fingerprint

        (t, frames, meta) = dataset.load(args.data)
        d = fingerprint.run_h(t, frames[3], meta, 3)
        cols = [
            "chance",
            "majority",
            "top1_M",
            "top1_G",
            "top1_GM",
            "top5_M",
            "top5_G",
            "top5_GM",
        ]
        boot = fingerprint.boot(d, cols)
        pd.DataFrame(
            {
                "metric": cols,
                "estimate": d[cols].mean().to_numpy(),
                "ci_low": np.quantile(boot, 0.025, axis=0),
                "ci_high": np.quantile(boot, 0.975, axis=0),
            }
        ).to_csv(args.output / "fingerprint.csv", index=False)
        return
    scores = pd.read_parquet(args.models / "scores.parquet")
    if args.command == "table":
        from src.evaluation import table

        (t, frames, meta) = dataset.load(args.data)
        table.evaluate(
            t, frames, scores, pd.read_parquet(args.holdout / "holdout_scores.parquet")
        ).to_csv(args.output / "table.csv", index=False)
    elif args.command == "evaluate":
        rows = []
        long_keys = set(
            scores[
                (scores.horizon == 7) & (scores.split == "test") & scores.N.ge(10)
            ].trial_key
        )
        for name, subset in [
            ("ongoing", scores),
            ("same_long_trials", scores[scores.trial_key.isin(long_keys)]),
        ]:
            for h, g in subset[(subset.split == "test") & subset.N.ge(10)].groupby(
                "horizon"
            ):
                rows.append(metrics.compare(g).assign(horizon=h, cohort=name))
        pd.concat(rows, ignore_index=True).to_csv(args.output / "auc.csv", index=False)
        if {3, 5, 7}.issubset(scores.horizon):
            metrics.horizon_contrasts(scores).to_csv(
                args.output / "horizon_contrasts.csv", index=False
            )
        decisions = metrics.evaluate_policy(scores)
        decisions.to_parquet(args.output / "triggers.parquet", index=False)
        metrics.policy_intervals(decisions).to_csv(
            args.output / "policy.csv", index=False
        )
    elif args.command == "importance":
        (t, frames, meta) = dataset.load(args.data)
        run_importance(frames, args.models, args.output)
    else:
        (t, _, _) = dataset.load(args.data)
        within_item.evaluate(scores, t).to_csv(
            args.output / "within_item.csv", index=False
        )


if __name__ == "__main__":
    main()
