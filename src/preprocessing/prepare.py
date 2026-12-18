import argparse
import hashlib
from pathlib import Path
import pandas as pd

EXPECTED = {
    "visualization": ["distribution", "graph", "timeline"],
    "encoding": ["baseline", "partial", "full"],
    "difficulty": ["easy_low", "easy_high", "hard_low", "hard_high"],
}
STIM_ROOT = {}


def norm_binary(v, zero, one):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s in {"0", "0.0", "easy", "low"}:
        return zero
    if s in {"1", "1.0", "hard", "high"}:
        return one
    return None


def encoding_from_figure(vis, figure):
    s = str(figure).replace("\\", "/").lower()
    if vis == "graph":
        if "/baseline/" in s:
            return "baseline"
        if "/novice-all/" in s:
            return "full"
        if "/novice-" in s:
            return "partial"
    else:
        if "no_adaptation" in s or "no-adaptation" in s:
            return "baseline"
        if any(
            (x in s for x in ("all_adaptation", "all_adapatation", "all-adaptation"))
        ):
            return "full"
        if any((x in s for x in ("adaptation", "adapation", "adpatation"))):
            return "partial"
    return None


def complexity_from_row(vis, figure, row):
    for c in ("Visualizationcomplexitylevel",):
        if c in row and (v := norm_binary(row[c], "low", "high")):
            return v
    s = str(figure).lower()
    if "low_complexity" in s or "low visualisation complexity" in s:
        return "low"
    if "high_complexity" in s or "high visualisation complexity" in s:
        return "high"
    return None


def conditions(manifest):
    cache = {}
    rows = []
    for r in manifest.itertuples(index=False):
        src = Path(r.behavior_source)
        if src not in cache:
            cache[src] = pd.read_csv(src, low_memory=False)
        i = int(r.source_behavior_row) - 2
        if i < 0 or i >= len(cache[src]):
            raise ValueError(f"bad source row {r.source_behavior_row}: {src}")
        raw = cache[src].iloc[i]
        fig = raw.get("Figure", r.stimulus)
        if pd.isna(fig):
            fig = r.stimulus
        qcol = "QuestionsComplexity" if r.visualization == "timeline" else "Complexity"
        q = norm_binary(raw.get(qcol), "easy", "hard")
        comp = complexity_from_row(r.visualization, fig, raw)
        enc = encoding_from_figure(r.visualization, fig)
        question = str(raw.get("Question", r.question)).strip().lower()
        rows.append(
            (
                r.subject_id,
                int(r.trial_id),
                r.visualization,
                enc,
                q,
                comp,
                str(fig),
                qcol,
                question,
            )
        )
    out = pd.DataFrame(
        rows,
        columns=[
            "subject_id",
            "trial_id",
            "visualization",
            "encoding",
            "question_difficulty",
            "stimulus_complexity",
            "raw_figure",
            "question_source_column",
            "raw_question",
        ],
    )
    known = (
        out.dropna(subset=["question_difficulty"])
        .groupby(["visualization", "raw_question"])
        .question_difficulty.agg(lambda x: sorted(set(x)))
    )
    miss = out.question_difficulty.isna()
    needed = set(zip(out.loc[miss, "visualization"], out.loc[miss, "raw_question"]))
    conflicts = known[known.map(len).ne(1)]
    bad = [k for k in conflicts.index if k in needed]
    if bad:
        raise ValueError(
            f"question difficulty conflicts for missing-label questions: {bad}"
        )
    qmap = {k: v[0] for (k, v) in known.items() if len(v) == 1}
    out.loc[miss, "question_difficulty"] = [
        qmap.get((v, q))
        for (v, q) in zip(out.loc[miss, "visualization"], out.loc[miss, "raw_question"])
    ]
    out.loc[miss, "question_source_column"] = (
        "Question -> unique raw Complexity/QuestionsComplexity lookup"
    )
    out["difficulty"] = out.question_difficulty + "_" + out.stimulus_complexity
    for factor, levels in EXPECTED.items():
        missing = int(out[factor].isna().sum())
        actual = set(out[factor].dropna().unique())
        if missing or actual != set(levels):
            raise ValueError(
                f"condition failure {factor}: missing={missing}, values={sorted(actual)}"
            )
    return out


def norm_q(q):
    return " ".join(str(q).replace("\ufeff", "").split()).strip().lower()


def read_log(path, cache={}):
    if path not in cache:
        p = Path(path)
        try:
            cache[path] = (
                pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
                if p.suffix == ".csv"
                else pd.read_excel(p)
            )
        except Exception as e:
            cache[path] = e
    return cache[path]


def same_path(a, b):

    def k(x):
        x = str(x).replace("\\", "/")
        x = x[len("stimuli/") :] if x.startswith("stimuli/") else x
        return str(Path(x).with_suffix(""))

    return k(a) == k(b)


def log_row(row):
    d = read_log(row.behavior_source)
    if isinstance(d, Exception) or "Figure" not in d.columns:
        return (None, None, "log_unreadable")
    r = int(row.source_behavior_row)
    for off in (0, -1, -2, 1):
        i = r + off
        if 0 <= i < len(d):
            (fig, q) = (
                str(d.Figure.iloc[i]),
                d.Question.iloc[i] if "Question" in d.columns else None,
            )
            if same_path(fig, row.stimulus) and norm_q(q) == norm_q(row.question):
                return (fig, q, f"offset{off:+d}")
    return (None, None, "row_mismatch")


def resolve(viz, fig):
    root = STIM_ROOT[viz]
    rel = fig.replace("\\", "/")
    rel = rel[len("stimuli/") :] if rel.startswith("stimuli/") else rel
    p = root / rel
    if p.is_file():
        return (p, "exact")
    alts = [
        q
        for q in p.parent.glob(p.stem + ".*")
        if q.suffix.lower() in (".png", ".jpg", ".jpeg")
    ]
    if len(alts) == 1:
        return (alts[0], "extension_swapped")
    if not p.parent.exists():
        cands = list(root.rglob(Path(rel).name))
        if len(cands) == 1:
            return (cands[0], "unique_name_flat_folder")
    return (None, "unresolved" if not alts else "ambiguous_extension")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    m = pd.read_csv(args.preprocessed / "trial_manifest_final.csv", low_memory=False)
    m = m[m.timing_valid.fillna(False).astype(bool)].copy()
    source_index = {}
    for p in args.raw.rglob("*.csv"):
        source_index.setdefault(p.name, []).append(p)
    for source in m.behavior_source.unique():
        if not Path(source).is_file():
            candidates = source_index.get(Path(source).name, [])
            if len(candidates) != 1:
                raise ValueError(f"Cannot resolve behavior source: {source}")
            m.loc[m.behavior_source == source, "behavior_source"] = str(candidates[0])
    for vis in m.visualization.unique():
        candidates = [
            p
            for p in args.raw.rglob("*")
            if p.is_dir() and p.name.lower() == f"{vis} stimuli used"
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one {vis} stimuli directory")
        STIM_ROOT[vis] = candidates[0]
    metadata = conditions(m)
    images = []
    hashes = {}
    for r in m.itertuples():
        (figure, question, status) = log_row(r)
        (path, status) = (
            resolve(r.visualization, figure) if figure is not None else (None, status)
        )
        if path is None:
            raise ValueError(
                f"Cannot verify stimulus for {r.subject_id}, {r.trial_id}: {status}"
            )
        if path not in hashes:
            hashes[path] = hashlib.md5(path.read_bytes()).hexdigest()
        images.append(hashes[path])
    t = m[
        [
            "subject_id",
            "trial_id",
            "site",
            "visualization",
            "rt_analysis",
            "correctness",
            "temporal_anchor",
            "question",
            "valid_rt",
            "valid_correctness",
        ]
    ].rename(columns={"rt_analysis": "rt"})
    t["image"] = images
    t = t.merge(
        metadata[["subject_id", "trial_id", "encoding", "difficulty"]],
        on=["subject_id", "trial_id"],
        validate="one_to_one",
    )
    f = pd.read_parquet(args.preprocessed / "fixation_events.parquet")
    columns = [
        "subject_id",
        "event_trial_id",
        "time_from_trial_anchor",
        "fixation_end_from_trial_anchor",
        "FPOGD",
        "FPOGX",
        "FPOGY",
        "SACCADE_MAG",
        "SACCADE_DIR",
        "valid_fixation",
        "in_screen",
    ]
    args.output.mkdir(parents=True)
    t.to_csv(args.output / "trials.csv", index=False)
    f[columns].to_parquet(args.output / "fixations.parquet", index=False)


if __name__ == "__main__":
    main()
