from __future__ import annotations
import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .cleaning import (
        align,
        behavior,
        label,
        numeric,
        parse_behavior_expstart_local,
        parse_eye_recording_start_local,
        sha,
        valid_fixations,
    )
except ImportError:
    from src.preprocessing.cleaning import (
        align,
        behavior,
        label,
        numeric,
        parse_behavior_expstart_local,
        parse_eye_recording_start_local,
        sha,
        valid_fixations,
    )
ID_RE = re.compile("(graph|timeline|distribution)_(lux|tid)_sub_?0*(\\d+)_", re.I)
TIME_RE = re.compile("^TIME\\((.+)\\)$")
IMAGE_RE = re.compile("\\.(?:png|jpe?g)$", re.I)
REQUIRED_TRIALS = 120
GAZE_CHUNK = 250000
EPS = 0.005
EMPTY_FIXATION_COLUMNS = [
    "subject_id",
    "event_trial_id",
    "FPOGS",
    "FPOGD",
    "FPOGID",
    "FPOGX",
    "FPOGY",
    "FPOGV",
    "eye_time",
    "fixation_end",
    "valid_fixation",
    "in_screen",
    "raw_row_index",
    "fixation_source",
    "time_from_trial_anchor",
    "fixation_end_from_trial_anchor",
]


def subject_id(path: Path) -> str | None:
    m = ID_RE.search(path.name)
    if not m:
        return None
    return f"{m[2].lower()}_{m[1].lower()}_sub{int(m[3]):03d}"


def source_kind(path: Path) -> str | None:
    n = path.name.lower()
    if n.endswith("_beh.csv") and (not n.endswith("_beh_lux.csv")):
        return "behavior"
    if n.endswith("_fixations.csv"):
        return "fixation"
    if "_all_gaze.csv" in n:
        return "all_gaze"
    return None


def normalize_image(value) -> str:
    return label(value).strip()


def image_key(value) -> str:
    return normalize_image(value).rsplit("/", 1)[-1]


def marker_class(value: str) -> str:
    x = normalize_image(value)
    if not x:
        return "EMPTY"
    upper = x.upper()
    if "STARTTIMESERIES" in upper:
        return "STARTTIMESERIES"
    if "CROSSTIMESERIES" in upper:
        return "CROSSTIMESERIES"
    if "INSTRUCTIONS" in upper:
        return "INSTRUCTIONS"
    if "TRIAL FINISHED" in upper:
        return "TRIAL FINISHED"
    if IMAGE_RE.search(x):
        return "FIGURE/STIMULUS"
    return "OTHER"


def open_csv(path: Path, **kwargs):
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path, **kwargs)
    z = zipfile.ZipFile(path)
    names = [
        n
        for n in z.namelist()
        if not n.startswith("__MACOSX/")
        and (not n.endswith("/"))
        and n.lower().endswith(".csv")
    ]
    if len(names) != 1:
        z.close()
        raise ValueError(f"expected one CSV member in {path}, found {names}")
    return pd.read_csv(z.open(names[0]), **kwargs)


def csv_header(path: Path) -> tuple[str, list[str]]:
    d = open_csv(path, nrows=0)
    cols = d.columns.tolist()
    times = [c for c in cols if TIME_RE.match(c)]
    if len(times) != 1:
        raise ValueError(f"expected one TIME(...) column in {path}, found {times}")
    return (times[0], cols)


def read_marker_runs(path: Path, sid: str, site: str, vis: str) -> list[dict]:
    (time_col, cols) = csv_header(path)
    if "USER" not in cols:
        raise ValueError("missing USER column")
    runs: list[dict] = []
    current = None
    row0 = 0
    chunks = open_csv(
        path, usecols=[time_col, "USER"], chunksize=GAZE_CHUNK, low_memory=False
    )
    for chunk in chunks:
        times = pd.to_numeric(chunk[time_col], errors="coerce").to_numpy()
        users = chunk["USER"].fillna("").astype(str).to_numpy()
        for j, (t, u) in enumerate(zip(times, users)):
            if not np.isfinite(t):
                continue
            if current is None or u != current["user_raw"]:
                if current is not None:
                    current["duration_seconds"] = (
                        current["end_time_eye"] - current["start_time_eye"]
                    )
                    current["run_class"] = marker_class(current["user_raw"])
                    runs.append(current)
                current = dict(
                    subject_id=sid,
                    site=site,
                    visualization=vis,
                    run_index=len(runs),
                    user_raw=u,
                    user_normalized=normalize_image(u),
                    start_time_eye=float(t),
                    end_time_eye=float(t),
                    start_row=int(row0 + j),
                    end_row=int(row0 + j),
                    n_samples=1,
                )
            else:
                current["end_time_eye"] = float(t)
                current["end_row"] = int(row0 + j)
                current["n_samples"] += 1
        row0 += len(chunk)
    if current is not None:
        current["duration_seconds"] = (
            current["end_time_eye"] - current["start_time_eye"]
        )
        current["run_class"] = marker_class(current["user_raw"])
        runs.append(current)
    for r in runs:
        r["recording_start_raw"] = time_col
    return runs


def read_raw_fixations(path: Path) -> tuple[pd.DataFrame, str]:
    raw = open_csv(path, low_memory=False)
    (time_col, _) = csv_header(path)
    e = valid_fixations(raw)
    e["raw_row_index"] = np.arange(len(e), dtype=int)
    return (e, time_col)


def unique_candidates(paths: list[Path]) -> list[Path]:
    by_hash: dict[str, Path] = {}
    for p in paths:
        by_hash.setdefault(sha(p), p)
    return sorted(by_hash.values(), key=lambda p: str(p))


def choose_gaze_candidate(paths: list[Path]) -> Path | None:
    candidates = unique_candidates(paths)
    plain = [p for p in candidates if p.suffix.lower() == ".csv"]
    if plain:
        return sorted(plain, key=str)[0]
    return candidates[0] if len(candidates) == 1 else None


def behavior_signature(path: Path) -> Counter:
    d = open_csv(path, low_memory=False)
    if not {"Figure", "Question", "Answer"}.issubset(d.columns):
        raise ValueError("behavior_source_identity_fields_missing")
    z = d[
        d.Figure.astype(str).str.contains("\\.(?:png|jpe?g)$", case=False, regex=True)
        & d.Question.notna()
    ]
    return Counter(
        (
            (normalize_image(r.Figure), str(r.Question).strip(), str(numeric(r.Answer)))
            for r in z.itertuples()
        )
    )


def choose_behavior(paths: list[Path], site: str) -> tuple[Path, str]:
    paths = unique_candidates(paths)
    if len(paths) == 1:
        return (paths[0], "single_source")
    timestamped = [p for p in paths if "with_timestamp" in {x.lower() for x in p.parts}]
    if site == "LUX" and len(timestamped) == 1:
        sig = behavior_signature(timestamped[0])
        if sig and all((behavior_signature(p) == sig for p in paths)):
            return (timestamped[0], "timestamp_export_matching_trial_identity")
    raise ValueError("ambiguous_behavior_sources")


def parse_origin_pair(behavior_df: pd.DataFrame, eye_df: pd.DataFrame):
    (bdt, braw) = parse_behavior_expstart_local(behavior_df)
    (edt, eraw) = parse_eye_recording_start_local(eye_df)
    if bdt is None or edt is None:
        return (np.nan, braw, eraw)
    return (float((bdt - edt).total_seconds()), braw, eraw)


def add_event_columns(z: pd.DataFrame, sid: str, trial_id: int, source: str, anchor):
    if z.empty:
        return z.copy()
    q = z.copy()
    q.insert(0, "event_trial_id", int(trial_id))
    q.insert(0, "subject_id", sid)
    q["fixation_source"] = source
    q["time_from_trial_anchor"] = q["FPOGS"] - anchor
    q["fixation_end_from_trial_anchor"] = q["fixation_end"] - anchor
    q["in_screen"] = q["in_screen"].astype(bool)
    return q


def trial_events(eye: pd.DataFrame, start, end, sid, trial_id, source, anchor):
    if eye is None or not np.isfinite(start) or (not np.isfinite(end)):
        return eye.iloc[0:0].copy() if eye is not None else pd.DataFrame()
    fs = pd.to_numeric(eye["FPOGS"], errors="coerce")
    fe = pd.to_numeric(eye["fixation_end"], errors="coerce")
    z = eye.loc[fs.ge(start - 0.005) & fe.le(end + 0.005)].copy()
    return add_event_columns(z, sid, trial_id, source, anchor)


def write_empty(path: Path, columns: list[str]):
    pd.DataFrame(columns=columns).to_csv(path, index=False)


def canonicalize_release_manifest(manifest_df: pd.DataFrame) -> pd.DataFrame:
    q = manifest_df.copy()
    tid_accepted = q.site.eq("TID") & q.temporal_eligible.fillna(False).astype(bool)
    anchor = pd.to_numeric(q.temporal_anchor, errors="coerce")
    marker = pd.to_numeric(q.marker_start_eye, errors="coerce")
    disagreement = tid_accepted & (
        anchor.isna() | marker.isna() | ~np.isclose(anchor, marker, rtol=0, atol=1e-09)
    )
    if disagreement.any():
        examples = q.loc[
            disagreement,
            ["subject_id", "trial_id", "temporal_anchor", "marker_start_eye"],
        ]
        raise ValueError(
            f"accepted TID anchor/marker disagreement:\n{examples.head(20)}"
        )
    lux_accepted = q.site.eq("LUX") & q.temporal_eligible.fillna(False).astype(bool)
    mapped = pd.to_numeric(q.mapped_visualization_onset, errors="coerce")
    onset = pd.Series(np.nan, index=q.index, dtype=float)
    onset.loc[lux_accepted] = mapped.loc[lux_accepted]
    onset.loc[tid_accepted] = anchor.loc[tid_accepted]
    valid_rt = q.rt_valid.fillna(False).astype(bool)
    rt = pd.to_numeric(q.rt_analysis, errors="coerce")
    timing_valid = (lux_accepted | tid_accepted) & onset.notna()
    response = pd.Series(np.nan, index=q.index, dtype=float)
    response.loc[timing_valid & valid_rt] = onset + rt
    source = pd.Series("unresolved", index=q.index, dtype=object)
    source.loc[lux_accepted] = "psychopy_image_started_mapped"
    source.loc[tid_accepted] = "all_gaze_user_figure_transition"
    return q.assign(
        local_participant=q.subject_id.str.extract("_sub(\\d+)$")[0],
        Figure_raw=q.stimulus,
        Figure_normalized=q.stimulus,
        user_answer=q.response,
        valid_correctness=q.correctness.notna(),
        valid_rt=valid_rt,
        visualization_onset_eye=onset,
        response_eye=response,
        onset_source=source,
        raw_alignment_method=q.alignment_method,
        clock_assumption=np.where(
            q.site.eq("LUX"), "same_local_recorded_clock", "same_eye_recording_origin"
        ),
        fixation_mapping_valid=q.valid_fixations.ge(0),
        timing_valid=timing_valid,
        n_fixations_full=0,
    )


def filter_release_events(event_df: pd.DataFrame, final_manifest: pd.DataFrame):
    if event_df.empty:
        return (event_df.copy(), event_df.copy(), final_manifest.copy())
    keys = final_manifest[
        [
            "subject_id",
            "trial_id",
            "timing_valid",
            "valid_rt",
            "rt_analysis",
            "visualization_onset_eye",
            "response_eye",
        ]
    ].rename(columns={"trial_id": "event_trial_id"})
    q = event_df.merge(
        keys, on=["subject_id", "event_trial_id"], how="left", validate="many_to_one"
    )
    start = pd.to_numeric(q.time_from_trial_anchor, errors="coerce")
    end = pd.to_numeric(q.fixation_end_from_trial_anchor, errors="coerce")
    rt = pd.to_numeric(q.rt_analysis, errors="coerce")
    base = (
        q.timing_valid.fillna(False)
        & q.valid_rt.fillna(False)
        & start.notna()
        & end.notna()
    )
    before = base & start.lt(-EPS)
    after = base & end.gt(rt + EPS)
    contained = base & ~before & ~after & end.ge(start)
    reason = np.select(
        [~base, before, after, end.lt(start)],
        [
            "missing_valid_timing_or_rt",
            "occurs_before_onset",
            "crosses_or_occurs_after_response",
            "event_end_before_start",
        ],
        default="retained",
    )
    q["event_release_status"] = reason
    release_columns = event_df.columns
    retained = q.loc[contained, release_columns].copy()
    excluded = q.loc[~contained].copy()
    usable = retained.valid_fixation.fillna(False).astype(
        bool
    ) & retained.in_screen.fillna(False).astype(bool)
    counts = retained.loc[usable].groupby(["subject_id", "event_trial_id"]).size()
    final = final_manifest.copy()
    idx = pd.MultiIndex.from_frame(final[["subject_id", "trial_id"]])
    final["n_fixations_full"] = counts.reindex(idx, fill_value=0).to_numpy(dtype=int)
    return (retained, excluded, final)


def build(data_root: Path, output: Path):
    data_root = data_root.resolve()
    output = output.resolve()
    if not data_root.is_dir():
        raise ValueError(f"missing data root: {data_root}")
    if output.exists():
        raise ValueError(f"refusing to overwrite existing output: {output}")
    found: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    source_rows = []
    for p in sorted(data_root.rglob("*")):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        kind = source_kind(p)
        if kind is None:
            continue
        sid = subject_id(p)
        row = dict(
            subject_id=sid or "",
            kind=kind,
            path=str(p),
            sha256=sha(p),
            size_bytes=p.stat().st_size,
        )
        if sid is None:
            row["discovery_status"] = "excluded_missing_site_visualization_identity"
        else:
            found[sid][kind].append(p)
        source_rows.append(row)
    if not found:
        raise ValueError(f"No participant source files found under {data_root}")
    output.mkdir(parents=True)
    pd.DataFrame(source_rows).to_csv(output / "sources.csv", index=False)
    source_df = pd.DataFrame(source_rows)
    if len(source_df):
        source_df["site"] = source_df.subject_id.str.split("_").str[0].str.upper()
        source_df["visualization"] = source_df.subject_id.str.split("_").str[1]
        source_df["is_zip"] = source_df.path.str.lower().str.endswith(".zip")
        has_plain = source_df.loc[
            (source_df.kind == "all_gaze") & ~source_df.is_zip, "subject_id"
        ].drop_duplicates()
        source_df["storage"] = np.where(
            (source_df.kind != "all_gaze") | ~source_df.is_zip,
            "plain CSV",
            np.where(source_df.subject_id.isin(has_plain), "plain CSV", "ZIP-only"),
        )
        source_inventory = (
            source_df.groupby(["site", "visualization", "kind", "storage"])
            .agg(files=("subject_id", "size"), participants=("subject_id", "nunique"))
            .reset_index()
        )
    else:
        source_inventory = pd.DataFrame(
            columns=[
                "site",
                "visualization",
                "kind",
                "storage",
                "files",
                "participants",
            ]
        )
    source_inventory.to_csv(output / "source_inventory.csv", index=False)
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in source_rows:
        if row["subject_id"] and row["kind"] in {"fixation", "all_gaze"}:
            owners[row["kind"], row["sha256"]].add(row["subject_id"])
    manifests: list[dict] = []
    events: list[pd.DataFrame] = []
    marker_rows: list[dict] = []
    diagnostics: list[dict] = []
    failures: list[dict] = []
    subject_ids = sorted(found)
    for num, sid in enumerate(subject_ids, 1):
        (site, vis, _) = sid.split("_")
        site = site.upper()
        files = found[sid]
        participant_dir = output / sid
        participant_dir.mkdir()
        participant_diag = dict(
            subject_id=sid,
            site=site,
            visualization=vis,
            behavior_candidates=len(unique_candidates(files["behavior"])),
            fixation_candidates=len(unique_candidates(files["fixation"])),
            all_gaze_candidates=len(unique_candidates(files["all_gaze"])),
            behavior_source="",
            fixation_source="",
            all_gaze_source="",
            all_gaze_available=False,
            marker_runs=0,
            figure_marker_runs=0,
            mapped_trials=0,
            unresolved_trials=REQUIRED_TRIALS,
            raw_fixation_rows=0,
            assigned_fixation_rows=0,
            valid_fixation_rows=0,
            invalid_fixation_rows=0,
            status="ok",
            diagnostic_reason="",
        )
        try:
            (bp, behavior_selection) = choose_behavior(files["behavior"], site)
            raw_behavior = open_csv(bp, low_memory=False)
            tr = behavior(raw_behavior, site, vis)
            if len(tr) != REQUIRED_TRIALS:
                participant_diag["status"] = "trial_count_failure"
                participant_diag["diagnostic_reason"] = (
                    f"expected_{REQUIRED_TRIALS}_trials_found_{len(tr)}"
                )
            participant_diag["behavior_source"] = str(bp)
            participant_diag["behavior_selection"] = behavior_selection
            fp_candidates = unique_candidates(files["fixation"])
            fp = fp_candidates[0] if len(fp_candidates) == 1 else None
            gp = choose_gaze_candidate(files["all_gaze"])
            duplicate_fix = bool(fp and len(owners["fixation", sha(fp)]) > 1)
            duplicate_gaze = bool(gp and len(owners["all_gaze", sha(gp)]) > 1)
            if fp:
                participant_diag["fixation_source"] = str(fp)
            if gp:
                participant_diag["all_gaze_source"] = str(gp)
            eye = None
            fixation_time_col = ""
            fixation_offset = np.nan
            b_expstart = ""
            eye_start = ""
            if fp and (not duplicate_fix):
                (eye, fixation_time_col) = read_raw_fixations(fp)
                participant_diag["raw_fixation_rows"] = len(eye)
                (fixation_offset, b_expstart, eye_start) = parse_origin_pair(
                    raw_behavior, eye
                )
                participant_diag["fixation_time_header"] = fixation_time_col
                participant_diag["behavior_expStart_raw"] = b_expstart
                participant_diag["eye_recording_start_raw"] = eye_start
                participant_diag["eye_time_monotonic"] = bool(
                    eye["eye_time"].notna().all()
                    and eye["eye_time"].diff().dropna().ge(0).all()
                )
                if not participant_diag["eye_time_monotonic"]:
                    participant_diag["status"] = "eye_time_failure"
                    participant_diag["diagnostic_reason"] = (
                        "nonfinite_or_nonmonotonic_eye_time"
                    )
            elif duplicate_fix:
                participant_diag["status"] = "duplicate_recording_mapping_blocked"
                participant_diag["diagnostic_reason"] = "duplicate_fixation_sha256"
            gaze_runs: list[dict] = []
            gaze_time_col = ""
            if gp and (not duplicate_gaze):
                (gaze_time_col, _) = csv_header(gp)
                gaze_runs = read_marker_runs(gp, sid, site, vis)
                marker_rows.extend(gaze_runs)
                participant_diag["all_gaze_available"] = True
                participant_diag["marker_runs"] = len(gaze_runs)
                participant_diag["figure_marker_runs"] = sum(
                    (r["run_class"] == "FIGURE/STIMULUS" for r in gaze_runs)
                )
            elif duplicate_gaze:
                participant_diag["status"] = "duplicate_recording_mapping_blocked"
                participant_diag["diagnostic_reason"] = "duplicate_all_gaze_sha256"
            mapping = {}
            marker_by_trial = {}
            if (
                site == "TID"
                and gaze_runs
                and (
                    participant_diag["status"] != "duplicate_recording_mapping_blocked"
                )
            ):
                figure_runs = [
                    r for r in gaze_runs if r["run_class"] == "FIGURE/STIMULUS"
                ]
                ordered = tr.copy()
                ordered["presentation_order"] = pd.to_numeric(
                    ordered["order"], errors="coerce"
                )
                ordered = ordered.sort_values(
                    ["presentation_order", "source_row"],
                    kind="stable",
                    na_position="last",
                )
                blocks = [
                    dict(
                        r,
                        stimulus=normalize_image(r["user_raw"]),
                        indices=[r["start_row"]],
                    )
                    for r in figure_runs
                ]
                mapping = align(ordered, blocks, min_anchors=20)
                by_run = {r["run_index"]: r for r in figure_runs}
                for tid, (block, method) in mapping.items():
                    marker = by_run.get(block["run_index"])
                    if marker is not None:
                        marker_by_trial[int(tid)] = (marker, method)
                participant_diag["mapped_trials"] = len(marker_by_trial)
            elif site == "TID":
                participant_diag["diagnostic_reason"] = (
                    participant_diag["diagnostic_reason"]
                    or "missing_or_ambiguous_all_gaze"
                )
            for r in tr.to_dict("records"):
                tid = int(r["trial_id"])
                trial_dir = participant_dir / f"trial_{tid:03d}"
                trial_dir.mkdir()
                raw_idx = int(r["source_row"]) - 2
                raw_behavior.iloc[[raw_idx]].to_csv(
                    trial_dir / "behavior_raw.csv", index=False
                )
                rec = dict(
                    subject_id=sid,
                    participant_id=sid,
                    site=site,
                    visualization=vis,
                    trial_id=tid,
                    source_behavior_row=int(r["source_row"]),
                    stimulus=r["stimulus"],
                    question=r["question"],
                    answer=r["answer"],
                    response=r["response"],
                    correctness=r["correctness"],
                    behavioral_order=r["order"],
                    behavioral_onset=r["behavioral_onset"],
                    visualization_onset_source=r["visualization_onset_source"],
                    response_timestamp=r["response_timestamp"],
                    rt_observed=r["rt_observed"],
                    rt_analysis=r["rt_analysis"],
                    rt_method=r["rt_method"],
                    rt_valid=r["rt_valid"],
                    rt_display_limited=r["rt_display_limited"],
                    rt_frame_adjusted=r["rt_frame_adjusted"],
                    behavior_source=str(bp),
                    fixation_source=str(fp or ""),
                    all_gaze_source=str(gp or ""),
                    alignment_method="unresolved",
                    alignment_quality="unresolved",
                    exclusion_reason="",
                    temporal_eligible=False,
                    temporal_anchor=np.nan,
                    temporal_anchor_type="unavailable",
                    mapped_visualization_onset=np.nan,
                    mapped_visualization_end=np.nan,
                    marker_start_eye=np.nan,
                    marker_end_eye=np.nan,
                    marker_run_index=np.nan,
                    marker_user_raw="",
                    assigned_fixation_rows=0,
                    valid_fixations=0,
                    invalid_fixations=0,
                )
                start = end = anchor = np.nan
                if site == "LUX":
                    onset = numeric(r["behavioral_onset"])
                    if np.isfinite(onset) and np.isfinite(fixation_offset):
                        start = onset + fixation_offset
                        rt = numeric(r["rt_analysis"])
                        duration = rt if np.isfinite(rt) and 0 < rt <= 10 else 10.0
                        end = start + duration
                        anchor = start
                        rec.update(
                            alignment_method="lux_image_started_recorded_clock",
                            alignment_quality="recorded_clock_candidate",
                            mapped_visualization_onset=start,
                            mapped_visualization_end=end,
                            temporal_anchor=start,
                            temporal_anchor_type="recorded_image_started",
                            temporal_eligible=bool(eye is not None and start < end),
                        )
                        if eye is None:
                            rec["exclusion_reason"] = (
                                "missing_or_ambiguous_fixation_source"
                            )
                        elif duplicate_fix:
                            rec["exclusion_reason"] = (
                                "duplicate_recording_mapping_blocked"
                            )
                        else:
                            rec["exclusion_reason"] = (
                                "" if start < end else "invalid_image_started"
                            )
                    else:
                        rec["alignment_quality"] = "missing_image_started_or_clock"
                        rec["exclusion_reason"] = (
                            "missing_image_started_or_recorded_clock"
                        )
                elif tid in marker_by_trial:
                    (marker, method) = marker_by_trial[tid]
                    ix = marker["run_index"]
                    later = [q for q in gaze_runs if q["run_index"] > ix]
                    finish = next(
                        (q for q in later if q["run_class"] == "TRIAL FINISHED"), None
                    )
                    next_fig = next(
                        (q for q in later if q["run_class"] == "FIGURE/STIMULUS"), None
                    )
                    start = marker["start_time_eye"]
                    end = (
                        finish["start_time_eye"]
                        if finish is not None
                        else next_fig["start_time_eye"]
                        if next_fig is not None
                        else marker["end_time_eye"]
                    )
                    anchor = start
                    rec.update(
                        alignment_method="tid_all_gaze_user_figure_transition",
                        alignment_quality="ordered_exact_identity",
                        marker_start_eye=start,
                        marker_end_eye=end,
                        marker_run_index=marker["run_index"],
                        marker_user_raw=marker["user_raw"],
                        temporal_anchor=start,
                        temporal_anchor_type="all_gaze_figure_stimulus_first_sample",
                        temporal_eligible=bool(eye is not None and start < end),
                        exclusion_reason="",
                    )
                elif site == "TID":
                    rec["exclusion_reason"] = (
                        "unmatched_or_ambiguous_user_figure_marker"
                    )
                if eye is not None and np.isfinite(start) and np.isfinite(end):
                    raw_interval = trial_events(
                        eye, start, end, sid, tid, str(fp or ""), anchor
                    )
                    raw_interval.to_csv(trial_dir / "fixations_raw.csv", index=False)
                    raw_interval.to_csv(trial_dir / "fixations_qc.csv", index=False)
                    good = raw_interval[raw_interval["valid_fixation"]].copy()
                    good.to_csv(trial_dir / "fixations.csv", index=False)
                    events.append(raw_interval)
                    rec["assigned_fixation_rows"] = len(raw_interval)
                    rec["valid_fixations"] = int(raw_interval["valid_fixation"].sum())
                    rec["invalid_fixations"] = int(
                        len(raw_interval) - rec["valid_fixations"]
                    )
                    participant_diag["assigned_fixation_rows"] += len(raw_interval)
                    participant_diag["valid_fixation_rows"] += rec["valid_fixations"]
                    participant_diag["invalid_fixation_rows"] += rec[
                        "invalid_fixations"
                    ]
                else:
                    columns = (
                        list(eye.columns) if eye is not None else EMPTY_FIXATION_COLUMNS
                    )
                    write_empty(trial_dir / "fixations_raw.csv", columns)
                    write_empty(trial_dir / "fixations_qc.csv", columns)
                    write_empty(trial_dir / "fixations.csv", columns)
                pd.DataFrame([rec]).to_csv(trial_dir / "trial.csv", index=False)
                manifests.append(rec)
            participant_records = [x for x in manifests if x["subject_id"] == sid]
            participant_diag["mapped_trials"] = int(
                sum(
                    (
                        x["alignment_quality"] != "unresolved"
                        for x in participant_records
                    )
                )
            )
            participant_diag["unresolved_trials"] = (
                REQUIRED_TRIALS - participant_diag["mapped_trials"]
            )
        except Exception as exc:
            participant_diag["status"] = "failure"
            participant_diag["diagnostic_reason"] = f"{type(exc).__name__}: {exc}"
            failures.append(
                {"subject_id": sid, "error": participant_diag["diagnostic_reason"]}
            )
        diagnostics.append(participant_diag)
        print(f"{num}/{len(subject_ids)} {sid}", flush=True)
    manifest_df = pd.DataFrame(manifests)
    marker_df = pd.DataFrame(marker_rows)
    marker_df.to_csv(output / "user_marker_runs.csv", index=False)
    if events:
        event_df = pd.concat(events, ignore_index=True)
    else:
        event_df = pd.DataFrame()
    diag_df = pd.DataFrame(diagnostics)
    diag_df.to_csv(output / "diagnostics.csv", index=False)
    pd.DataFrame(failures, columns=["subject_id", "error"]).to_csv(
        output / "failures.csv", index=False
    )
    if manifest_df.empty:
        raise ValueError(
            f"No trials were constructed. See {output / 'diagnostics.csv'}"
        )
    final_manifest = canonicalize_release_manifest(manifest_df)
    event_df_before = event_df.copy()
    (event_df, excluded_event_df, final_manifest) = filter_release_events(
        event_df, final_manifest
    )
    final_manifest.to_csv(output / "trial_manifest.csv", index=False)
    final_manifest.to_csv(output / "trial_manifest_final.csv", index=False)
    event_df.to_csv(output / "fixation_events.csv", index=False)
    excluded_event_df.to_csv(output / "excluded_fixation_events.csv", index=False)
    diag_df.assign(
        all_gaze_plain_csv=diag_df.all_gaze_source.str.endswith(".csv"),
        all_gaze_zip_only=diag_df.all_gaze_source.str.endswith(".zip"),
    ).to_csv(output / "participant_manifest.csv", index=False)
    marker_df.to_csv(output / "tid_trial_markers.csv", index=False)
    pd.DataFrame(
        [
            {
                "subject_id": r.subject_id,
                "trial_id": r.trial_id,
                "reason": r.exclusion_reason,
            }
            for r in final_manifest.itertuples()
            if r.exclusion_reason
        ]
    ).to_csv(output / "exclusions.csv", index=False)
    diag_df.to_csv(output / "participant_quality_summary.csv", index=False)
    manifest_df.to_csv(output / "alignment_diagnostics.csv", index=False)
    pd.DataFrame(
        [
            {
                "horizon_seconds": t,
                "site": s,
                "trials": int(
                    (
                        (
                            final_manifest.timing_valid
                            if s == "combined"
                            else (final_manifest.site == s)
                            & final_manifest.timing_valid
                        )
                        & final_manifest.valid_rt
                        & (final_manifest.rt_analysis > t)
                    ).sum()
                ),
            }
            for t in range(1, 10)
            for s in ("LUX", "TID", "combined")
        ]
    ).to_csv(output / "temporal_availability_1_9.csv", index=False)
    (output / "cleaner_config.json").write_text(
        json.dumps(
            {
                "lux_onset": "psychopy_image_started_mapped",
                "tid_onset": "all_gaze_user_figure_transition",
                "tid_onset_definition": "first TIME sample in contiguous FIGURE/STIMULUS USER run",
                "rt_valid": "0 < rt_analysis <= 10",
                "fixation_epsilon_seconds": 0.005,
                "raw_data_root": str(data_root),
            },
            indent=2,
        )
    )
    (output / "README.md").write_text(
        "# PERCEIV raw final v6\n\nBuilt from original behavior/fixation files and local all_gaze CSV/ZIP sources. LUX uses mapped PsychoPy image.started. TID uses the first TIME sample of the matched contiguous FIGURE/STIMULUS USER run. No models were run.\n"
    )
    try:
        event_df.to_parquet(output / "fixation_events.parquet", index=False)
        marker_df.to_parquet(output / "all_gaze_user_runs.parquet", index=False)
    except ImportError:
        (output / "parquet_unavailable.txt").write_text(
            "Install pyarrow or fastparquet and rerun to emit parquet tables.\n"
        )
    tid_valid = final_manifest.site.eq("TID") & final_manifest.timing_valid
    lux_valid = final_manifest.site.eq("LUX") & final_manifest.timing_valid
    response_required = final_manifest.timing_valid & final_manifest.valid_rt
    retained_duration = pd.to_numeric(event_df.get("FPOGD"), errors="coerce")
    retained_start = pd.to_numeric(
        event_df.get("time_from_trial_anchor"), errors="coerce"
    )
    retained_end = pd.to_numeric(
        event_df.get("fixation_end_from_trial_anchor"), errors="coerce"
    )
    response_error = (
        pd.to_numeric(final_manifest.response_eye, errors="coerce")
        - pd.to_numeric(final_manifest.visualization_onset_eye, errors="coerce")
        - pd.to_numeric(final_manifest.rt_analysis, errors="coerce")
    )
    checks = {
        "source_rows": len(source_rows),
        "subjects": len(subject_ids),
        "trial_rows": len(manifest_df),
        "expected_trial_rows": len(subject_ids) * REQUIRED_TRIALS,
        "unique_subject_trial_keys": int(
            manifest_df[["subject_id", "trial_id"]].drop_duplicates().shape[0]
        )
        if len(manifest_df)
        else 0,
        "fixation_event_rows_before_response_filter": len(event_df_before),
        "fixation_event_rows": len(event_df),
        "excluded_fixation_event_rows": len(excluded_event_df),
        "excluded_cross_or_after_response_rows": int(
            excluded_event_df.event_release_status.eq(
                "crosses_or_occurs_after_response"
            ).sum()
        ),
        "excluded_cross_or_after_response_valid_inscreen_rows": int(
            (
                excluded_event_df.event_release_status.eq(
                    "crosses_or_occurs_after_response"
                )
                & excluded_event_df.valid_fixation.fillna(False).astype(bool)
                & excluded_event_df.in_screen.fillna(False).astype(bool)
            ).sum()
        ),
        "excluded_cross_or_after_response_affected_trials": int(
            excluded_event_df.loc[
                excluded_event_df.event_release_status.eq(
                    "crosses_or_occurs_after_response"
                ),
                ["subject_id", "event_trial_id"],
            ]
            .drop_duplicates()
            .shape[0]
        ),
        "marker_run_rows": len(marker_df),
        "participant_failures": len(failures),
        "all_gaze_available_subjects": int(diag_df.all_gaze_available.sum()),
        "unresolved_trial_rows": int(
            (manifest_df.alignment_quality == "unresolved").sum()
        )
        if len(manifest_df)
        else 0,
        "lux_image_started_mapped_trials": int(
            (manifest_df.alignment_method == "lux_image_started_recorded_clock").sum()
        )
        if len(manifest_df)
        else 0,
        "tid_marker_mapped_trials": int(
            (
                manifest_df.alignment_method == "tid_all_gaze_user_figure_transition"
            ).sum()
        )
        if len(manifest_df)
        else 0,
        "duplicate_recording_participants": sorted(
            diag_df.loc[
                diag_df.status.eq("duplicate_recording_mapping_blocked"), "subject_id"
            ].tolist()
        ),
        "missing_all_gaze_participants": sorted(
            diag_df.loc[
                ~diag_df.all_gaze_available
                & ~diag_df.status.eq("duplicate_recording_mapping_blocked"),
                "subject_id",
            ].tolist()
        ),
        "trial_count_pass": bool(
            len(manifest_df) == len(subject_ids) * REQUIRED_TRIALS
            and (manifest_df.groupby("subject_id").size() == REQUIRED_TRIALS).all()
        )
        if len(manifest_df)
        else False,
        "unique_trial_keys_pass": bool(
            len(manifest_df)
            == len(manifest_df[["subject_id", "trial_id"]].drop_duplicates())
        )
        if len(manifest_df)
        else False,
        "source_sha256_pass": bool(all((r["sha256"] for r in source_rows))),
        "no_participant_failures": not failures,
        "tid_canonical_onset_populated": int(
            (
                final_manifest.site.eq("TID")
                & final_manifest.timing_valid
                & final_manifest.visualization_onset_eye.notna()
            ).sum()
        ),
        "tid_canonical_response_populated": int(
            (
                final_manifest.site.eq("TID")
                & final_manifest.timing_valid
                & final_manifest.valid_rt
                & final_manifest.response_eye.notna()
            ).sum()
        ),
        "tid_anchor_marker_disagreements": int(
            (
                final_manifest.site.eq("TID")
                & final_manifest.timing_valid
                & ~np.isclose(
                    final_manifest.temporal_anchor,
                    final_manifest.marker_start_eye,
                    rtol=0,
                    atol=1e-09,
                    equal_nan=False,
                )
            ).sum()
        ),
        "retained_events_after_response": int(
            (
                event_df.fixation_end_from_trial_anchor
                > event_df.merge(
                    final_manifest[["subject_id", "trial_id", "rt_analysis"]],
                    left_on=["subject_id", "event_trial_id"],
                    right_on=["subject_id", "trial_id"],
                    validate="many_to_one",
                ).rt_analysis.to_numpy()
                + EPS
            ).sum()
        )
        if len(event_df)
        else 0,
        "zero_fixation_trials": int(final_manifest.n_fixations_full.eq(0).sum()),
        "participants_120_pass": len(subject_ids) == 120,
        "trials_14400_pass": len(final_manifest) == 14400,
        "lux_timing_valid_7200_pass": int(lux_valid.sum()) == 7200,
        "tid_timing_valid_6720_pass": int(tid_valid.sum()) == 6720,
        "total_timing_valid_13920_pass": int(final_manifest.timing_valid.sum())
        == 13920,
        "tid_onset_finite_pass": bool(
            final_manifest.loc[tid_valid, "visualization_onset_eye"].notna().all()
        ),
        "tid_onset_equals_anchor_pass": bool(
            np.allclose(
                final_manifest.loc[tid_valid, "visualization_onset_eye"],
                final_manifest.loc[tid_valid, "temporal_anchor"],
                rtol=0,
                atol=1e-09,
            )
        ),
        "response_finite_pass": bool(
            final_manifest.loc[response_required, "response_eye"].notna().all()
        ),
        "response_equation_pass": bool(
            response_error.loc[response_required].abs().le(1e-08).all()
        ),
        "valid_rt_range_pass": bool(
            final_manifest.loc[final_manifest.valid_rt, "rt_analysis"]
            .between(0, 10, inclusive="right")
            .all()
        ),
        "retained_events_after_response_pass": bool(
            len(event_df) == 0
            or (
                retained_end
                <= event_df.merge(
                    final_manifest[["subject_id", "trial_id", "rt_analysis"]],
                    left_on=["subject_id", "event_trial_id"],
                    right_on=["subject_id", "trial_id"],
                    validate="many_to_one",
                ).rt_analysis.to_numpy()
                + EPS
            ).all()
        ),
        "retained_events_before_onset_pass": bool(
            len(event_df) == 0 or retained_start.ge(-EPS).all()
        ),
        "event_endpoint_order_pass": bool(
            len(event_df) == 0 or retained_end.ge(retained_start).all()
        ),
        "nonnegative_fixation_duration_pass": bool(
            len(event_df) == 0
            or (retained_duration.notna().all() and retained_duration.ge(0).all())
        ),
        "tid_canonical_source_pass": bool(
            final_manifest.loc[tid_valid, "onset_source"]
            .eq("all_gaze_user_figure_transition")
            .all()
        ),
        "lux_canonical_source_pass": bool(
            final_manifest.loc[lux_valid, "onset_source"]
            .eq("psychopy_image_started_mapped")
            .all()
        ),
        "participant_namespace_pass": bool(
            final_manifest.groupby("subject_id")[["site", "visualization"]]
            .apply(lambda x: len(x.drop_duplicates()))
            .le(1)
            .all()
        ),
        "authoritative_source_policy_pass": not any(
            (
                "_beh_lux" in r["path"].lower() or "archive" in r["path"].lower()
                for r in source_rows
            )
        ),
    }
    required_integrity = [k for k in checks if k.endswith("_pass")]
    checks["integrity_pass"] = bool(
        not failures and all((checks[k] for k in required_integrity))
    )
    (output / "integrity_report.json").write_text(json.dumps(checks, indent=2))
    provenance = dict(
        release="perceiv_raw_final_v6",
        data_root=str(data_root),
        output=str(output),
        script_sha256=sha(Path(__file__)),
        source_policy="authoritative raw inputs under data; no generated cleaners or *_beh_lux.csv",
        all_gaze_policy="plain CSV and single-member ZIP CSV are read directly; archives are never extracted into the release",
        lux_policy="PsychoPy image.started mapped by recorded local expStart minus eye TIME(...) header",
        tid_policy="ordered behavior identities mapped to accepted contiguous USER FIGURE/STIMULUS onset transitions",
        raw_behavior_preserved=True,
        raw_fixations_preserved=True,
        temporal_modeling_run=False,
        counts=checks,
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    by_cell = (
        final_manifest.groupby(["site", "visualization"], dropna=False)
        .agg(
            participants=("subject_id", "nunique"),
            trials=("trial_id", "size"),
            mapped=("timing_valid", "sum"),
            valid_fixations=("n_fixations_full", "sum"),
        )
        .reset_index()
        if len(manifest_df)
        else pd.DataFrame()
    )
    lines = [
        "# PERCEIV raw final validation report",
        "",
        "No models were run and existing cleaners were not modified.",
        "",
        f"- Subjects discovered: **{len(subject_ids)}**",
        f"- Trial records written: **{len(manifest_df)}** (expected {len(subject_ids) * REQUIRED_TRIALS})",
        f"- Fixation event rows before response filtering: **{len(event_df_before)}**",
        f"- Fixation event rows written: **{len(event_df)}**",
        f"- Response-crossing/after-response rows excluded: **{checks['excluded_cross_or_after_response_rows']}** ({checks['excluded_cross_or_after_response_valid_inscreen_rows']} valid in-screen events; {checks['excluded_cross_or_after_response_affected_trials']} affected trials)",
        f"- All-gaze marker runs written: **{len(marker_df)}**",
        f"- Participant failures: **{len(failures)}**",
        f"- LUX `image.started` mappings: **{checks['lux_image_started_mapped_trials']}**",
        f"- TID contiguous USER mappings: **{checks['tid_marker_mapped_trials']}**",
        f"- Unresolved TID trial identities: **{checks['unresolved_trial_rows']}**",
        "",
        "## Cell counts",
        "",
    ]
    if len(by_cell):
        lines += [
            "| site | visualization | participants | trials | mapped | valid fixations |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in by_cell.itertuples(index=False):
            lines.append(
                f"| {r.site} | {r.visualization} | {r.participants} | {r.trials} | {r.mapped} | {int(r.valid_fixations)} |"
            )
    lines += ["", "## All-gaze inventory", ""]
    if len(source_inventory):
        lines += [
            "| site | visualization | storage | participants |",
            "|---|---|---|---:|",
        ]
        for r in (
            source_inventory[source_inventory.kind.eq("all_gaze")]
            .groupby(["site", "visualization", "storage"], as_index=False)
            .participants.max()
            .itertuples(index=False)
        ):
            lines.append(
                f"| {r.site} | {r.visualization} | {r.storage} | {r.participants} |"
            )
    lines += [
        "",
        "## Outcome and timing validity",
        "",
        f"- Valid correctness: **{int(final_manifest.valid_correctness.sum())}**; invalid/missing: **{int((~final_manifest.valid_correctness).sum())}**.",
        f"- Valid RT: **{int(final_manifest.valid_rt.sum())}**; invalid: **{int((~final_manifest.valid_rt).sum())}**.",
        f"- Trials with at least one retained valid in-screen fixation: **{int(final_manifest.n_fixations_full.gt(0).sum())}**; zero retained fixations: **{int(final_manifest.n_fixations_full.eq(0).sum())}**.",
        f"- TID canonical onsets populated: **{checks['tid_canonical_onset_populated']}**.",
        f"- TID canonical responses populated: **{checks['tid_canonical_response_populated']}**.",
        f"- TID anchor/marker disagreements: **{checks['tid_anchor_marker_disagreements']}**.",
        f"- TID first-marker mappings: **{checks['tid_marker_mapped_trials']}**; unmatched: **{checks['unresolved_trial_rows']}**.",
    ]
    lines += [
        "",
        "## Integrity checks",
        "",
        "```json",
        json.dumps(checks, indent=2),
        "```",
        "",
        "## Blockers and limits",
        "",
        f"- All-gaze streams were available for {checks['all_gaze_available_subjects']} of {len(subject_ids)} participants.",
        f"- Duplicate recording bytes blocked: {', '.join(checks['duplicate_recording_participants']) or 'none'}.",
        f"- Missing all-gaze streams: {', '.join(checks['missing_all_gaze_participants']) or 'none'}.",
        "- TID onset is the first sample of the matched FIGURE/STIMULUS USER run in the eye-tracker clock (`all_gaze_user_figure_transition`).",
        "",
        "LUX `image.started` is mapped using recorded local-clock metadata. TID `USER` Figure/Stimulus blocks provide the TID device-recorded marker onset; they are not described as PsychoPy image.started.",
    ]
    (output / "validation_report.md").write_text("\n".join(lines) + "\n")
    if failures or not checks["integrity_pass"]:
        raise SystemExit(2)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.data_root, args.output)


run = build
if __name__ == "__main__":
    main()
