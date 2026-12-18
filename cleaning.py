from __future__ import annotations
import ast
import hashlib
import re
from datetime import datetime
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

PATTERN = re.compile("(graph|timeline|distribution)_(lux|tid)_sub_?0*(\\d+)_", re.I)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric(x):
    for _ in range(3):
        if isinstance(x, str):
            try:
                x = ast.literal_eval(x.strip())
            except (ValueError, SyntaxError):
                break
        elif isinstance(x, (list, tuple)) and len(x) == 1:
            x = x[0]
        else:
            break
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def label(x):
    if pd.isna(x):
        return ""
    return re.sub(
        "(\\.(?:png|jpe?g))\\s+\\d+$", "\\1", str(x).strip().replace("\\", "/").lower()
    )


def normalize_behavior_schema(df):
    d = df.copy()
    aliases = {
        "visualization.started": ["visualization.started", "image.started"],
        "visualization.stopped": ["visualization.stopped", "image.stopped"],
        "visualization.ended": [
            "visualization.ended",
            "keypress.rt",
            "keypress.rt_mean",
        ],
        "response.started": ["response.started", "keypress.started"],
        "user_answer": ["user_answer", "keypress.keys", "keypress.keys_raw"],
        "reading_start": ["reading_start", "key_resp_2.started"],
        "reading_end": ["reading_end", "key_resp_2.rt", "key_resp_2.rt_mean"],
        "resting_start": ["resting_start", "key_resp.started"],
        "resting_end": ["resting_end", "key_resp.rt", "key_resp.rt_mean"],
        "routine.started": ["routine.started", "trial.started"],
        "routine.stopped": ["routine.stopped", "trial.stopped"],
    }
    for target, sources in aliases.items():
        if target not in d.columns:
            d[target] = pd.Series(pd.NA, index=d.index, dtype="object")
        source_col = f"{target}_source"
        if source_col not in d.columns:
            d[source_col] = ""
        for src in sources:
            if src not in d.columns:
                continue
            target_missing = d[target].isna() | d[target].astype(str).str.strip().eq("")
            source_available = d[src].notna()
            use = target_missing & source_available
            d.loc[use, target] = d.loc[use, src]
            d.loc[use, source_col] = src
    return d


def response_clock(df):
    required = {"visualization.ended", "routine.stopped"}
    df = normalize_behavior_schema(df)
    if not required.issubset(df.columns):
        return "unknown"
    raw = df["visualization.ended"].map(numeric)
    stopped = df["routine.stopped"].map(numeric)
    if "response.started" in df.columns:
        response_start = df["response.started"].map(numeric)
    else:
        response_start = pd.Series(np.nan, index=df.index)
    if "visualization.started" in df.columns:
        onset = df["visualization.started"].map(numeric)
        response_start = response_start.where(response_start.notna(), onset)
    ok_absolute = raw.notna() & stopped.notna()
    ok_relative = raw.notna() & response_start.notna() & stopped.notna()
    if ok_absolute.sum() < 10:
        return "unknown"
    absolute_score = float(
        (stopped[ok_absolute] - raw[ok_absolute]).between(0, 0.1).mean()
    )
    relative_value = raw + response_start
    relative_score = (
        float(
            (stopped[ok_relative] - relative_value[ok_relative]).between(0, 0.1).mean()
        )
        if ok_relative.sum() >= 10
        else 0.0
    )
    scores = {"absolute": absolute_score, "keyboard_relative": relative_score}
    winner = max(scores, key=scores.get)
    if scores[winner] >= 0.9 and abs(absolute_score - relative_score) >= 0.5:
        return winner
    return "unknown"


def behavior(df, site, vis):
    if not {"Figure", "Question"}.issubset(df):
        raise ValueError("Missing Figure/Question")
    df = normalize_behavior_schema(df)
    selected = df[
        df.Figure.astype(str).str.contains("\\.(?:png|jpe?g)$", case=False, regex=True)
        & df.Question.notna()
    ]
    clock = response_clock(selected)
    rows = []
    for tid, (idx, r) in enumerate(selected.iterrows(), 1):
        onset = numeric(r.get("visualization.started"))
        raw = numeric(r.get("visualization.ended"))
        response = np.nan
        observed = np.nan
        method = "missing_or_unresolved"
        if np.isfinite(onset) and np.isfinite(raw):
            if clock == "absolute":
                response = raw
            elif clock == "keyboard_relative":
                response_start = numeric(r.get("response.started"))
                if not np.isfinite(response_start):
                    response_start = onset
                response = response_start + raw
            if np.isfinite(response):
                observed = response - onset
                method = clock
        elif site == "TID" and np.isfinite(raw):
            observed = raw
            method = "tid_summary_rt"
        analysis = observed
        capped = False
        frame = False
        stop = numeric(r.get("visualization.stopped"))
        if (
            vis == "graph"
            and site == "LUX"
            and (observed > 10)
            and np.isfinite(stop)
            and np.isfinite(response)
        ):
            capped = response > stop
            frame = not capped and observed <= 10.05 and (10 <= stop - onset <= 10.05)
            if capped or frame:
                analysis = 10.0
        answer = numeric(r.get("Answer"))
        key = numeric(r.get("user_answer"))
        valid_answer = all(
            (np.isfinite(v) and v == int(v) and (0 <= v <= 9) for v in (answer, key))
        )
        rows.append(
            dict(
                trial_id=tid,
                source_row=int(idx) + 2,
                stimulus=label(r.Figure),
                question=str(r.Question),
                order=numeric(r.get("order"))
                if np.isfinite(numeric(r.get("order")))
                else float(tid),
                behavioral_onset=onset,
                visualization_onset_source=r.get("visualization.started_source", ""),
                response_timestamp=response,
                rt_observed=observed,
                rt_analysis=analysis,
                rt_method=method,
                rt_display_limited=capped,
                rt_frame_adjusted=frame,
                rt_valid=bool(0 < analysis <= 10),
                correctness=float(answer == key) if valid_answer else np.nan,
                answer=answer,
                response=key,
            )
        )
    return pd.DataFrame(rows)


def subsequence(short, long):
    early = []
    j = 0
    for x in short:
        while j < len(long) and long[j] != x:
            j += 1
        if j == len(long):
            return None
        early.append(j)
        j += 1
    late = []
    j = len(long) - 1
    for x in reversed(short):
        while j >= 0 and long[j] != x:
            j -= 1
        if j < 0:
            return None
        late.append(j)
        j -= 1
    return [(i, a) for (i, (a, b)) in enumerate(zip(early, reversed(late))) if a == b]


def align(trials, bs, min_anchors=20):
    keys = trials.stimulus.tolist()
    bc = Counter(keys)
    base = defaultdict(set)
    for k in keys:
        base[k.rsplit("/", 1)[-1]].add(k)
    usable = []
    for b in bs:
        k = b["stimulus"]
        if k not in bc:
            candidates = base[k.rsplit("/", 1)[-1]]
            if len(candidates) != 1:
                continue
            k = next(iter(candidates))
        usable.append(dict(b, stimulus=k))
    ec = Counter((b["stimulus"] for b in usable))
    matches = {
        int(r.trial_id): (
            next((b for b in usable if b["stimulus"] == r.stimulus)),
            "unique_image_association",
        )
        for r in trials.itertuples()
        if bc[r.stimulus] == 1 and ec[r.stimulus] == 1
    }
    if trials.order.isna().any() or not trials.order.is_unique:
        return matches
    ordered = trials.sort_values("order")
    seq = ordered.stimulus.tolist()
    es = [b["stimulus"] for b in usable]
    anchors = [seq.index(k) for k in es if bc[k] == 1 and ec[k] == 1]
    if len(anchors) < min_anchors or any(
        (a >= b for (a, b) in zip(anchors, anchors[1:]))
    ):
        return matches
    pairs = subsequence(es, seq)
    if pairs is not None:
        pairs = [(bi, ei) for (ei, bi) in pairs]
    else:
        pairs = subsequence(seq, es)
    for bi, ei in pairs or []:
        matches[int(ordered.iloc[bi].trial_id)] = (
            usable[ei],
            "unique_sequence_embedding",
        )
    return matches


def valid_fixations(eye):
    required = ["FPOGS", "FPOGD", "FPOGID", "FPOGX", "FPOGY", "FPOGV"]
    tc = [c for c in eye if c.startswith("TIME(")]
    if len(tc) != 1 or not set(required).issubset(eye):
        raise ValueError("Missing fixation/time fields")
    e = eye.copy()
    for c in required + [tc[0]]:
        e[c] = pd.to_numeric(e[c], errors="coerce")
    e["eye_time"] = e[tc[0]]
    e["fixation_end"] = e.FPOGS + e.FPOGD
    e["valid_fixation"] = (
        np.isfinite(e[required + ["eye_time"]]).all(axis=1)
        & e.FPOGD.gt(0)
        & e.FPOGV.eq(1)
        & ~e.FPOGID.duplicated(keep=False)
        & (e.eye_time - e.fixation_end).abs().le(0.001)
    )
    e["in_screen"] = e.FPOGX.between(0, 1) & e.FPOGY.between(0, 1)
    return e


def parse_behavior_expstart_local(df):
    if "expStart" not in df.columns:
        return (None, "missing_expStart")
    vals = [str(x).strip() for x in df["expStart"].dropna().unique() if str(x).strip()]
    if not vals:
        return (None, "missing_expStart")
    raw = vals[0]
    try:
        v = ast.literal_eval(raw)
        if isinstance(v, (list, tuple)) and len(v) == 1:
            raw = str(v[0]).strip()
    except (ValueError, SyntaxError):
        pass
    m = re.search(
        "(\\d{4}-\\d{2}-\\d{2})\\s+(\\d{2})h(\\d{2})\\.(\\d{2})(?:\\.(\\d+))?", raw
    )
    if m:
        frac = m.group(5) or "0"
        frac = (frac + "000000")[:6]
        try:
            dt = datetime.strptime(
                f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}.{frac}",
                "%Y-%m-%d %H:%M:%S.%f",
            )
            return (dt, raw)
        except ValueError:
            pass
    try:
        ts = pd.to_datetime(raw, errors="raise")
        if isinstance(ts, pd.Timestamp):
            return (ts.to_pydatetime().replace(tzinfo=None), raw)
    except Exception:
        pass
    return (None, raw)


def parse_eye_recording_start_local(eye):
    tc = [c for c in eye.columns if c.startswith("TIME(")]
    if len(tc) != 1:
        return (None, "missing_or_ambiguous_TIME_header")
    raw = tc[0]
    m = re.fullmatch(
        "TIME\\((\\d{4}/\\d{2}/\\d{2} \\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?)\\)", raw
    )
    if not m:
        return (None, raw)
    try:
        return (datetime.strptime(m.group(1), "%Y/%m/%d %H:%M:%S.%f"), raw)
    except ValueError:
        try:
            return (datetime.strptime(m.group(1), "%Y/%m/%d %H:%M:%S"), raw)
        except ValueError:
            return (None, raw)
