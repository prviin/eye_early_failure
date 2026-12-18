import numpy as np
import pandas as pd

EPS = 0.005
HORIZONS = (1, 2, 3, 4, 5, 7)


def finite(x):
    return pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)


V4_FEATURES = [
    "n_fixations",
    "fixation_rate",
    "duration_total",
    "duration_mean",
    "duration_median",
    "duration_sd",
    "duration_min",
    "duration_max",
    "first_fixation_duration",
    "x_mean",
    "y_mean",
    "x_sd",
    "y_sd",
    "dispersion",
    "bcea_68",
    "scanpath_length",
    "interfixation_distance_mean",
    "interfixation_distance_max",
    "saccade_magnitude_mean",
    "saccade_magnitude_sd",
    "direction_mean_sin",
    "direction_mean_cos",
    "spatial_entropy",
]


def slope(x, y):
    q = pd.DataFrame({"x": finite(x), "y": finite(y)}).dropna()
    return (
        float(np.polyfit(q.x, q.y, 1)[0])
        if len(q) >= 2 and q.x.nunique() > 1
        else np.nan
    )


def subset_stats(g, prefix):
    if g.empty:
        return {
            f"fixation_count_{prefix}": np.nan,
            f"duration_mean_{prefix}": np.nan,
            f"dispersion_{prefix}": np.nan,
            f"saccade_magnitude_{prefix}": np.nan,
        }
    xy = pd.DataFrame({"x": finite(g.FPOGX), "y": finite(g.FPOGY)}).dropna()
    disp = (
        np.sqrt(xy.x.std(ddof=0) ** 2 + xy.y.std(ddof=0) ** 2)
        if len(xy) >= 2
        else np.nan
    )
    return {
        f"fixation_count_{prefix}": float(len(g)),
        f"duration_mean_{prefix}": finite(g.duration).mean(),
        f"dispersion_{prefix}": disp,
        f"saccade_magnitude_{prefix}": finite(g.SACCADE_MAG).mean(),
    }


def enhanced_values(g, h):
    from_v4 = {
        k: 0.0 if k in {"n_fixations", "fixation_rate"} else np.nan for k in V4_FEATURES
    }
    extra = {
        k: np.nan
        for k in [
            "duration_q25",
            "duration_q75",
            "duration_iqr",
            "duration_cv",
            "x_median",
            "y_median",
            "x_q25",
            "x_q75",
            "y_q25",
            "y_q75",
            "x_range",
            "y_range",
            "fixation_duration_slope",
            "fixation_x_slope",
            "fixation_y_slope",
            "saccade_magnitude_slope",
            "first_last_displacement",
            "scanpath_rate",
            "path_efficiency",
            "circular_resultant_length",
        ]
    }
    thirds = {
        f"{a}_{b}": np.nan
        for a in ["fixation_count", "duration_mean", "dispersion", "saccade_magnitude"]
        for b in ["early", "middle", "late"]
    }
    changes = {
        k: np.nan
        for k in [
            "fixation_count_late_minus_early",
            "duration_late_minus_early",
            "dispersion_late_minus_early",
            "saccade_magnitude_late_minus_early",
        ]
    }
    z = {**from_v4, **extra, **thirds, **changes}
    if g.empty:
        return z
    g = g.sort_values("start").copy()
    n = len(g)
    z.update(n_fixations=float(n), fixation_rate=n / h)
    d = finite(g.duration).dropna()
    if len(d):
        (q25, q75) = d.quantile([0.25, 0.75])
        z.update(
            duration_total=d.sum(),
            duration_mean=d.mean(),
            duration_median=d.median(),
            duration_sd=d.std(ddof=0),
            duration_min=d.min(),
            duration_max=d.max(),
            first_fixation_duration=d.iloc[0],
            duration_q25=q25,
            duration_q75=q75,
            duration_iqr=q75 - q25,
            duration_cv=d.std(ddof=0) / d.mean() if d.mean() > 0 else np.nan,
        )
    xy = pd.DataFrame({"x": finite(g.FPOGX), "y": finite(g.FPOGY)}).dropna()
    if len(xy):
        (sx, sy) = (xy.x.std(ddof=0), xy.y.std(ddof=0))
        z.update(
            x_mean=xy.x.mean(),
            y_mean=xy.y.mean(),
            x_median=xy.x.median(),
            y_median=xy.y.median(),
            x_sd=sx,
            y_sd=sy,
            dispersion=np.sqrt(sx * sx + sy * sy),
            x_q25=xy.x.quantile(0.25),
            x_q75=xy.x.quantile(0.75),
            y_q25=xy.y.quantile(0.25),
            y_q75=xy.y.quantile(0.75),
            x_range=xy.x.max() - xy.x.min(),
            y_range=xy.y.max() - xy.y.min(),
        )
        if len(xy) >= 2:
            dist = np.sqrt(np.diff(xy.x) ** 2 + np.diff(xy.y) ** 2)
            path = dist.sum()
            direct = np.hypot(
                xy.x.iloc[-1] - xy.x.iloc[0], xy.y.iloc[-1] - xy.y.iloc[0]
            )
            z.update(
                scanpath_length=path,
                scanpath_rate=path / h,
                interfixation_distance_mean=dist.mean(),
                interfixation_distance_max=dist.max(),
                first_last_displacement=direct,
                path_efficiency=direct / path if path > 0 else np.nan,
            )
            if sx > 0 and sy > 0:
                rho = xy.x.corr(xy.y)
                z["bcea_68"] = (
                    2 * np.pi * 1.14 * sx * sy * np.sqrt(max(0, 1 - rho * rho))
                )
        if len(xy) >= 3:
            hist = np.histogram2d(
                xy.x.clip(0, 1), xy.y.clip(0, 1), bins=5, range=[[0, 1], [0, 1]]
            )[0].ravel()
            p = hist[hist > 0] / hist.sum()
            z["spatial_entropy"] = -(p * np.log2(p)).sum()
    a = finite(g.SACCADE_MAG).dropna()
    if len(a):
        z.update(saccade_magnitude_mean=a.mean(), saccade_magnitude_sd=a.std(ddof=0))
    dr = finite(g.SACCADE_DIR).dropna()
    if len(dr):
        rad = np.deg2rad(dr)
        (ms, mc) = (np.sin(rad).mean(), np.cos(rad).mean())
        z.update(
            direction_mean_sin=ms,
            direction_mean_cos=mc,
            circular_resultant_length=np.hypot(ms, mc),
        )
    z.update(
        fixation_duration_slope=slope(g.start, g.duration),
        fixation_x_slope=slope(g.start, g.FPOGX),
        fixation_y_slope=slope(g.start, g.FPOGY),
        saccade_magnitude_slope=slope(g.start, g.SACCADE_MAG),
    )
    labels = ["early", "middle", "late"]
    for i, label in enumerate(labels):
        z.update(
            subset_stats(
                g[
                    g.start.ge(i * h / 3)
                    & g.start.lt((i + 1) * h / 3 if i < 2 else h + EPS)
                ],
                label,
            )
        )
    for base, out in [
        ("fixation_count", "fixation_count_late_minus_early"),
        ("duration_mean", "duration_late_minus_early"),
        ("dispersion", "dispersion_late_minus_early"),
        ("saccade_magnitude", "saccade_magnitude_late_minus_early"),
    ]:
        (a, b) = (z[f"{base}_early"], z[f"{base}_late"])
        z[out] = b - a if pd.notna(a) and pd.notna(b) else np.nan
    return {k: float(v) if pd.notna(v) else np.nan for (k, v) in z.items()}


def build_features(m, f):
    m = m[m.timing_valid].copy()
    m["trial_key"] = m.subject_id + "::" + m.trial_id.astype(str)
    f = f.copy()
    f["trial_key"] = (
        f.subject_id + "::" + finite(f.event_trial_id).astype("Int64").astype(str)
    )
    f["start"] = finite(f.time_from_trial_anchor)
    f["end"] = finite(f.fixation_end_from_trial_anchor)
    f["duration"] = finite(f.FPOGD)
    f = f[
        f.valid_fixation.fillna(False).astype(bool)
        & f.in_screen.fillna(False).astype(bool)
    ]
    groups = {k: z for (k, z) in f.groupby("trial_key", sort=False)}
    empty = f.iloc[:0]
    rows = []
    for r in m.itertuples():
        g = groups.get(r.trial_key, empty)
        for h in HORIZONS:
            eligible = bool(
                r.valid_rt and np.isfinite(r.rt_analysis) and (r.rt_analysis > h)
            )
            w = g[g.start.ge(-EPS) & g.end.le(h + EPS)]
            if len(w):
                assert w.end.max() <= h + EPS
            rows.append(
                dict(
                    subject_id=r.subject_id,
                    trial_id=int(r.trial_id),
                    trial_key=r.trial_key,
                    site=r.site,
                    visualization=r.visualization,
                    horizon=h,
                    eligible=eligible,
                    correctness=r.correctness if r.valid_correctness else np.nan,
                    remaining_time=r.rt_analysis - h if eligible else np.nan,
                    zero_fixations=w.empty,
                    **enhanced_values(w, h),
                )
            )
    return pd.DataFrame(rows)


FEATURES = list(enhanced_values(pd.DataFrame(), 1))
