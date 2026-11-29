#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.

Method (all work in log10 amplitude, where multiplicative changes are shifts):
  1. Split off inactive "floor" readings: the lowest cluster of log values,
     separated from the rest by a large log gap and far below the median.
     Floor readings are excluded from level estimation but kept as active
     timestamps for rules A/B.
  2. Flag isolated glitches against a local median; exclude them from level
     estimation but keep them for rules A/B.
  3. Track the baseline with a sliding robust level: in each window of
     active, non-glitch readings, split at the largest log gap and take
     the median of the top cluster. That follows the high operating
     level and is immune to the floor/low-level fraction drifting.
  4. Rules A/B (fewer than 15 active readings, or active span < 14 days)
     take precedence and give insufficient_data.
  5. Detect a sustained departure of the level series from the upper
     envelope of its early baseline (cycle peaks sit near that envelope,
     so they cannot trip detection); a candidate is confirmed only if
     the level does not fall back near baseline within the next 14
     days and the post-onset group holds >= 7 readings spanning
     >= 14 days. Classify by post-onset behaviour: keeps rising
     (sustained_rise), flat at a new plateau (step_stable), or peaks
     then returns near baseline (spike_recovery).
  6. With no confirmed change, apply rule C: a clear upward departure
     confined to the last 2-5 elevated readings, starting < 7 days
     before the end, is insufficient_data (a restart transient, a
     return to an earlier high regime, or a lone glitch does not
     trigger it); otherwise no_change.
  7. Onset is refined locally around the detected departure: the
     trailing 3-reading median must exceed the cycle envelope or a
     share of the departure size, and the upper quartile of the
     trailing 7 days must exceed nearly the same level (a full weekly
     cycle cannot lift it, but it still responds fast to a step).
"""

import bisect
import json
import math
import os
import sys


# ---------------------------------------------------------------- utilities

def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def quantile(xs, q):
    """Linear-interpolated quantile of a non-empty list."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma(xs):
    """Robust sigma from the median absolute deviation; 0 if degenerate."""
    if len(xs) < 3:
        return 0.0
    med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


# ---------------------------------------------------------------- pipeline

def floor_threshold(y):
    """Return a log-value threshold; readings at/below it are floor/inactive.

    Scans sorted log values from the bottom up for the first two-step
    gap (skipping one reading, so a couple of stray readings bridging
    the floor/active gap cannot hide the split) of at least 0.18 dex
    with at least two readings below it. It counts as a floor split
    only when (a) the low cluster's median sits far below the active
    level (>= 0.50 dex below the higher of the median and the 75th
    percentile), so a genuine pre-change plateau of a step or
    two-stage rise (which sits much closer to the active level) is
    never mistaken for floor, and (b) the 0.3-dex band just above the
    gap holds a substantial share of the readings (>= 20%): that is
    the active mass, and it keeps a gap inside a wide, drifting floor
    cluster (whose own upper tail is sparse) from being mistaken for
    the boundary. Taking the first such gap from the bottom (rather
    than the largest) keeps a step's inter-plateau gap from hijacking
    the split when a series has both floor and a step.
    Returns None when no floor cluster is found.
    """
    n = len(y)
    if n < 8:
        return None
    ys = sorted(y)
    # Reference level: the higher of the median and the 75th percentile,
    # so a floor that is the majority of readings (median itself is
    # floor) still counts as far below the active level.
    ref = max(median(ys), quantile(ys, 0.75))
    need = max(4, int(0.20 * n))
    limit = int(0.85 * n)
    for i in range(1, max(2, limit) - 1):
        j = min(i + 2, n - 1)
        if ys[j] - ys[i] < 0.18:
            continue
        if median(ys[:i + 1]) > ref - 0.50:
            continue
        hi = ys[j] + 0.30
        cnt = bisect.bisect_right(ys, hi) - (j + 1)
        if cnt < need:
            continue
        return 0.5 * (ys[i] + ys[j])
    return None


def flag_glitches(y):
    """Boolean list: True where a reading is an isolated glitch.

    A reading is a glitch when it deviates by more than 0.45 dex from the
    median of its up-to-6 nearest neighbours (excluding itself) while the
    neighbours themselves are mutually consistent.
    """
    n = len(y)
    out = [False] * n
    for j in range(n):
        lo = max(0, j - 3)
        hi = min(n, j + 4)
        nb = [y[k] for k in range(lo, hi) if k != j]
        if len(nb) < 3:
            continue
        m = median(nb)
        if abs(y[j] - m) > 0.45 and mad_sigma(nb) < 0.20:
            out[j] = True
    return out


def _top_cluster_level(vals):
    """Robust level of one window of log values.

    Splits the window at its largest internal gap (>= 0.25 dex) and keeps
    the top cluster; repeats while the top cluster still splits, provided
    it keeps at least 2 readings. The median of the surviving top cluster
    tracks the high operating level (immune to floor/low-level readings
    sharing the window) while averaging cycles when the window is
    unimodal. A lone high reading is never trusted as a cluster.
    """
    s = sorted(vals)
    while len(s) >= 4:
        best_gap = 0.0
        best_i = -1
        for i in range(len(s) - 1):
            g = s[i + 1] - s[i]
            if g > best_gap:
                best_gap = g
                best_i = i
        if best_gap < 0.25 or len(s) - (best_i + 1) < 2:
            break
        s = s[best_i + 1:]
    return median(s)


def level_series(at, ay):
    """Sliding robust level series over clean active readings.

    Returns (times, levels): one point per clean reading whose +-7 day
    window holds at least 4 readings, the top-cluster level of that
    window, timed at the reading itself. A time window (rather than a
    fixed reading count) averages daily/weekly cycles evenly and never
    bridges a long sampling gap, so a spike cannot smear into a step.
    When too few points survive (very sparse series), falls back to
    windows of the 9 nearest readings.
    """
    n = len(ay)
    if n == 0:
        return [], []
    times = []
    levels = []
    for j in range(n):
        lo = bisect.bisect_left(at, at[j] - 7.0)
        hi = bisect.bisect_right(at, at[j] + 7.0)
        if hi - lo < 4:
            continue
        # stride very dense windows down to 25 evenly spaced readings:
        # the level must cover the full +-7 days (to average cycles),
        # not just the nearest readings
        if hi - lo > 25:
            step = (hi - lo) / 25.0
            win = [ay[lo + int(i * step)] for i in range(25)]
        else:
            win = ay[lo:hi]
        times.append(at[j])
        levels.append(_top_cluster_level(win))
    if len(times) < 6 and n >= 6:
        times = []
        levels = []
        w = 9
        half = w // 2
        for j in range(n):
            lo = max(0, j - half)
            hi = min(n, j + half + 1)
            times.append(at[j])
            levels.append(_top_cluster_level(ay[lo:hi]))
    return times, levels


def _window_quantile(at, ay, t_hi, back_days, q):
    """Quantile q of the readings in [t_hi - back_days, t_hi].

    Strides very dense windows down to 15 evenly spaced readings so the
    cost stays bounded however dense the sampling is.
    """
    lo = bisect.bisect_left(at, t_hi - back_days)
    hi = bisect.bisect_right(at, t_hi)
    if hi - lo <= 0:
        return None
    if hi - lo > 15:
        step = (hi - lo) / 15.0
        vals = [ay[lo + int(i * step)] for i in range(15)]
    else:
        vals = ay[lo:hi]
    return quantile(vals, q)


def trailing_median_onset(at, ay, thr, t_lo, t_hi, guard=True):
    """First time in [t_lo, t_hi] the series has genuinely departed.

    Two conditions must hold at the same reading: the trailing
    3-reading median exceeds thr, and the upper quartile of the
    trailing 7 days also exceeds thr - 0.03 dex. A 7-day window covers
    a full weekly cycle, so its upper quartile cannot be lifted by a
    cycle peak alone, while it still responds within a couple of days
    to an abrupt step (unlike a 7-day median, which lags when the
    post-step readings alternate between operating levels). The
    search is local to the detected departure: a restart transient
    elsewhere in the series must not set the onset. With guard=False
    the second condition is skipped (fallback when the guarded search
    finds nothing: the departure is real, only its timing is fuzzy).
    Returns None when it never crosses in the window.
    """
    for j in range(2, len(ay)):
        if at[j] < t_lo or at[j] > t_hi:
            continue
        if median(ay[j - 2:j + 1]) <= thr:
            continue
        if not guard:
            return at[j]
        wide = _window_quantile(at, ay, at[j], 7.0, 0.75)
        if wide is not None and wide > thr - 0.03:
            return at[j]
    return None


def classify(t, v):
    n = len(t)
    y = [math.log10(x) if x > 0 else -12.0 for x in v]

    # ---- active readings (floor excluded; glitches kept for rules A/B)
    thr = floor_threshold(y)
    active = [i for i in range(n) if thr is None or y[i] > thr]
    if len(active) < 15:
        return "insufficient_data", None
    t_first = t[active[0]]
    t_last = t[active[-1]]
    if t_last - t_first < 14.0:
        return "insufficient_data", None

    at = [t[i] for i in active]
    ay = [y[i] for i in active]
    gl = flag_glitches(ay)
    ct = [at[j] for j in range(len(at)) if not gl[j]]
    cy = [ay[j] for j in range(len(ay)) if not gl[j]]
    if len(ct) < 15:
        return "insufficient_data", None

    lt, lv = level_series(ct, cy)
    m = len(lv)
    # Early baseline: base is the central level, base_hi the upper
    # envelope. Cycle peaks sit near base_hi, so detection thresholds
    # built on it are not tripped by ordinary cycles. Noise is measured
    # from consecutive level differences (point-to-point jitter), which
    # is robust to slow drift, cycles and a start transient.
    k_base = max(3, int(0.30 * m))
    base = median(lv[:k_base])
    base_hi = quantile(lv[:k_base], 0.80)
    diffs = [lv[k + 1] - lv[k] for k in range(min(k_base, m) - 1)]
    sigma = max(0.012, mad_sigma(diffs) / 1.4142) if diffs else 0.015
    early_spread = quantile(lv[2:k_base], 0.90) - quantile(lv[2:k_base], 0.10) \
        if k_base > 4 else 0.0
    cyc = 0.5 * early_spread
    det_thr = max(0.05, 3.5 * sigma, 0.75 * early_spread)

    # ---- scan candidate departures. A cycle peak is rejected by the
    # no-return check: the level must not fall back near baseline
    # within the next 14 days. A candidate is confirmed only with
    # >= 7 clean readings spanning >= 14 days after the refined onset.
    for k in range(2, m - 2):
        if not (lv[k] > base_hi + det_thr
                and lv[k + 1] > base_hi + 0.8 * det_thr
                and lv[k + 2] > base_hi + 0.8 * det_thr):
            continue
        t_on = lt[k]
        conf = [lv[q] for q in range(k, m) if lt[q] <= t_on + 14.0]
        if not conf or median(conf) <= base_hi + 0.8 * det_thr:
            continue
        dips = sum(1 for x in conf if x < base_hi + 0.5 * det_thr)
        if dips > 1:
            continue
        peak = quantile([lv[q] for q in range(k, m)], 0.90)
        # onset threshold: abrupt departures (level jumps from 20% to
        # 80% of its size within 5 days) take a high threshold, so a
        # cycle peak cannot set the onset; gradual rises take a low
        # one, so the slow departure is caught early
        size_hi = peak - base_hi
        fast = False
        if size_hi > 0:
            t20 = None
            t80 = None
            for q in range(max(0, k - 2), m):
                if t20 is None and lv[q] >= base_hi + 0.2 * size_hi:
                    t20 = lt[q]
                if t20 is not None and lv[q] >= base_hi + 0.8 * size_hi:
                    t80 = lt[q]
                    break
            fast = t20 is not None and t80 is not None and t80 - t20 < 5.0
        frac = 0.40 if fast else 0.07
        if fast:
            thr_on = base_hi + max(frac * size_hi, 1.5 * cyc, 0.02)
        else:
            # slow departures: the threshold must clear the cycle
            # peaks as well as a share of the size, so it carries a
            # floor of up to 0.07 dex (capped at a quarter of the size,
            # so a small total rise is not thresholded out of reach)
            thr_on = base_hi + max(min(0.07, 0.25 * size_hi),
                                  1.0 * cyc, 0.02)
        onset = trailing_median_onset(ct, cy, thr_on, t_on - 14.0, t_on + 14.0)
        if onset is None:
            # guarded search found nothing (e.g. the departure sits so
            # close to the series end that no 7-day window fills up):
            # fall back to the unguarded crossing, never to the
            # level-crossing time itself, which can lag the true onset
            # by a full window radius
            onset = trailing_median_onset(ct, cy, thr_on,
                                          t_on - 14.0, t_on + 14.0,
                                          guard=False)
        if onset is None:
            onset = t_on
        onset = min(max(onset, t_first), t_last)
        # end level: median of the level series over the last 10% of
        # the time span (at least the last few points), so a window
        # straddling the departure cannot split the vote
        end_pts = [lv[q] for q in range(m)
                   if lt[q] >= t_last - 0.10 * (t_last - t_first)]
        if len(end_pts) < 3:
            end_pts = lv[-5:] if m >= 5 else lv
        end_level = median(end_pts) if end_pts else lv[-1]
        # confirmation (the generator's confirmed-change rule): the
        # post-onset group must hold >= 7 readings spanning >= 14 days.
        # When the series ends elevated, those must be elevated
        # readings; when it ends recovered (a spike), any post-onset
        # readings count, since the group must show elevation AND
        # recovery. Anchoring 7 days before the refined onset absorbs
        # onset-estimation lag; a tail-only departure (rule C) still
        # cannot manufacture 14 days of elevated readings.
        recovered = end_level - base < max(0.10, 0.50 * (peak - base))
        if recovered:
            post = [j for j in range(len(ct)) if ct[j] >= onset - 7.0]
            ok = len(post) >= 7 and (ct[post[-1]] - ct[post[0]]) >= 14.0
        else:
            elev_all = [j for j in range(len(ct))
                        if ct[j] >= onset - 7.0
                        and cy[j] > base + 0.5 * (peak - base)]
            ok = len(elev_all) >= 7 and \
                (ct[elev_all[-1]] - ct[elev_all[0]]) >= 14.0
        if not ok:
            continue
        span = t_last - onset
        mid_pts = [lv[q] for q in range(m)
                   if onset + 0.25 * span <= lt[q] <= onset + 0.60 * span]
        mid_level = median(mid_pts) if mid_pts else median(conf)
        # spike: peaks well above the end level and ends near baseline
        # ("mostly" recovered allows a modest residual elevation)
        if peak - end_level > max(0.08, 0.35 * (peak - base)) \
                and end_level - base < max(0.10, 0.50 * (peak - base)):
            # require a genuine multi-reading, multi-day elevation
            elev = [j for j in range(len(ct))
                    if onset <= ct[j] <= onset + 14.0
                    and cy[j] > base + 0.5 * (peak - base)]
            if len(elev) >= 3 and ct[elev[-1]] - ct[elev[0]] >= 1.5:
                return "spike_recovery", onset
        # rise: still climbing from mid-post to the end
        if end_level - mid_level > max(0.04, 0.20 * (peak - base)):
            return "sustained_rise", onset
        return "step_stable", onset
    # no confirmed departure: fall through to the rule-C check below.

    # ---- rule C: clear upward departure only at the very end
    elev_thr = max(0.12, 3.5 * sigma, 2.0 * cyc)
    # trailing run of elevated clean readings
    j = len(cy) - 1
    tail = []
    while j >= 0 and cy[j] > base + elev_thr:
        tail.append(j)
        j -= 1
    tail.reverse()
    if 2 <= len(tail) <= 5:
        first_tail = tail[0]
        # last pre-departure ACTIVE timestamp (glitches included, floor
        # excluded): the active reading just before the first elevated one
        t_first_elev = ct[first_tail]
        pre = [a for a in at if a < t_first_elev]
        if pre:
            t_pre = pre[-1]
            mid = 0.5 * (t_pre + t_first_elev)
            if t_last - mid < 7.0:
                # guards: not a restart transient (decaying tail) and not
                # a return to an earlier high regime
                decaying = len(tail) >= 3 and \
                    cy[tail[-1]] < cy[tail[0]] - 0.3 * (cy[tail[0]] - base)
                tail_level = median([cy[k] for k in tail])
                earlier_high = any(
                    lv[k] > tail_level - 0.06
                    for k in range(max(0, int(0.5 * m)))
                    if lt[k] < t_first_elev - 7.0)
                if not decaying and not earlier_high:
                    return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
