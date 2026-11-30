#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case (MAKEFUN_INPUT_DIR/<id>.in holding {"timestamps": [...],
"values": [...]}) and writes MAKEFUN_OUTPUT_DIR/<id>.out holding
{"label": ..., "onset_time": ...}.

Method, following the brief in RULES.txt:
  * Work in log10 space: amplitudes are multiplicative, so a level change
    is an additive shift and noise/cycles stay comparable across scales.
  * Drop low "floor" readings logged while the machine is inactive: in
    sorted log-values the floor cluster is separated from the active
    cluster by a large gap. A split that looks like a genuine regime
    change instead (cleanly time-separated, both sides long, modest gap)
    is not treated as a floor.
  * Rules A/B: fewer than 15 active readings, or an active span under
    14 days, means insufficient_data whatever the shape.
  * Find a departure with a local jump scan over 2-day bins of median
    levels. For each boundary and window (7/14/28 days) compare the
    10th and 90th percentiles of the bin medians before and after: a
    real departure moves the whole envelope (both the low and the high
    operating level), while a change in the mix of recurring operating
    levels moves one end of the envelope only. A candidate needs the
    jump at BOTH ends. Isolated glitches are flagged against a local
    median and excluded from level estimates (they still count as
    active readings for rules A/B); a multi-reading run sharing the
    deviation is a real event, not a glitch, so it is kept.
  * A confirmed change needs >=6 active readings strictly before onset
    spanning >=10 days and >=7 at/after onset spanning >=14 days.
  * The onset is refined first (a hinge/step least-squares fit for
    steps, a sustained level-crossing for rises and spikes) and the
    shape is then decided from segment envelopes around the refined
    onset: a peak that recovers toward the pre level is a spike; a
    level still climbing at the end is a sustained rise; otherwise
    the new level persists and it is a step. A step must also show a
    local jump at the refined onset; a slow rise is exempt from that
    check, since it has almost no local jump where it starts.
  * A short unconfirmed tail departure (2-5 elevated readings, under
    7 days) is rule C and means insufficient_data. A transient that
    decays back, a lone glitch, or a return to an earlier high regime
    is no change. A tail too short to make a scan candidate is found
    directly from the final 14 days.
Only the Python standard library is used. The algorithm is
deterministic and O(n log n).
"""

import json
import math
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def _med(xs):
    return median(xs)


def _quantile(sorted_vals, q):
    """Linear-interpolated q-quantile of an already sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _seg_median(t, y, keep, a, b):
    """Median log-value of kept readings with a <= time < b (None if none)."""
    vals = [y[i] for i in range(len(t)) if keep[i] and a <= t[i] < b]
    return _med(vals) if vals else None


def _floor_active(t, y):
    """True for readings in the active cluster; False for floor readings.

    The largest gap in the sorted log-values separates the low cluster.
    A split is rejected when it looks like a regime change instead of a
    floor: perfectly time-separated, both sides spanning >= 10 days with
    >= 10 readings, and only a modest gap.
    """
    n = len(y)
    active = [True] * n
    if n < 4:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    best_gap, best_k = 0.0, -1
    for k in range(n - 1):
        g = sy[k + 1] - sy[k]
        if g > best_gap:
            best_gap, best_k = g, k
    if best_gap < 0.30 or best_k < 1:
        return active
    low_n = best_k + 1
    # Interleaved recurring operating levels are not a floor: when
    # the low cluster switches back and forth many times and the gap
    # is small, both levels belong to the active series (the envelope
    # test then handles the mix). A genuine floor is time-concentrated.
    thr0 = 0.5 * (sy[best_k] + sy[best_k + 1])
    low = [v <= thr0 for v in y]
    switches = sum(1 for i in range(1, n) if low[i] != low[i - 1])
    if switches > 6 and best_gap < 0.75:
        return active
    if low_n > 0.60 * n:
        # A dominant low cluster is a floor only when it is
        # time-concentrated (a few blocks); interleaved recurring
        # operating levels switch back and forth many times instead.
        if switches > 6:
            return active
    thr = 0.5 * (sy[best_k] + sy[best_k + 1])
    active = [v > thr for v in y]
    lo_t = [t[i] for i in range(n) if not active[i]]
    hi_t = [t[i] for i in range(n) if active[i]]
    if (
        lo_t
        and hi_t
        and max(lo_t) <= min(hi_t)
        and len(lo_t) >= 10
        and len(hi_t) >= 10
        and (max(lo_t) - min(lo_t)) >= 10.0
        and (max(hi_t) - min(hi_t)) >= 10.0
        and best_gap < 0.75
    ):
        return [True] * n
    # A brief high excursion that ends before the series does, with
    # low readings beside it, is a spike or transient, not a floor:
    # the low cluster is the baseline here. (A real floor gap is
    # large; a small gap means the clusters are operating levels.)
    if (
        lo_t
        and hi_t
        and best_gap < 0.75
        and ((max(hi_t) - min(hi_t)) < 14.0 or len(hi_t) < 15)
        and max(hi_t) < max(t) - 1e-9
        and (min(lo_t) < min(hi_t) or max(lo_t) > max(hi_t))
    ):
        return [True] * n
    return active


def _glitch_keep(t, y, active):
    """True for readings usable for level estimates.

    A reading far (>0.6 in log10, about 4x) from the median level of its
    +-5 day neighbourhood is an isolated sensor glitch. Floor readings
    are already excluded by `active` and stay excluded.
    """
    n = len(t)
    keep = [bool(a) for a in active]
    days = {}
    for i in range(n):
        if active[i]:
            days.setdefault(int(math.floor(t[i])), []).append(y[i])
    if not days:
        return keep
    dmed = {d: _med(v) for d, v in days.items()}
    act_idx = [i for i in range(n) if active[i]]
    for pos, i in enumerate(act_idx):
        d = int(math.floor(t[i]))
        neigh = [dmed[dd] for dd in range(d - 5, d + 6) if dd in dmed]
        if not neigh:
            continue
        dev = y[i] - _med(neigh)
        if abs(dev) <= 0.60:
            continue
        # A multi-reading run sharing the deviation is a real event
        # (a spike lasts days), not an isolated glitch: only flag the
        # reading when neither time-adjacent active reading deviates
        # the same way.
        run = False
        for j in (
            act_idx[pos - 1] if pos > 0 else None,
            act_idx[pos + 1] if pos + 1 < len(act_idx) else None,
        ):
            if j is not None:
                dev2 = y[j] - _med(neigh)
                if dev2 * dev > 0 and abs(dev2) > 0.30:
                    run = True
                    break
        if not run:
            keep[i] = False
    return keep


def _grid(t, y, keep):
    """Regular 2-day grid of median bin levels over the kept readings.

    Returns (t0, w, lev, cnt, pre_lev, pre_cell, pre_cnt) where lev[k]
    is the median log-value in cell k (None when empty) and pre_* are
    prefix sums of levels / present-cell counts / reading counts.
    """
    idx = [i for i in range(len(t)) if keep[i]]
    if not idx:
        return None
    t0 = t[idx[0]]
    t1 = t[idx[-1]]
    span = t1 - t0
    w = 2.0
    if span < 20.0:
        w = max(0.5, span / 10.0)
    nb = int(span / w) + 1
    buckets = [[] for _ in range(nb)]
    for i in idx:
        k = int((t[i] - t0) / w)
        if k >= nb:
            k = nb - 1
        buckets[k].append(y[i])
    lev = [None] * nb
    cnt = [0] * nb
    for k, b in enumerate(buckets):
        if b:
            lev[k] = _med(b)
            cnt[k] = len(b)
    pre_lev = [0.0] * (nb + 1)
    pre_cell = [0] * (nb + 1)
    pre_cnt = [0] * (nb + 1)
    for k in range(nb):
        pre_lev[k + 1] = pre_lev[k] + (lev[k] if lev[k] is not None else 0.0)
        pre_cell[k + 1] = pre_cell[k] + (1 if lev[k] is not None else 0)
        pre_cnt[k + 1] = pre_cnt[k] + cnt[k]
    return (t0, w, lev, cnt, pre_lev, pre_cell, pre_cnt)


def _win_mean(pre_lev, pre_cell, a, b):
    """Mean bin level over grid cells [a, b); None when no cell present."""
    if b <= a:
        return None, 0
    s = pre_lev[b] - pre_lev[a]
    c = pre_cell[b] - pre_cell[a]
    return (s / c) if c else None, c


def _sigma(lev):
    """Robust noise scale from successive bin-level differences."""
    diffs = [
        abs(lev[k + 1] - lev[k])
        for k in range(len(lev) - 1)
        if lev[k] is not None and lev[k + 1] is not None
    ]
    if len(diffs) < 3:
        return 0.05
    s = 1.4826 * _med(diffs) / math.sqrt(2.0)
    return min(max(s, 0.015), 0.40)


def _local_jump(t, y, keep, t0):
    """Smallest envelope jump just around t0 (reading-level quantiles).

    Compares the 10th/90th percentiles of kept readings in [t0-14, t0)
    with those in [t0, t0+7) and [t0, t0+14); returns the best (largest)
    of the two smaller jumps. A candidate born from a distant event (a
    wide scan window straddling it) scores near zero here, while a
    genuine local departure scores high.
    """
    pre = sorted(
        y[i] for i in range(len(t)) if keep[i] and t0 - 14.0 <= t[i] < t0
    )
    if len(pre) < 4:
        return 0.0
    best = 0.0
    for days in (7.0, 14.0):
        post = sorted(
            y[i]
            for i in range(len(t))
            if keep[i] and t0 <= t[i] < t0 + days
        )
        if len(post) < 4:
            continue
        jump = min(
            _quantile(post, 0.10) - _quantile(pre, 0.10),
            _quantile(post, 0.90) - _quantile(pre, 0.90),
        )
        if jump > best:
            best = jump
    return best


def _scan_candidates(grid):
    """Boundaries where the whole level envelope jumps up.

    For each boundary and window, the 10th and 90th percentiles of the
    bin medians before and after are compared; the score is the smaller
    of the two jumps, so a departure must move both the low and the
    high operating level. Returns (score, boundary_time) sorted by
    score desc, with candidates closer than 7 days to a stronger one
    removed.
    """
    t0, w, lev, _cnt, _pl, _pc, pre_cnt = grid
    nb = len(lev)
    sig = _sigma(lev)
    raw = []
    for j in range(1, nb):
        tb = t0 + j * w
        for days in (7.0, 14.0, 28.0):
            wn = max(1, int(round(days / w)))
            a0 = max(0, j - wn)
            b1 = min(nb, j + wn)
            pre = sorted(lev[k] for k in range(a0, j) if lev[k] is not None)
            post = sorted(lev[k] for k in range(j, b1) if lev[k] is not None)
            rpre = pre_cnt[j] - pre_cnt[a0]
            rpost = pre_cnt[b1] - pre_cnt[j]
            if len(pre) < 3 or rpre < 4:
                continue
            # A short spike leaves only two post bins (then a gap), so
            # two bins count when they hold enough readings.
            if len(post) < 3 and not (len(post) >= 2 and rpost >= 8):
                continue
            if rpost < 4:
                continue
            score = min(
                _quantile(post, 0.10) - _quantile(pre, 0.10),
                _quantile(post, 0.90) - _quantile(pre, 0.90),
            )
            if score <= 0.07:
                continue
            z = score / (sig * math.sqrt(1.0 / len(pre) + 1.0 / len(post)))
            if z <= 2.0:
                continue
            raw.append((score, tb))
    raw.sort(key=lambda r: -r[0])
    picked = []
    for score, tb in raw:
        if all(abs(tb - p[1]) >= 3.0 for p in picked):
            picked.append((score, tb))
    return picked


def _spike_candidates(grid):
    """Bins that spike above both neighbouring baselines.

    A short spike is invisible to the envelope scan: its post window
    is mostly normal bins, so the post quantiles barely move. Here a
    bin counts when it sits at least 0.15 log above the median bin
    level on both sides (the ~24 days before and after, skipping the
    3 bins nearest the spike itself), so a step or a rise - whose
    post side stays high - never qualifies. Returns (score, bin start
    time), NMS 3 days.
    """
    g0, w, lev, _cnt, _pl, _pc, _pn = grid
    nb = len(lev)
    raw = []
    for k in range(nb):
        if lev[k] is None:
            continue
        pre = sorted(
            lev[j]
            for j in range(max(0, k - 15), max(0, k - 3))
            if lev[j] is not None
        )
        post = sorted(
            lev[j]
            for j in range(min(nb, k + 4), min(nb, k + 16))
            if lev[j] is not None
        )
        if len(pre) < 3 or len(post) < 3:
            continue
        score = lev[k] - max(_med(pre), _med(post))
        if score <= 0.15:
            continue
        raw.append((score, g0 + k * w))
    raw.sort(key=lambda r: -r[0])
    picked = []
    for score, tb in raw:
        if all(abs(tb - p[1]) >= 3.0 for p in picked):
            picked.append((score, tb))
    return picked


def _peak(grid, t0):
    """Highest 7-day window mean at/after t0, with its centre time."""
    g0, w, lev, _cnt, pre_lev, pre_cell, _pc = grid
    nb = len(lev)
    wn = max(1, int(round(7.0 / w)))
    best, best_t = None, None
    j0 = max(0, int((t0 - g0) / w))
    for j in range(j0, nb):
        b1 = min(nb, j + wn)
        m, c = _win_mean(pre_lev, pre_cell, j, b1)
        if m is None or c < 2:
            continue
        if best is None or m > best:
            best = m
            best_t = g0 + (j + 0.5 * wn) * w
    return best, best_t


def _refine_hinge(tw, yw, t0):
    """Best onset in a window around t0 by hinge/step least squares.

    Models (2 parameters each): a step (flat, then a new flat level) and
    a hinge (flat, then rising linearly). Returns the onset as the
    midpoint between the straddling readings, or t0 when no fit applies.
    """
    m = len(tw)
    if m < 6:
        return t0
    py = [0.0] * (m + 1)
    py2 = [0.0] * (m + 1)
    pt = [0.0] * (m + 1)
    pt2 = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    for i in range(m):
        py[i + 1] = py[i] + yw[i]
        py2[i + 1] = py2[i] + yw[i] * yw[i]
        pt[i + 1] = pt[i] + tw[i]
        pt2[i + 1] = pt2[i] + tw[i] * tw[i]
        pty[i + 1] = pty[i] + tw[i] * yw[i]

    def sse(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = py[b] - py[a]
        s2 = py2[b] - py2[a]
        return max(s2 - s * s / n, 0.0)

    best_sse, best_tau = None, None
    for j in range(2, m - 1):
        tau = tw[j]
        step_sse = sse(0, j) + sse(j, m)
        npre = j
        l0 = (py[j] - py[0]) / npre
        npost = m - j
        st = pt[m] - pt[j]
        st2 = pt2[m] - pt2[j]
        sty = pty[m] - pty[j]
        sy = py[m] - py[j]
        u = st - npost * tau
        u2 = st2 - 2.0 * tau * st + npost * tau * tau
        uv = (sty - tau * sy) - l0 * u
        sy02 = (py2[m] - py2[j]) - 2.0 * l0 * sy + npost * l0 * l0
        if u2 > 1e-12:
            b = uv / u2
            if b < 0.0:
                b = 0.0
            hinge_post = max(sy02 - b * b * u2, 0.0)
        else:
            hinge_post = sy02
        hinge_sse = sse(0, j) + hinge_post
        s = step_sse if step_sse <= hinge_sse else hinge_sse
        if best_sse is None or s < best_sse:
            best_sse, best_tau = s, 0.5 * (tw[j - 1] + tw[j])
    if best_tau is None:
        return t0
    return best_tau


def _refine_spike(t, y, keep, t0, lo, hi):
    """Onset of a spike: midpoint around the first sustained elevation.

    The threshold runs from the high end of the pre envelope to the
    high end of the peak envelope, so a recurring high operating level
    below the spike cannot trigger it (a median pre level would sit
    at the low operating level and let ordinary high readings fire).
    Returns None when no sustained elevation is found.
    """
    thr = lo + 0.6 * (hi - lo)
    idx = [i for i in range(len(t)) if keep[i] and t[i] >= t0 - 14.0]
    for pos, i in enumerate(idx):
        if y[i] <= thr:
            continue
        sustained = False
        for k in idx[pos + 1 : pos + 4]:
            if t[k] - t[i] <= 3.0 and y[k] > thr:
                sustained = True
                break
        if not sustained:
            continue
        prev = [j for j in range(len(t)) if keep[j] and t[j] < t[i]]
        if not prev:
            return t[i]
        return 0.5 * (t[prev[-1]] + t[i])
    return None


def _refine_rise(t, y, keep, hint):
    """Onset of a gradual rise: first sustained reading-level crossing.

    The threshold sits 1.5 robust noise scales above the pre-change
    level, and never less than 0.08 log above it, so a quiet pre
    stretch cannot set a threshold inside the noise. The onset is the
    midpoint around the first reading above it that starts a run with
    at least 2 of the next readings within 3 days also above it, so a
    pre-change noise cluster cannot trigger it (a genuine rise stays
    above the threshold once it crosses). A hinge fit places the kink
    too early on a noisy gradual rise, so this crossing is used for
    rises instead. Returns `hint` when no sustained crossing is found.
    """
    n = len(t)
    pre = [y[i] for i in range(n) if keep[i] and hint - 45.0 <= t[i] < hint - 7.0]
    if len(pre) < 4:
        pre = [y[i] for i in range(n) if keep[i] and t[i] < hint]
    if not pre:
        return hint
    med = _med(pre)
    sig = 1.4826 * _med([abs(v - med) for v in pre])
    thr = med + max(0.08, 1.5 * sig)
    idx = [i for i in range(n) if keep[i] and t[i] >= hint - 30.0]
    for pos, i in enumerate(idx):
        if y[i] <= thr:
            continue
        nxt = [k for k in idx[pos + 1 : pos + 6] if t[k] - t[i] <= 3.0]
        if len(nxt) >= 2 and sum(1 for k in nxt if y[k] > thr) >= 2:
            prev = [j for j in range(n) if keep[j] and t[j] < t[i]]
            if not prev:
                return t[i]
            return 0.5 * (t[prev[-1]] + t[i])
    return hint


def _seg_q(t, y, keep, a, b):
    """(10th, 90th) percentiles of kept log-values with a <= time < b."""
    vals = sorted(y[i] for i in range(len(t)) if keep[i] and a <= t[i] < b)
    if not vals:
        return (None, None)
    return (_quantile(vals, 0.10), _quantile(vals, 0.90))


def _shape_levels(t, y, keep, grid, onset):
    """Segment levels around an onset.

    Returns (l_pre, l_early, l_late, peak, peak_t, pre_q, early_q,
    late_q, peak_q): medians for onset refinement, and (10th, 90th)
    percentile envelopes for shape decisions, which a change in the
    mix of operating levels cannot fake. l_early is measured after
    the transition ([onset+7, onset+21)), so a finite ramp does not
    drag it down; peak_q covers the readings in the 4 days from the
    highest 2-day bin at or after the onset, so a short spike fills
    the window while a recurring high level only fills part of it.
    """
    n = len(t)
    t_end = max(t[i] for i in range(n) if keep[i])
    l_pre = _seg_median(t, y, keep, onset - 30.0, onset)
    if l_pre is None:
        pre = [y[i] for i in range(n) if keep[i] and t[i] < onset]
        l_pre = _med(pre) if pre else 0.0
    l_early = _seg_median(t, y, keep, onset + 7.0, onset + 21.0)
    if l_early is None:
        l_early = _seg_median(t, y, keep, onset, onset + 14.0)
    if l_early is None:
        l_early = l_pre
    l_late = _seg_median(t, y, keep, t_end - 14.0, t_end + 1e-9)
    if l_late is None:
        l_late = l_early
    peak, peak_t = _peak(grid, onset)
    if peak is None:
        peak = l_early
    pre_q = _seg_q(t, y, keep, onset - 30.0, onset)
    if pre_q[0] is None:
        pre_q = (l_pre, l_pre)
    early_q = _seg_q(t, y, keep, onset + 7.0, onset + 21.0)
    if early_q[0] is None:
        early_q = _seg_q(t, y, keep, onset, onset + 14.0)
    if early_q[0] is None:
        early_q = pre_q
    late_q = _seg_q(t, y, keep, t_end - 14.0, t_end + 1e-9)
    if late_q[0] is None:
        late_q = early_q
    # peak_q covers the readings in the 4 days from the single highest
    # 2-day bin at/after the onset: a short spike fills that window,
    # while a recurring high level only fills part of it, so the
    # window's low end stays near the pre level for a mix change.
    g0, w, lev = grid[0], grid[1], grid[2]
    best_k, best_v = None, None
    for k in range(len(lev)):
        if lev[k] is None or g0 + k * w < onset:
            continue
        if best_v is None or lev[k] > best_v:
            best_v, best_k = lev[k], k
    if best_k is None:
        peak_q = early_q
    else:
        peak_q = _seg_q(t, y, keep, g0 + best_k * w, g0 + best_k * w + 4.0)
        if peak_q[0] is None:
            peak_q = early_q
    return l_pre, l_early, l_late, peak, peak_t, pre_q, early_q, late_q, peak_q


def _is_spike(t, y, keep, grid, onset):
    """True when the departure peaks and then recovers.

    The peak run is the readings at/after the onset sitting more
    than 0.10 log above the pre high envelope: that clears the top
    of a recurring high operating level, so only a genuine spike
    (or a step's overshoot) qualifies. The run's envelope must rise
    at both ends above the pre envelope, then fall back: the late
    envelope sits well below the run's envelope, and its high end
    has recovered most of the way toward the pre level. A step's
    brief overshoot does not fall far enough to count.
    """
    n = len(t)
    _lp, _le, _ll, _pk, peak_t, pre_q, _eq, late_q, _pq = _shape_levels(
        t, y, keep, grid, onset
    )
    t_end = max(t[i] for i in range(n) if keep[i])
    if peak_t is None or peak_t >= t_end - 14.0 + 7.0:
        return False
    thr_hi = pre_q[1] + 0.10
    # The run looks back 14 days from the candidate: a scan boundary
    # can sit after the spike started, and the early spike readings
    # belong to the run. It is the compact cluster around the highest
    # reading: stray highs separated by more than 2 days do not
    # belong to it, and a gap over 2 days inside it means the peak
    # readings are scattered, not a sustained elevation.
    above = [
        i
        for i in range(n)
        if keep[i] and t[i] >= onset - 14.0 and y[i] > thr_hi
    ]
    if len(above) < 2:
        return False
    k = max(range(len(above)), key=lambda j: y[above[j]])
    lo = k
    while lo > 0 and t[above[lo]] - t[above[lo - 1]] <= 2.0:
        lo -= 1
    hi = k
    while hi + 1 < len(above) and t[above[hi + 1]] - t[above[hi]] <= 2.0:
        hi += 1
    run = above[lo:hi + 1]
    if len(run) < 2:
        return False
    ev = sorted(y[i] for i in run)
    run_q = (_quantile(ev, 0.10), _quantile(ev, 0.90))
    rise10 = run_q[0] - pre_q[0]
    rise90 = run_q[1] - pre_q[1]
    if min(rise10, rise90) <= 0.10:
        return False
    drop10 = run_q[0] - late_q[0]
    drop90 = run_q[1] - late_q[1]
    # Both ends must fall back at least a little, and at least one end
    # must fall a lot: a spike's low end collapses to baseline even
    # when its high end sits close to a recurring high level.
    if min(drop10, drop90) <= 0.05 or max(drop10, drop90) <= 0.12:
        return False
    if late_q[1] - pre_q[1] >= 0.6 * rise90:
        return False
    # The run's span is bracketed by the normal readings around it:
    # with sparse sampling the first-to-last peak reading understates
    # a multi-day elevation by a sampling interval on each side.
    first = min(t[i] for i in run)
    last = max(t[i] for i in run)
    before = [t[i] for i in range(n) if keep[i] and t[i] < first and y[i] <= thr_hi]
    after = [t[i] for i in range(n) if keep[i] and t[i] > last and y[i] <= thr_hi]
    start = max(before) if before else min(t[i] for i in range(n) if keep[i])
    end = min(after) if after else t_end
    return end - start >= 2.0


def _confirmed(t, active, onset):
    """The brief's confirmation rules for a change at `onset`."""
    n = len(t)
    pre = [i for i in range(n) if active[i] and t[i] < onset]
    post = [i for i in range(n) if active[i] and t[i] >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if (max(t[i] for i in pre) - min(t[i] for i in pre)) < 10.0:
        return False
    if (max(t[i] for i in post) - min(t[i] for i in post)) < 14.0:
        return False
    return True


def _evaluate(t, y, active, keep, grid, t0):
    """Evaluate one candidate onset.

    Refines the onset first, then decides the shape from segment
    envelopes around the refined onset. Returns (shape, onset) or
    (None, None) when the candidate is not a confirmed change.
    """
    n = len(t)
    if not _confirmed(t, active, t0):
        return (None, None)
    l_pre, _le, _ll, peak, _pt, pre_q, _eq, _lq, peak_q = _shape_levels(
        t, y, keep, grid, t0
    )
    # Spike first: its onset comes from a level crossing. The spike
    # test runs before the envelope check because a brief spike does
    # not move the peak window's low end (it shares the window with
    # normal readings), so the envelope check would reject it.
    if _is_spike(t, y, keep, grid, t0):
        onset = _refine_spike(t, y, keep, t0, pre_q[1], peak_q[1])
        if onset is None:
            return (None, None)
        if _confirmed(t, active, onset) and _is_spike(t, y, keep, grid, onset):
            return ("spike_recovery", onset)
        # The refined onset is the spike's location; if it does not
        # re-check, the candidate was a phantom, not the spike.
        return (None, None)
    if min(peak_q[0] - pre_q[0], peak_q[1] - pre_q[1]) <= 0.05:
        return (None, None)
    # Otherwise refine with the hinge/step fit, then decide the shape
    # around the refined onset (a wide scan window can sit well away
    # from the true change, which would corrupt the segment levels).
    win = [i for i in range(n) if keep[i] and t0 - 45.0 <= t[i] <= t0 + 45.0]
    onset = _refine_hinge([t[i] for i in win], [y[i] for i in win], t0)
    if win and (onset - t[win[0]] < 3.0 or t[win[-1]] - onset < 3.0):
        win2 = [i for i in range(n) if keep[i] and t0 - 90.0 <= t[i] <= t0 + 90.0]
        if len(win2) > len(win):
            onset = _refine_hinge([t[i] for i in win2], [y[i] for i in win2], t0)
    if not _confirmed(t, active, onset):
        return (None, None)
    l_pre2, _le2, _ll2, peak2, _pt2, pre_q2, early_q2, late_q2, peak_q2 = (
        _shape_levels(t, y, keep, grid, onset)
    )
    if min(peak_q2[0] - pre_q2[0], peak_q2[1] - pre_q2[1]) <= 0.05:
        return (None, None)
    if _is_spike(t, y, keep, grid, onset):
        onset_s = _refine_spike(t, y, keep, onset, pre_q2[1], peak_q2[1])
        return ("spike_recovery", onset_s if onset_s is not None else onset)
    if min(late_q2[0] - early_q2[0], late_q2[1] - early_q2[1]) > 0.08:
        # Still climbing at the end: a rise, whose onset a hinge fit
        # places too early on a noisy gradual curve, so re-localise it
        # with a sustained reading-level crossing.
        onset_r = _refine_rise(t, y, keep, onset)
        if _confirmed(t, active, onset_r):
            return ("sustained_rise", onset_r)
        return ("sustained_rise", onset)
    # A step's new level must persist to the end at both envelope ends:
    # a mix drift that only moved the best bin does not count.
    if min(late_q2[0] - pre_q2[0], late_q2[1] - pre_q2[1]) <= 0.05:
        return (None, None)
    # A step must be local to the refined onset: a candidate born from
    # a distant event (a wide scan window straddling it) fails here,
    # while a small genuine step passes at its true onset. Rises are
    # exempt: a slow rise has almost no local jump at its onset.
    if _local_jump(t, y, keep, onset) <= 0.05:
        return (None, None)
    return ("step_stable", onset)


def _tail_decision(t, y, active, keep, t0):
    """Decide an unconfirmed departure: insufficient or no change.

    Rule C: 2-5 elevated readings at the very end, tail time under
    7 days. A transient that decays back, a lone glitch, or a return
    to an earlier high regime is no change instead.
    """
    n = len(t)
    l_pre = _seg_median(t, y, keep, t0 - 30.0, t0)
    if l_pre is None:
        return "no_change"
    post = [i for i in range(n) if keep[i] and t[i] >= t0]
    if not post:
        return "no_change"
    l_post = _med([y[i] for i in post[: max(1, len(post) // 2)]]) if post else l_pre
    jump = l_post - l_pre
    if jump <= 0.05:
        return "no_change"
    thr = l_pre + 0.5 * jump
    elev = [i for i in post if y[i] > thr]
    if len(elev) <= 1:
        return "no_change"  # a lone glitch
    t_end = max(t[i] for i in range(n) if active[i])
    # Recovered long before the end: a mid-series transient.
    if t_end - max(t[i] for i in elev) > 7.0:
        return "no_change"
    # Decayed back to baseline by the end: a restart transient.
    last3 = sorted((i for i in range(n) if keep[i]), key=lambda i: t[i])[-3:]
    if last3 and abs(_med([y[i] for i in last3]) - l_pre) <= 0.10:
        return "no_change"
    # Return to an earlier high regime: the tail level matches the
    # level of the first fifth of the series.
    t_first = min(t[i] for i in range(n) if active[i])
    l_first = _seg_median(
        t, y, keep, t_first, t_first + 0.2 * (t_end - t_first) + 1e-9
    )
    l_tail = _med([y[i] for i in elev])
    if l_first is not None and abs(l_tail - l_first) <= 0.12:
        return "no_change"
    # Rule C is a 2-5 reading tail departure; a long elevated run is a
    # real departure this solver failed to confirm, not rule C.
    if len(elev) > 5 or max(t[i] for i in elev) - min(t[i] for i in elev) >= 14.0:
        return "no_change"
    return "insufficient_data"


def _tail_departure(t, y, keep):
    """Start time of an elevated tail, or None.

    The base level is the median of kept readings ending 14 days
    before the end; the tail is the final 14 days. Returns the first
    elevated reading's time when at least 2 tail readings sit more
    than 0.15 log above the base with two of them within 3 days of
    each other, so scattered noise cannot trigger it. This is how a
    rule C tail is found when it is too short to make a scan candidate.
    """
    n = len(t)
    t_end = max(t[i] for i in range(n) if keep[i])
    base = [y[i] for i in range(n) if keep[i] and t[i] < t_end - 14.0]
    if len(base) < 6:
        return None
    l_base = _med(base)
    elev = [
        t[i]
        for i in range(n)
        if keep[i] and t[i] >= t_end - 14.0 and y[i] > l_base + 0.15
    ]
    if len(elev) < 2:
        return None
    for a, b in zip(elev, elev[1:]):
        if b - a <= 3.0:
            return a
    return None


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return ("insufficient_data", None)
    y = [math.log10(v) if v > 0 else -12.0 for v in vs]
    active = _floor_active(ts, y)
    n_active = sum(1 for a in active if a)
    if n_active < 15:
        return ("insufficient_data", None)
    t_act = [ts[i] for i in range(n) if active[i]]
    if max(t_act) - min(t_act) < 14.0:
        return ("insufficient_data", None)
    keep = _glitch_keep(ts, y, active)
    grid = _grid(ts, y, keep)
    if grid is None:
        return ("no_change", None)
    cands = _scan_candidates(grid)
    for score, tb in _spike_candidates(grid):
        if all(abs(tb - c[1]) >= 3.0 for c in cands):
            cands.append((score, tb))
    # Earliest confirmed change wins (onset is the first departure).
    for _score, t0 in sorted(cands, key=lambda c: c[1]):
        shape, onset = _evaluate(ts, y, active, keep, grid, t0)
        if shape is not None:
            lo, hi = ts[0], ts[-1]
            onset = min(max(onset, lo), hi)
            return (shape, round(onset, 4))
    # No confirmed change: an unconfirmed tail departure may be rule C.
    if cands:
        _score, t0 = max(cands, key=lambda c: c[0])
        return (_tail_decision(ts, y, active, keep, t0), None)
    # No scan candidate at all: a rule C tail is too short to make one.
    t_tail = _tail_departure(ts, y, keep)
    if t_tail is not None:
        return (_tail_decision(ts, y, active, keep, t_tail), None)
    # Trend fallback: a slow rise no local jump caught.
    lev_med = [lv for lv in grid[2] if lv is not None]
    if len(lev_med) >= 10:
        k = max(1, len(lev_med) // 5)
        early = _med(lev_med[:k])
        late = _med(lev_med[-k:])
        if late - early > 0.25:
            tw = [ts[i] for i in range(n) if keep[i]]
            yw = [y[i] for i in range(n) if keep[i]]
            onset = _refine_hinge(tw, yw, ts[0] + 0.5 * (ts[-1] - ts[0]))
            return ("sustained_rise", round(min(max(onset, ts[0]), ts[-1]), 4))
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return 1
    name = names[0]
    stem = name[: -len(".in")]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(v) for v in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    if label not in CHANGES:
        onset = None
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
