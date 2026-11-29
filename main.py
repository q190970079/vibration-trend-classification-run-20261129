"""Vibration trend classification and onset estimation.

Reads one JSON line per case: {"timestamps": [...], "values": [...]}
(elapsed days, strictly increasing; positive amplitudes).
Writes one JSON line per case: {"label": ..., "onset_time": ...}.

Method (log-amplitude space, robust medians throughout):
  1. Drop low "floor" readings logged while inactive (a tight low
     cluster, well below the active level). Glitch timestamps still
     count for the data-sufficiency rules, but glitch values are
     excluded from every level estimate.
  2. Rules A/B: fewer than 15 active readings, or an active span
     under 14 days, is insufficient_data whatever the shape.
  3. A change that persists to the end is a step or a sustained
     rise: a two-constant (step) fit of binned medians is compared
     with a straight-line fit; the step wins only when it fits
     clearly better, which also handles two-stage and slowing rises.
  4. A peak that returns to baseline is a spike when the elevation
     is large, multi-reading and multi-day, with a sustained
     recovery; a brief transient is not a spike.
  5. Rule C: a clear upward departure only at the very end, with
     2-5 elevated readings and under 7 days of tail, is
     insufficient_data (a restart transient, a return to an earlier
     high regime, or a lone glitch does not trigger it).
  6. Anything else is no_change.

Only the Python standard library is used. The program is fully
deterministic: no randomness, no wall-clock, no network.
"""

import bisect
import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LN = math.log


def median(xs):
    """Median of a non-empty sequence (does not mutate the input)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def trimmed_mean(xs, trim=0.1):
    """Mean after dropping the outer `trim` fraction on each side."""
    s = sorted(xs)
    n = len(s)
    k = int(n * trim)
    if n - 2 * k <= 0:
        return sum(s) / n
    core = s[k:n - k] if k else s
    return sum(core) / len(core)


def _pct(sorted_vals, q):
    """q-th percentile (0..1) by nearest rank."""
    n = len(sorted_vals)
    if n == 0:
        return None
    k = min(n - 1, max(0, int(q * n)))
    return sorted_vals[k]


def strip_end_burst(ct, cl):
    """Drop a dense end burst from a reading list.

    The dev series end with a burst of readings packed into the
    final day or two, all at the final level. Left in, they
    overweight the final level in a late window (a third or more
    of it) and skew its mix of operating modes. Returns the
    readings with the trailing pack removed.
    """
    ct = list(ct)
    cl = list(cl)
    while len(ct) >= 5:
        cut = len(ct) - 1
        while cut > 0 and ct[-1] - ct[cut - 1] < 1.0:
            cut -= 1
        if len(ct) - cut >= 5:
            ct = ct[:cut]
            cl = cl[:cut]
        else:
            break
    return ct, cl


def level_pair(vals):
    """(p25, p75) of log values after dropping the top decile.

    The top decile holds a restart transient's decay tail or an
    overshoot, which would otherwise lift the 75th percentile of
    a short window; the bulk of the window (including both
    operating modes) is untouched. Comparing the same two
    percentiles across windows cancels a change in the mix of
    operating levels, which would move the median without any
    real change.
    """
    if not vals:
        return None, None
    s = sorted(vals)
    k = max(3, int(0.9 * len(s)))
    kept = s[:k]
    return _pct(kept, 0.25), _pct(kept, 0.75)


def window_level(vals):
    """Mid-level of a window: the mean of its p25 and p75 (log)."""
    lo, hi = level_pair(vals)
    if lo is None:
        return None
    return 0.5 * (lo + hi)


def split_floor(ts, lv):
    """Split inactive floor readings from active ones.

    Floor readings form a tight cluster far below the active level.
    A first cut at 0.37x the median level finds the floor when there
    is one; the cut is then refined to the geometric mean of the two
    cluster medians. Returns (active_idx, floor_idx) as index lists.
    """
    n = len(lv)
    med = median(lv)
    low = [i for i in range(n) if lv[i] < med - 1.0]
    if not low or len(low) == n:
        return list(range(n)), []
    rest = [i for i in range(n) if lv[i] >= med - 1.0]
    if len(rest) < 4:
        return list(range(n)), []
    floor_med = median([lv[i] for i in low])
    act_med = median([lv[i] for i in rest])
    if act_med - floor_med < 0.5:
        # No clear separation: keep everything active.
        return list(range(n)), []
    thr = 0.5 * (floor_med + act_med)
    active = [i for i in range(n) if lv[i] >= thr]
    floor = [i for i in range(n) if lv[i] < thr]
    if len(active) < 4:
        return list(range(n)), []
    return active, floor


def find_glitches(ta, la):
    """Flag isolated single readings far from both neighbours.

    A glitch deviates strongly from the median of the readings on
    each side while the two sides agree with each other. Genuine
    steps, ramps and multi-reading elevations fail the agreement
    test and are kept. Returns a set of positions into ta/la.
    """
    n = len(la)
    bad = set()
    if n < 5:
        return bad
    dev = LN(2.2)
    agree = LN(1.6)
    for i in range(n):
        left = la[max(0, i - 4):i]
        right = la[i + 1:i + 5]
        if left and right:
            ml = median(left)
            mr = median(right)
            if abs(ml - mr) < agree:
                if (la[i] - ml > dev and la[i] - mr > dev) or (
                    ml - la[i] > dev and mr - la[i] > dev
                ):
                    bad.add(i)
        elif left or right:
            nb = left if left else right
            if len(nb) >= 3:
                m = median(nb)
                spread = max(nb) - min(nb)
                if abs(la[i] - m) > LN(3.0) and spread < LN(1.5):
                    bad.add(i)
    return bad


def time_bins(ts, lv, width):
    """Median log level per time bin; returns [(centre, med, count)]."""
    if not ts:
        return []
    t0 = ts[0]
    buckets = {}
    for t, v in zip(ts, lv):
        k = int((t - t0) // width)
        buckets.setdefault(k, []).append(v)
    out = []
    for k in sorted(buckets):
        vals = buckets[k]
        if len(vals) >= 1:
            out.append((t0 + (k + 0.5) * width, median(vals), len(vals)))
    return out


def post_shape(ct, cl, split_t):
    """Step or rise? Judged on the post-split period alone.

    The post-split readings (from 2 days after the split, so a
    step's own ramp does not count) are binned, each bin's level
    the mean of its p25 and p75, and two models are fitted: a
    constant level (step) and a straight line (rise). A rise wins
    only when the line fits clearly better AND climbs by at least
    0.15 log over the post period. (The climb is measured after
    the transition has settled, so for a saturating rise it is
    only the tail of the total change; scaling the threshold to
    the total change would call such a rise a step.) Returns
    "step", "rise", or None when there is too little post data
    to tell. Returns (shape, slope, intercept) of the fitted
    post line (log level vs time), or (None, None, None) when
    there is too little post data to tell.
    """
    post = [(t, v) for t, v in zip(ct, cl) if t >= split_t + 2.0]
    if len(post) < 8:
        return None
    # Strip a dense end burst (the dev series end with a burst of
    # readings packed into the final day or two, all at the final
    # level): it would otherwise drag the last bin toward the
    # final level and bend the line fit for a rise.
    while len(post) >= 5:
        cut = len(post) - 1
        while cut > 0 and post[-1][0] - post[cut - 1][0] < 1.0:
            cut -= 1
        if len(post) - cut >= 5:
            post = post[:cut]
        else:
            break
    if len(post) < 8:
        return None, None, None
    # Bin the post readings; each bin's level is the mean of its
    # p25 and p75, not its median: with two operating modes a
    # median lands on one mode or the other depending on the mix
    # of readings in the bin, while the p25/p75 mean sits stably
    # between the modes. Bins with too few readings are dropped.
    width = max(6.0, (post[-1][0] - post[0][0]) / 5.0)
    t0 = post[0][0]
    buckets = {}
    for t, v in post:
        buckets.setdefault(int((t - t0) // width), []).append((t, v))
    bins = []
    for k in sorted(buckets):
        vals = buckets[k]
        if len(vals) < 3:
            continue
        lvl = window_level([v for _, v in vals])
        if lvl is None:
            continue
        bins.append((t0 + (k + 0.5) * width, lvl))
    if len(bins) < 3:
        return None, None, None
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    mean = sum(ys) / len(ys)
    sse_const = sum((y - mean) ** 2 for y in ys)
    n = float(len(xs))
    mx = sum(xs) / n
    my = mean
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    inter = my - slope * mx
    sse_line = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    # A rise must also climb between the halves of the post
    # period: a line fitted to a handful of noisy bins can look
    # rising for a flat step (a few bins scattered by operating-
    # level mix), but a step's first and last bins sit at the same
    # level, while a rise's last bins sit clearly above its first.
    halves = None
    if len(bins) >= 4:
        halves = (
            sum(b[1] for b in bins[-2:]) / 2.0
            - sum(b[1] for b in bins[:2]) / 2.0
        )
    if (
        sse_line < 0.5 * sse_const
        and slope * (xs[-1] - xs[0]) >= 0.15
        and halves is not None and halves >= 0.15
    ):
        return "rise", slope, inter
    return "step", slope, inter


def best_step_split(ct, cl, span):
    """Global scan for the single best step location.

    Long windows (a fifth of the span) average over operating-level
    blocks, so the score peaks at the real transition rather than at
    a block boundary. Returns (tau0, score0, first_tau): the best
    split, its score, and the first grid point whose score reaches
    half the best score -- the transition zone starts there, about
    half a window before the best split for a step.
    """
    if len(ct) < 12:
        return None, None, None
    win = max(12.0, span / 5.0)
    step = max(1.0, span / 200.0)
    scores = []
    t = ct[0]
    while t <= ct[-1]:
        i = bisect.bisect_left(ct, t - win)
        j = bisect.bisect_left(ct, t)
        k = bisect.bisect_left(ct, t + win)
        if j - i >= 6 and k - j >= 7:
            scores.append((t, median(cl[j:k]) - median(cl[i:j])))
        t += step
    if not scores:
        return None, None, None
    best_tau, best_score = max(scores, key=lambda s: s[1])
    # First sustained half-score point: the score must stay at or
    # above half the best score for three grid points in a row, so
    # a single noisy window cannot fake an early transition.
    first_tau = None
    for i in range(len(scores) - 2):
        if all(s >= 0.5 * best_score for _, s in scores[i:i + 3]):
            first_tau = scores[i][0]
            break
    return best_tau, best_score, first_tau


def refine_step_onset(ct, cl, lo, hi):
    """Best raw-data split between lo and hi.

    A change-point score: the difference of the pre/post means,
    weighted by sqrt(n_pre * n_post / (n_pre + n_post)). Means
    over all readings on each side average over operating-level
    blocks, and the count weighting keeps the estimate from
    drifting toward the ends; windowed medians jitter too much
    for a small step, and an unweighted global score saturates
    days before the true onset.
    """
    n = len(ct)
    if n < 13:
        return None
    # Prefix sums for O(1) means.
    pref = [0.0]
    for v in cl:
        pref.append(pref[-1] + v)
    step = max(0.5, (hi - lo) / 24.0)
    best = None
    best_score = None
    t = lo
    while t <= hi:
        j = bisect.bisect_left(ct, t)
        n_pre = j
        n_post = n - j
        if n_pre >= 6 and n_post >= 7:
            mean_pre = pref[j] / n_pre
            mean_post = (pref[n] - pref[j]) / n_post
            score = (mean_post - mean_pre) * math.sqrt(
                n_pre * n_post / (n_pre + n_post)
            )
            if best_score is None or score > best_score:
                best_score = score
                best = t
        t += step
    return best


def rise_onset(ct, cl, base, end_level, line=None):
    """First time a 12-day forward median stays clearly above base.

    `line` is the (slope, intercept) of the post-shape line fit
    (log level vs time), when one was fitted; for a small total
    rise it gives the onset directly by back-extrapolation, since
    a forward-median crossing is most of the rise late.

    Window medians are taken on a fixed grid so that "sustained"
    means two overlapping windows in a row, not two readings. The
    threshold sits above the pre-change operating-level band: a
    quarter of the total rise, capped at 0.30 log units. The
    floor is half the total rise (capped at 0.18), so for a small
    rise the threshold stays low enough that the crossing is not
    most of the rise late, while for a large rise a window of
    mostly high-mode readings cannot fake a crossing.
    """
    total = end_level - base
    thr = base + max(min(0.18, 0.5 * total), min(0.30, 0.25 * total))
    win = 12.0
    if len(ct) < 4:
        return None
    span = ct[-1] - ct[0]
    step = max(2.0, span / 45.0)
    starts = []
    s = ct[0]
    while s <= ct[-1] - win:
        i = bisect.bisect_left(ct, s)
        j = bisect.bisect_left(ct, s + win)
        if j - i >= 3:
            starts.append((s, median(cl[i:j])))
        s += step
    for k in range(len(starts) - 1):
        t0, m0 = starts[k]
        t1, m1 = starts[k + 1]
        if m0 > thr and m1 > thr:
            # Refine inside the window: the first time a 6-day
            # forward median clears the threshold is the onset,
            # not the start of the 12-day window that straddles it.
            cand = t0
            for t in ct:
                if t < t0 or t > t0 + win:
                    continue
                j = bisect.bisect_left(ct, t + 6.0)
                i = bisect.bisect_left(ct, t)
                if j - i >= 3 and median(cl[i:j]) > thr:
                    cand = t
                    break
            # A forward median crosses the threshold only after the
            # rise has already climbed partway, so the crossing lags
            # the true onset. When the post period is well described
            # by a straight line in value space (a linear rise),
            # correct for that lag: the crossing time minus the time
            # the fitted line needed to climb from base to the
            # threshold. The line is fitted to binned levels, not
            # raw readings: a single reading jumps between the two
            # operating modes, so a raw fit's residuals are mostly
            # mode noise and its guard never fires, while a bin
            # level averages the modes away. When the line fit is
            # poor (accelerating or saturating rises) the correction
            # is unreliable, so the crossing stands.
            i = bisect.bisect_left(ct, cand)
            bx = []
            by = []
            j = i
            while j < len(ct):
                k = bisect.bisect_left(ct, ct[j] + 6.0)
                if k - j >= 3:
                    lvl = window_level(cl[j:k])
                    if lvl is not None:
                        bx.append(0.5 * (ct[j] + ct[k - 1]))
                        by.append(math.exp(lvl))
                j = k if k > j else j + 1
            if len(bx) >= 3:
                n = float(len(bx))
                mx = sum(bx) / n
                my = sum(by) / n
                sxx = sum((x - mx) ** 2 for x in bx)
                sxy = sum((x - mx) * (y - my) for x, y in zip(bx, by))
                slope = sxy / sxx if sxx > 0 else 0.0
                inter = my - slope * mx
                rms = math.sqrt(
                    sum((y - (inter + slope * x)) ** 2
                        for x, y in zip(bx, by)) / n
                )
                if slope > 0.0 and my > 0.0 and rms / my < 0.08:
                    back = (math.exp(thr) - math.exp(base)) / slope - 3.0
                    if 0.0 < back <= 20.0:
                        cand = max(ct[0], cand - back)
            # Small-rise onset from the shape line: for a small
            # total rise the forward-median crossing is most of
            # the rise late, and no local correction can recover
            # it. The shape line is fitted over the whole post
            # period from near the transition, so back-extrapolating
            # it to just above base lands near the onset. Only for
            # small rises: for a large rise the log curve is
            # concave and the extrapolation overshoots early.
            if line is not None and total < 0.4:
                slope, inter = line
                if slope > 0.0:
                    onset_line = (base + 0.03 - inter) / slope
                    if cand - 25.0 <= onset_line <= cand:
                        cand = onset_line
            # Departure refinement: a forward median crosses the
            # threshold early for a fast rise, because its window
            # already contains post-onset readings. The onset is
            # where the 12-day backward level first leaves the
            # baseline, less half the window. The backward level
            # is the mean of p25 and p75, which sits stably
            # between the two operating modes where a median
            # would land on one mode or the other.
            for t in ct:
                if t < cand:
                    continue
                i = bisect.bisect_left(ct, t - 12.0)
                j = bisect.bisect_left(ct, t)
                if j - i >= 4:
                    lvl = window_level(cl[i:j])
                    if lvl is not None and lvl > base + 0.20:
                        dep = t - 6.0
                        if cand - 2.0 <= dep <= cand + 6.0:
                            cand = dep
                        break
            return cand
    return None


def confirmed(ta, onset):
    """Confirmation rules: >=6 active readings strictly before onset
    spanning >=10 days, and >=7 at/after onset spanning >=14 days."""
    pre = [t for t in ta if t < onset]
    post = [t for t in ta if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def rule_c_insufficient(ta, cl_t, cl_v, base, bins):
    """Rule C: clear upward departure only at the very end.

    The tail holds 2-5 elevated active readings (glitches excluded)
    and the tail is under 7 days by the brief's midpoint measure.
    A restart transient, a return to an earlier high regime, or a
    lone glitch does not trigger it.
    """
    if len(cl_t) < 3:
        return False
    thr = base + LN(1.5)
    # Elevated readings at the very end, walking backwards, allowing
    # a single non-elevated reading (a cycle trough) inside the tail.
    tail = []
    i = len(cl_t) - 1
    gaps = 0
    while i >= 0:
        if cl_v[i] > thr:
            tail.append(i)
        else:
            gaps += 1
            if gaps > 1 or not tail:
                break
        i -= 1
    tail = tail[::-1]
    if len(tail) < 2 or len(tail) > 5:
        return False
    # A return to an earlier high regime: the tail level matches an
    # earlier sustained level (any bin median before the tail).
    tail_med = median([cl_v[j] for j in tail])
    tail_start = cl_t[tail[0]]
    earlier = [m for (c, m, cnt) in bins if c < tail_start - 12.0]
    if earlier and abs(tail_med - max(earlier)) < 0.20:
        return False
    # Restart transient: the tail follows a long inactive gap.
    prev_t = cl_t[tail[0] - 1] if tail[0] > 0 else None
    if prev_t is not None and tail_start - prev_t > 14.0:
        # Elevated readings right after a long gap are a restart
        # transient unless they persist; with <=5 readings they do not
        # confirm a change.
        return False
    # Midpoint measure on full active timestamps (glitches included).
    first_tail_t = cl_t[tail[0]]
    pre_times = [t for t in ta if t < first_tail_t]
    if not pre_times:
        return False
    last_pre = pre_times[-1]
    mid = 0.5 * (last_pre + first_tail_t)
    return (ta[-1] - mid) < 7.0


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    lv = [LN(v) if v > 0 else -30.0 for v in vs]
    order = sorted(range(n), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    lv = [lv[i] for i in order]

    active_idx, _floor = split_floor(ts, lv)
    ta = [ts[i] for i in active_idx]
    la = [lv[i] for i in active_idx]
    n_active = len(ta)
    # Rule A: fewer than 15 active readings.
    if n_active < 15:
        return "insufficient_data", None
    span = ta[-1] - ta[0]
    # Rule B: active span under 14 days.
    if span < 14.0:
        return "insufficient_data", None

    glitch = find_glitches(ta, la)
    ct = [t for k, t in enumerate(ta) if k not in glitch]
    cl = [v for k, v in enumerate(la) if k not in glitch]
    if len(ct) < 8:
        ct, cl = ta, la

    width = max(4.0, span / 20.0)
    bins = [b for b in time_bins(ct, cl, width) if b[2] >= 2]
    if len(bins) < 4:
        bins = time_bins(ct, cl, width)
    if not bins:
        return "no_change", None
    t_start, t_end = ta[0], ta[-1]
    # Levels are read from the burst-stripped series: the end
    # burst would otherwise dominate the late window.
    bt, bl = strip_end_burst(ct, cl)
    early = [v for t, v in zip(bt, bl) if t < t_start + 0.25 * span]
    late = [v for t, v in zip(bt, bl) if t > t_end - 0.15 * span]
    # Levels from matched percentiles: a change in the mix of
    # operating levels moves p25 and p75 in opposite directions and
    # cancels, while a real change moves both the same way.
    e25, e75 = level_pair(early)
    l25, l75 = level_pair(late)
    if e25 is None or l25 is None:
        return "no_change", None
    base = 0.5 * (e25 + e75)
    change = 0.5 * ((l25 - e25) + (l75 - e75))
    end_level = base + change
    base_med = base
    # Peak as the largest clean reading: a fine-bin median dilutes
    # a short spike (its bin mixes spike and baseline readings),
    # and a percentile misses a spike that is only a few readings
    # out of many. Glitches are already removed, and a restart
    # transient tops out below the 0.45 gate.
    peak = max(cl)

    # --- Spike first: a peak that returns to baseline must not be
    # read as a step just because the recovery level sits a little
    # above the early baseline (a long gap can leave the spike's own
    # bins among the last ones). ---
    if peak - base >= 0.45:
        thr = base + LN(1.5)
        # Elevated cluster: maximal run of clean readings above thr,
        # allowing gaps up to 10 days inside the cluster.
        best = None  # (count, span, peak_log, start_t, end_t, idxs)
        run = []

        def _flush(run):
            nonlocal best
            if not run:
                return
            idxs = run
            cnt = len(idxs)
            sp = ct[idxs[-1]] - ct[idxs[0]]
            pk = max(cl[j] for j in idxs)
            if best is None or cnt > best[0]:
                best = (cnt, sp, pk, ct[idxs[0]], ct[idxs[-1]], idxs)

        for i, (t, v) in enumerate(zip(ct, cl)):
            if v > thr:
                if run and t - ct[run[-1]] > 10.0:
                    _flush(run)
                    run = [i]
                else:
                    run.append(i)
            else:
                _flush(run)
                run = []
        _flush(run)
        if best is not None:
            cnt, sp, pk, start_t, end_t, idxs = best
            # Validate against the level just before the cluster, not
            # the early baseline: a high operating-level block after
            # a step is not a spike, however far it sits above the
            # early level.
            pre_vals = [v for t, v in zip(ct, cl)
                        if start_t - 15.0 <= t < start_t]
            local_pre = window_level(pre_vals) if len(pre_vals) >= 4 else base
            # A spike is a brief excursion: its cluster spans a
            # small part of the series. A step's cluster runs to
            # the end of the series and must not pass as a spike.
            if (
                cnt >= 2 and sp >= 1.0 and sp <= 0.4 * span
                and pk - local_pre >= LN(1.8)
            ):
                after = [(t, v) for t, v in zip(ct, cl) if t > end_t]
                if len(after) >= 5:
                    rec = median([v for _, v in after])
                    rec_span = after[-1][0] - after[0][0]
                    # Recovery means the level came back most of the
                    # way toward the pre-spike level from the peak (a
                    # slow drift of the baseline itself is allowed),
                    # not that it landed exactly on the early level.
                    # The bound is tight: a step's post level sits
                    # 0.4+ log above the pre level and must fail it.
                    if (
                        abs(rec - local_pre) < min(0.25, 0.4 * (pk - local_pre))
                        and rec_span >= 5.0
                    ):
                        if confirmed(ta, start_t):
                            return "spike_recovery", round(float(start_t), 4)

    # --- Rule C: tail-only departure, checked before any
    # persistent-change reading: a departure confined to the last
    # few readings is insufficient data, whatever shape the tail
    # happens to trace. The tail walk runs on the burst-stripped
    # series: the dense end burst's readings scatter around the
    # threshold, so a walk on the raw series can count a spurious
    # 2-5 reading tail out of the burst of a confirmed step. ---
    if rule_c_insufficient(ta, bt, bl, base, bins):
        return "insufficient_data", None

    # --- Persistent change to the end: step or sustained rise. ---
    # The shape is judged on the post-split period (a rise keeps
    # climbing after the split, a step does not); the onset then
    # comes from the global step scan, whose long windows average
    # over operating-level blocks.
    if change >= 0.12:
        tau0, step_score, first_tau = best_step_split(ct, cl, span)
        shape = None
        shape_slope = None
        shape_inter = None
        if first_tau is not None:
            # The post-shape test starts half a window after the
            # first half-score point, i.e. just after the true
            # transition, so a step's own jump does not masquerade
            # as a rising line in the bins.
            start = first_tau + max(12.0, span / 5.0) / 2.0 + 2.0
            shape, shape_slope, shape_inter = post_shape(ct, cl, start)
        if (
            shape != "rise"
            and tau0 is not None
            and step_score >= max(0.12, 0.5 * change)
        ):
            onset = refine_step_onset(ct, cl, tau0 - 12.0, tau0 + 12.0)
            if onset is None:
                onset = tau0
            if confirmed(ta, onset):
                return "step_stable", round(float(onset), 4)
        shape_line = (
            (shape_slope, shape_inter)
            if shape_slope is not None else None
        )
        onset = rise_onset(ct, cl, base_med, end_level, line=shape_line)
        if onset is not None and confirmed(ta, onset):
            return "sustained_rise", round(float(onset), 4)
        # An unconfirmed persistent-looking change falls through to
        # no change.

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            f for f in os.listdir(in_dir) if f.endswith(".in")
        )
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"label": label, "onset_time": onset},
                    separators=(",", ":"),
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
