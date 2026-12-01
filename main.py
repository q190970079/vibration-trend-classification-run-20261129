"""Vibration trend classification and onset estimation.

Reads JSON cases ({"timestamps": [...], "values": [...]}) from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON answer
({"label": ..., "onset_time": ...}) per case to MAKEFUN_OUTPUT_DIR
(default /output). Deterministic; Python standard library only.

Method outline:
  * Work in log space (amplitudes are multiplicative).
  * Separate low inactive ("floor") readings from active readings by
    the largest gap in the sorted log values, with a guard so that a
    genuine early baseline below a later step is not discarded.
  * Apply the insufficient-data rules on the active readings.
  * Summarise active readings in adaptive equal-count time bins
    (median log value per bin), which suppresses isolated glitches
    and averages recurring operating levels.
  * Compare constant / step / rise / spike models over candidate
    onsets with a Huber-robust weighted fit; candidate onsets must
    leave enough active readings and span on both sides for a change
    to be confirmable.
  * Classify from the winning model plus effect-size gates, check
    the end-of-series departure rule, and refine the onset on the
    raw active readings near the winning change point.
"""

import bisect
import json
import math
import os
import sys

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# ----------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------

def _median(sorted_vals):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _fit_huber_regime(cols, y, w, delta, pre_mask):
    """Huber fit with a latent two-level operating regime.

    The readings alternate between two operating levels, so the
    model is L0 + b*r + (family terms), with r in {0, 1} assigned
    per reading to the nearer level. The level separation b is
    estimated from the pre-onset readings only and held fixed:
    fitted globally it would absorb a step's amplitude, since
    post-step readings are systematically higher. Returns
    family-format params [baseline, family...] where baseline is
    the regime-weighted mean level, plus the Huber loss. Falls
    back to the plain fit when the pre-onset levels are not
    really separated.
    """
    params, loss = _fit_huber(cols, y, w, delta)
    n = len(y)
    pre_y = sorted(y[i] for i in range(n) if pre_mask[i])
    if len(pre_y) < 10:
        return params, loss
    b = _quantile(pre_y, 0.75) - _quantile(pre_y, 0.25)
    if b < 0.05:
        return params, loss
    r = []
    for i in range(n):
        pred = sum(params[c] * cols[c][i] for c in range(len(cols)))
        r.append(1.0 if y[i] > pred else 0.0)
    best = None
    for _ in range(2):
        y_adj = [y[i] - b * r[i] for i in range(n)]
        p, _ = _fit_huber(cols, y_adj, w, delta)
        loss_r = 0.0
        for i in range(n):
            pred = b * r[i] + sum(p[c] * cols[c][i] for c in range(len(cols)))
            loss_r += w[i] * _huber_rho((y[i] - pred) / delta)
        if best is None or loss_r < best[1]:
            frac = sum(r) / n
            best = ([p[0] + b * frac] + p[1:], loss_r)
        new_r = []
        for i in range(n):
            rest = sum(p[c] * cols[c][i] for c in range(len(cols)))
            d_lo = abs(y[i] - rest)
            d_hi = abs(y[i] - (rest + b))
            new_r.append(1.0 if d_hi <= d_lo else 0.0)
        if new_r == r:
            break
        r = new_r
    return best if best is not None else (params, loss)


def _solve_linear(mat, vec):
    """Solve a tiny dense linear system by Gaussian elimination."""
    n = len(vec)
    aug = [list(mat[i]) + [vec[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            aug[col][col] += 1e-9
            piv = col
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pivot_val = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot_val
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = aug[i][n]
        for c in range(i + 1, n):
            acc -= aug[i][c] * out[c]
        out[i] = acc / aug[i][i] if abs(aug[i][i]) > 1e-12 else 0.0
    return out


def _huber_rho(u):
    au = abs(u)
    if au <= 1.0:
        return 0.5 * u * u
    return au - 0.5


def _fit_huber(cols, y, w, delta):
    """Weighted Huber-robust linear fit.

    cols: list of basis columns (each a list aligned with y).
    Returns (params, loss) where loss = sum w * rho(r / delta).
    Deterministic IRLS with a fixed iteration count.
    """
    k = len(cols)
    n = len(y)
    if k == 0 or n == 0:
        return [], float("inf")
    rows = list(zip(*cols))
    pairs = [(a, b) for a in range(k) for b in range(a, k)]
    outers = [tuple(row[a] * row[b] for a, b in pairs) for row in rows]
    weights = list(w)
    params = [0.0] * k
    for _ in range(12):
        flat = [0.0] * len(pairs)
        vec = [0.0] * k
        for i in range(n):
            wi = weights[i]
            if wi == 0.0:
                continue
            row = rows[i]
            wy = wi * y[i]
            for a in range(k):
                vec[a] += wy * row[a]
            oi = outers[i]
            for j in range(len(pairs)):
                flat[j] += wi * oi[j]
        mat = [[0.0] * k for _ in range(k)]
        for j, (a, b) in enumerate(pairs):
            mat[a][b] = flat[j]
            mat[b][a] = flat[j]
        for a in range(k):
            mat[a][a] += 1e-9
        new_params = _solve_linear(mat, vec)
        shift = max(abs(new_params[c] - params[c]) for c in range(k))
        params = new_params
        for i in range(n):
            row = rows[i]
            pred = 0.0
            for c in range(k):
                pred += params[c] * row[c]
            r = (y[i] - pred) / delta
            ar = abs(r)
            weights[i] = w[i] * (1.0 if ar <= 1.0 else 1.0 / ar)
        if shift < 1e-7:
            break
    loss = 0.0
    for i in range(n):
        row = rows[i]
        pred = 0.0
        for c in range(k):
            pred += params[c] * row[c]
        loss += w[i] * _huber_rho((y[i] - pred) / delta)
    return params, loss


# ----------------------------------------------------------------------
# Series preparation
# ----------------------------------------------------------------------

def _split_active(pairs):
    """Split (t, logv) pairs into active readings.

    Floor readings form a low cluster separated from active readings
    by a wide multiplicative gap. Two guards keep genuine signal:
      * if the high cluster is one contiguous temporal block with low
        readings on both sides, that is a spike on a baseline, not a
        floor/active split;
      * a low cluster lying entirely before the high cluster, spanning
        at least 10 days with at least 6 readings and sitting within a
        factor 5 of the high cluster, is an early baseline (a step).
    An interleaved split also requires the low cluster to sit at or
    below 0.42x the high cluster's level, so that two recurring
    operating levels are not mistaken for floor and active.
    """
    if not pairs:
        return []
    logs_sorted = sorted(lv for _, lv in pairs)
    best_gap = 0.0
    best_cut = None
    for i in range(len(logs_sorted) - 1):
        gap = logs_sorted[i + 1] - logs_sorted[i]
        if gap > best_gap:
            best_gap = gap
            best_cut = 0.5 * (logs_sorted[i] + logs_sorted[i + 1])
    if best_cut is None or best_gap < math.log(1.4):
        return list(pairs)
    lower = [(t, lv) for t, lv in pairs if lv < best_cut]
    upper = [(t, lv) for t, lv in pairs if lv >= best_cut]
    if not lower or not upper:
        return list(pairs)
    lower_med = _median(sorted(lv for _, lv in lower))
    upper_med = _median(sorted(lv for _, lv in upper))
    ratio = math.exp(upper_med - lower_med)
    u_first = min(t for t, _ in upper)
    u_last = max(t for t, _ in upper)
    lower_inside = any(u_first < t < u_last for t, _ in lower)
    lower_before = any(t < u_first for t, _ in lower)
    lower_after = any(t > u_last for t, _ in lower)
    if not lower_inside and lower_before and lower_after:
        return list(pairs)  # spike pattern: keep everything active
    lower_max_t = max(t for t, _ in lower)
    if lower_max_t < u_first:
        lower_span = lower_max_t - min(t for t, _ in lower)
        upper_span = u_last - u_first
        if len(lower) >= 6 and lower_span >= 10.0 and upper_span >= 14.0 and ratio <= 5.0:
            return list(pairs)
        return upper
    if ratio < 1.0 / 0.42:
        return list(pairs)
    return upper


def _bin_location(logs):
    """Robust bin level from log values.

    Trimmed mean for bins of 5+ (drops one glitch at either end);
    plain mean for smaller bins (the median of a few readings drawn
    from two operating levels jumps between them, the mean does
    not; a glitch-inflated small bin is downweighted later by the
    Huber fit).
    """
    if len(logs) >= 5:
        s = sorted(logs)
        core = s[1:-1]
        return sum(core) / len(core)
    return sum(logs) / len(logs)


def _make_bins(active):
    """Equal-count bins over active readings: (times, levels, weights).

    Bins hold about ten readings so the recurring operating levels
    average out; onset precision is recovered later on raw readings.
    """
    m = len(active)
    nbins = max(8, min(60, m // 10))
    nbins = min(nbins, m)
    bt, by, bw = [], [], []
    for b in range(nbins):
        lo = (b * m) // nbins
        hi = ((b + 1) * m) // nbins
        if hi <= lo:
            hi = lo + 1
        seg = active[lo:hi]
        bt.append(_median(sorted(t for t, _ in seg)))
        by.append(_bin_location([lv for _, lv in seg]))
        bw.append(float(len(seg)))
    return bt, by, bw


def _make_fine_bins(active):
    """Finer equal-count bins (about two readings each) for trend
    and slope checks, where coarse bins leave too few points."""
    m = len(active)
    nbins = max(12, min(48, m // 2))
    nbins = min(nbins, m)
    bt, by, bw = [], [], []
    for b in range(nbins):
        lo = (b * m) // nbins
        hi = ((b + 1) * m) // nbins
        if hi <= lo:
            hi = lo + 1
        seg = active[lo:hi]
        bt.append(_median(sorted(t for t, _ in seg)))
        by.append(_bin_location([lv for _, lv in seg]))
        bw.append(float(len(seg)))
    return bt, by, bw


def _noise_sigma(by):
    """Robust noise scale of bin medians from successive differences."""
    if len(by) < 3:
        return 0.08
    diffs = sorted(abs(by[i + 1] - by[i]) for i in range(len(by) - 1))
    mad = _median(diffs)
    sigma = 1.4826 * mad / math.sqrt(2.0)
    return min(0.25, max(0.015, sigma))


# ----------------------------------------------------------------------
# Model bases (all linear in their parameters given the onset)
# ----------------------------------------------------------------------

def _clip01(x):
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _step_cols(times, tau, ramp):
    post = []
    for t in times:
        if ramp > 0.0:
            post.append(_clip01((t - tau) / ramp))
        else:
            post.append(1.0 if t >= tau else 0.0)
    return [[1.0] * len(times), post]


def _rise_shape(f, shape):
    if f <= 0.0:
        return 0.0
    if shape == "lin":
        return f
    if shape == "pow075":
        return f ** 0.75
    if shape == "pow13":
        return f ** 1.3
    if shape == "quad":
        return f * f
    if shape == "sqrt":
        return math.sqrt(f)
    if shape == "vlin":
        # linear growth in value (reference magnitude 3x), in log space
        return math.log1p(2.0 * f) / math.log(3.0)
    if shape == "vquad":
        # accelerating growth in value (reference magnitude 6x), in log space
        return math.log1p(5.0 * f * f) / math.log(6.0)
    # two-stage: half the growth at onset, the rest halfway through
    return 0.5 if f < 0.5 else 1.0


def _rise_cols(times, tau, t_end, shape):
    span = max(t_end - tau, 1e-9)
    col = [_rise_shape(_clip01((t - tau) / span), shape) for t in times]
    return [[1.0] * len(times), col]


def _spike_cols(times, tau, dur):
    """Pulse basis p (plateau then decay) and recovery basis q.

    Model: L0 + A*p + B*q, where p is 1 on [tau, tau+dur] and decays
    to 0 over the next min(4, dur) days while q ramps 0 -> 1 over the
    same window. Peak level is L0 + A, recovered level is L0 + B.
    """
    dec = min(4.0, dur)
    p, q = [], []
    for t in times:
        if t < tau:
            p.append(0.0)
            q.append(0.0)
        elif t <= tau + dur:
            p.append(1.0)
            q.append(0.0)
        elif t <= tau + dur + dec:
            s = (t - tau - dur) / dec
            p.append(1.0 - s)
            q.append(s)
        else:
            p.append(0.0)
            q.append(1.0)
    return [[1.0] * len(times), p, q]


# ----------------------------------------------------------------------
# Candidate onsets and model scan
# ----------------------------------------------------------------------

def _confirmable(at, tau):
    """A change at tau leaves enough readings and span on both sides."""
    m = len(at)
    pre_n = bisect.bisect_left(at, tau)
    if pre_n < 6 or m - pre_n < 7:
        return False
    if at[pre_n - 1] - at[0] < 9.0:
        return False
    return at[-1] - tau >= 13.0


def _fine_bins(active):
    m = len(active)
    nbins = max(40, min(300, m // 3))
    nbins = min(nbins, m)
    ft, fy, fw = [], [], []
    for b in range(nbins):
        lo = (b * m) // nbins
        hi = ((b + 1) * m) // nbins
        if hi <= lo:
            hi = lo + 1
        seg = active[lo:hi]
        ft.append(_median(sorted(t for t, _ in seg)))
        fy.append(_bin_location([lv for _, lv in seg]))
        fw.append(float(len(seg)))
    return ft, fy, fw


def _weighted_median(vals, weights):
    pairs = sorted(zip(vals, weights))
    total = sum(weights)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * total:
            return v
    return pairs[-1][0]


def _spike_candidate_taus(active, ft, fy, fw):
    """Onset candidates from elevated fine-bin clusters."""
    base_f = _weighted_median(fy, fw)
    cut = base_f + math.log(1.28)
    elevated = [i for i in range(len(ft)) if fy[i] > cut]
    if not elevated:
        return []
    clusters = []
    start = prev = elevated[0]
    for i in elevated[1:]:
        if i - prev <= 2:
            prev = i
        else:
            clusters.append((start, prev))
            start = prev = i
    clusters.append((start, prev))
    taus = []
    for c0, _c1 in clusters:
        if c0 > 0:
            taus.append(0.5 * (ft[c0 - 1] + ft[c0]))
        taus.append(ft[c0])
    return taus


def _family_best(ps_stage1, stage1_times, stage1_ys, ps_raw, pt, py, pw, delta,
                 at, kind, variants, cand1, t_end, bin_width):
    """Two-stage family fit: LS scan on fine bins, then LS + Huber
    re-ranking on raw readings around the stage-1 winner."""
    def ls_scan(ps, times, ys, taus):
        scored = []
        for tau in taus:
            for var in variants:
                if kind == "spike":
                    rec_n = len(at) - bisect.bisect_right(at, tau + var)
                    if rec_n < 3:
                        continue
                loss, params = _ls_loss_candidate(ps, times, ys, kind, tau, var, t_end)
                scored.append((loss, tau, var, params))
        scored.sort(key=lambda x: (x[0], x[1], str(x[2])))
        return scored

    scored1 = ls_scan(ps_stage1, stage1_times, stage1_ys, cand1)
    if not scored1:
        return None
    # Seed stage 2 from each variant's best onset, so a shape whose
    # optimum sits elsewhere is not crowded out by the family winner.
    seeds = []
    seen_vars = set()
    for _loss, tau, var, _params in scored1:
        if var in seen_vars:
            continue
        seen_vars.add(var)
        if all(abs(tau - s) >= 2.0 for s in seeds):
            seeds.append(tau)
    reach = max(10.0, 3.0 * bin_width)
    cand2 = []
    for i in range(len(pt) - 1):
        mid = 0.5 * (pt[i] + pt[i + 1])
        if any(abs(mid - s) <= reach for s in seeds) and _confirmable(at, mid):
            cand2.append(mid)
    if not cand2:
        cand2 = seeds
    if len(cand2) > 100:
        step = len(cand2) / 100.0
        cand2 = [cand2[int(j * step)] for j in range(100)]
    scored2 = ls_scan(ps_raw, pt, py, cand2)
    if not scored2:
        return None
    shortlist = []
    seen_var = set()
    for _loss, tau, var, ls_params in scored2:
        if var not in seen_var:
            seen_var.add(var)
            shortlist.append((tau, var, ls_params))
    for _loss, tau, var, ls_params in scored2:
        if len(shortlist) >= 8:
            break
        if all(abs(tau - s[0]) >= 0.75 or var != s[1] for s in shortlist):
            if (tau, var, ls_params) not in shortlist:
                shortlist.append((tau, var, ls_params))
    best = None
    for tau, var, ls_params in shortlist[:5]:
        params, loss = _fit_huber_regime(_model_cols(kind, pt, tau, var, t_end), py, pw, delta, [t < tau for t in pt])
        if kind == "rise":
            # An early onset with a slow shape can mimic a later
            # departure; prefer the later onset among near-ties.
            loss += 0.03 * (t_end - tau)
        if best is None or loss < best["loss"]:
            best = {"loss": loss, "tau": tau, "params": params, "ls_params": ls_params}
            if kind == "step":
                best["ramp"] = var
            elif kind == "rise":
                best["shape"] = var
            else:
                best["dur"] = var
    return best


def _raw_scan(active):
    """Fit constant/step/rise/spike families on the raw readings."""
    m = len(active)
    stride = max(1, m // 800)
    pts = active[::stride]
    pt = [t for t, _ in pts]
    py = [lv for _, lv in pts]
    flags = _mark_glitches(active)
    pw = [0.2 if flags[i] else 1.0 for i in range(0, m, stride)]
    t_end = pt[-1]
    # Noise scale from successive differences: a trend inflates the
    # spread of the values themselves, but not of their differences.
    diffs = sorted(abs(py[i + 1] - py[i]) for i in range(len(py) - 1))
    sigma = min(0.35, max(0.02, 1.4826 * _median(diffs) / math.sqrt(2.0))) if diffs else 0.1
    delta = 1.345 * sigma
    _, const_loss = _fit_huber([[1.0] * len(pts)], py, pw, delta)

    at = [t for t, _ in active]
    ft, fy, fw = _fine_bins(active)
    bin_width = (ft[-1] - ft[0]) / max(1, len(ft) - 1) if len(ft) > 1 else 1.0
    ps_fine = _PrefixSums(ft, fy, fw)
    ps_raw = _PrefixSums(pt, py, pw)
    cand1 = []
    for i in range(len(ft) - 1):
        tau = 0.5 * (ft[i] + ft[i + 1])
        if _confirmable(at, tau):
            cand1.append(tau)
    step = _family_best(ps_fine, ft, fy, ps_raw, pt, py, pw, delta, at,
                        "step", [0.0, 2.0], cand1, t_end, bin_width)
    rise = _family_best(ps_fine, ft, fy, ps_raw, pt, py, pw, delta, at,
                        "rise", ["lin", "pow075", "pow13", "quad", "sqrt", "vlin", "vquad", "two"],
                        cand1, t_end, bin_width)
    spike_taus = [t for t in _spike_candidate_taus(active, ft, fy, fw) if _confirmable(at, t)]
    spike = None
    if spike_taus:
        spike = _family_best(ps_fine, ft, fy, ps_raw, pt, py, pw, delta, at,
                             "spike", [2.5, 4.5, 7.0, 11.0, 16.0],
                             spike_taus, t_end, bin_width)
    return {
        "const_loss": const_loss,
        "step": step,
        "rise": rise,
        "spike": spike,
        "sigma": sigma,
        "delta": delta,
    }


def _post_trend(fbt, fby, fbw, tau):
    """Ratio of late-post to early-post bin levels after tau."""
    t_end = fbt[-1]
    post_span = t_end - tau
    if post_span <= 0:
        return 1.0
    early_cut = tau + 0.3 * post_span
    late_cut = t_end - 0.3 * post_span
    early = [(fby[i], fbw[i]) for i in range(len(fbt)) if tau <= fbt[i] <= early_cut]
    late = [(fby[i], fbw[i]) for i in range(len(fbt)) if fbt[i] >= late_cut]
    if not early or not late:
        return 1.0
    def wmed(items):
        vals = []
        for v, w in items:
            vals.extend([v] * max(1, int(round(w))))
        return _median(sorted(vals))
    return math.exp(wmed(late) - wmed(early))


def _spike_gate(active, tau, dur):
    """Confirm a spike on raw readings: a multi-reading, multi-day
    elevation above the pre-onset high regime, then recovery.

    Elevated readings are clustered by time (a gap over 5 days ends
    the cluster) so that slightly-high recovery readings at the end
    of the series do not extend the elevation. During a genuine
    plateau nearly every active reading is elevated; a step's high
    operating level elevates only about half of them, so the
    elevated fraction inside the model's plateau window must be
    at least 0.6.
    """
    pre = [lv for t, lv in active if t < tau]
    if len(pre) < 6:
        return False
    high_ref = _quantile(sorted(pre), 0.75)
    cut = high_ref + math.log(1.18)
    flags = _mark_glitches(active)
    elev = [(t, lv) for i, (t, lv) in enumerate(active) if t >= tau and lv > cut and not flags[i]]
    if not elev:
        return False
    cluster = [elev[0]]
    for item in elev[1:]:
        if item[0] - cluster[-1][0] <= 5.0:
            cluster.append(item)
        else:
            break
    if len(cluster) < 2:
        return False
    if cluster[-1][0] - cluster[0][0] < 1.2:
        return False
    win_end = tau + dur + min(4.0, dur)
    window = [(t, lv) for t, lv in active if tau <= t <= win_end]
    elev_in_win = [1 for t, lv in window if lv > cut]
    if window and len(elev_in_win) / len(window) < 0.55:
        return False
    peak = max(lv for _, lv in cluster)
    rec_cut = 0.5 * (high_ref + peak)
    rec = [(t, lv) for i, (t, lv) in enumerate(active) if t > cluster[-1][0] and lv <= rec_cut and not flags[i]]
    if len(rec) < 3:
        return False
    return rec[-1][0] - rec[0][0] >= 2.0


def _elevation_gate(active, bt, by, bw, tau, kind, dur=4.5):
    """Confirm a change is backed by sustained elevated bins.

    A bin is elevated when its level exceeds the pre-onset bins'
    high regime by 8%. Bin levels average out the recurring
    operating levels, so single high-level readings cannot fake
    elevation. Step/rise need elevated bins holding at least 6
    readings and spanning at least 6 days (this rejects a departure
    confined to the last few readings, which lights up one bin).
    Spikes are confirmed on raw readings by _spike_gate.
    """
    if kind == "spike":
        return _spike_gate(active, tau, dur)
    pre = [by[i] for i in range(len(bt)) if bt[i] < tau]
    if len(pre) >= 3:
        high_ref = _quantile(sorted(pre), 0.75)
    elif pre:
        high_ref = max(pre)
    else:
        high_ref = _quantile(sorted(by), 0.5)
    cut = high_ref + math.log(1.08)
    elev = [i for i in range(len(bt)) if bt[i] >= tau and by[i] > cut]
    if not elev:
        return False
    if sum(bw[i] for i in elev) < 6:
        return False
    return bt[elev[-1]] - bt[elev[0]] >= 6.0


def _rise_early_elevation_ok(active, rise):
    """Check the early post-onset readings really start rising.

    A step can be mimicked by a two-stage rise whose first stage is
    invented; a genuine rise's early readings sit near the level
    its shape predicts. Judged on raw readings in the first 35% of
    the post-onset span.
    """
    tau = rise["tau"]
    t_end = active[-1][0]
    post_span = t_end - tau
    if post_span <= 0:
        return True
    win_end = tau + 0.35 * post_span
    seg = [(t, lv) for t, lv in active if tau <= t <= win_end]
    pre = [lv for t, lv in active if t < tau]
    if len(seg) < 3 or len(pre) < 3:
        return True
    observed = _envelope([lv for _, lv in seg]) - _envelope(pre)
    span = max(t_end - tau, 1e-9)
    expected = rise["params"][1] * (
        sum(_rise_shape(_clip01((t - tau) / span), rise["shape"]) for t, _ in seg) / len(seg)
    )
    return observed >= max(0.015, 0.3 * expected)


def _envelope(vals):
    """Upper envelope of a set of log readings: mean of the upper
    half, stabler than a high quantile on a handful of readings."""
    s = sorted(vals)
    return sum(s[len(s) // 2:]) / max(1, len(s) - len(s) // 2)


def _fine_bins_dedup(active):
    """Fine bins over active readings with duplicate timestamps
    collapsed to one point each."""
    dedup = []
    for t, lv in active:
        if dedup and dedup[-1][0] == t:
            dedup[-1][1].append(lv)
        else:
            dedup.append((t, [lv]))
    active_d = [(t, _median(sorted(lvs))) for t, lvs in dedup]
    return _make_fine_bins(active_d)


def _flat_stretch(fbt, fby, tau, shape, a, t_end, pred_shapes=None):
    """True when some 12-day window shortly after tau stays flat
    while the rise curve predicts clear growth across it: a
    baseline block absorbed as the start of the curve. Growth is
    measured on fine-bin envelopes, which average the operating
    regimes out; windows whose predicted growth is small are
    exempt, since their envelope is mostly noise. When
    pred_shapes is given, the smallest predicted growth across
    those shapes is used, so a mis-chosen family shape does not
    manufacture a flat stretch."""
    span = max(t_end - tau, 1e-9)
    shapes = pred_shapes if pred_shapes else [shape]
    for s in (tau, tau + 5.0, tau + 10.0):
        if s + 12.0 > t_end:
            continue
        pred = min(
            a * (
                _rise_shape(_clip01((s + 12.0 - tau) / span), sh)
                - _rise_shape(_clip01((s + 2.0 - tau) / span), sh)
            )
            for sh in shapes
        )
        if pred < 0.15:
            continue
        idx_a = [i for i in range(len(fbt)) if s + 2.0 <= fbt[i] < s + 7.0]
        idx_b = [i for i in range(len(fbt)) if s + 7.0 <= fbt[i] < s + 12.0]
        if len(idx_a) < 2 or len(idx_b) < 2:
            continue
        growth = _envelope([fby[i] for i in idx_b]) - _envelope([fby[i] for i in idx_a])
        if growth < 0.3 * pred - 0.02:
            return True
    return False


def _refine_rise_onset(active, rise):
    """Refine a rise onset from the departure past the baseline
    envelope.

    A free-intercept rise fit can start its curve early to absorb
    baseline level blocks. The onset is where the level departs
    from the baseline's high operating regime: find the first
    time the upper envelope of the readings (75th percentile over
    a 7-day window) exceeds that regime, then fit the rise curve
    anchored at the regime level over the surrounding window and
    read the onset off the best-fitting curve. A candidate onset
    is rejected when the readings stay flat through the window
    where its curve already predicts clear growth: a baseline
    block sitting at the high regime is not a departure.
    """
    pt = [t for t, _ in active]
    py = [lv for _, lv in active]
    tau0 = rise["tau"]
    shapes = sorted({rise["shape"], "vlin", "vquad", "lin"})
    pre = [lv for t, lv in active if t < tau0]
    if len(pre) < 6:
        return tau0
    l_hi = _quantile(sorted(pre), 0.75)
    t_end = pt[-1]
    span0 = max(t_end - tau0, 1e-9)
    # The scan onset is suspect early when the readings stay flat
    # through the window where its curve already predicts clear
    # growth (a baseline block absorbed as curve start), and
    # suspect late when the readings just before it already sit
    # above the baseline high regime. Otherwise keep it.
    fbt, fby, _fbw = _fine_bins_dedup(active)
    early_suspect = _flat_stretch(fbt, fby, tau0, rise["shape"], rise["params"][1], t_end, shapes)
    late_suspect = False
    early_pre = [lv for t, lv in active if t < tau0 - 12.0]
    l_hi_early = _envelope(early_pre) if len(early_pre) >= 6 else l_hi
    tail_a = [lv for t, lv in active if tau0 - 14.0 <= t < tau0 - 7.0]
    tail_b = [lv for t, lv in active if tau0 - 7.0 <= t < tau0]
    if len(tail_a) >= 3 and len(tail_b) >= 3:
        e_a = _envelope(tail_a)
        e_b = _envelope(tail_b)
        late_suspect = e_b > l_hi_early + math.log(1.06) and e_b - e_a >= 0.02
    if not early_suspect and not late_suspect:
        return tau0
    cut = l_hi + math.log(1.18)
    t_exc = None
    for i in range(len(active)):
        win = [lv for t, lv in active[i:] if t <= pt[i] + 7.0]
        if len(win) >= 3 and _quantile(sorted(win), 0.75) > cut:
            t_exc = pt[i]
            break
    if t_exc is None:
        return tau0
    diffs = sorted(abs(py[i + 1] - py[i]) for i in range(len(py) - 1))
    sigma = min(0.35, max(0.02, 1.4826 * _median(diffs) / math.sqrt(2.0))) if diffs else 0.1
    delta = max(0.12, 1.345 * sigma)
    window = [(t, lv) for t, lv in active if t >= tau0 - 10.0]
    if len(window) > 800:
        wstride = len(window) // 800
        window = window[::wstride]
    lo_t = max(pt[0] + 0.5, tau0 - 20.0) if late_suspect else tau0
    hi_t = t_exc + 8.0 if early_suspect else tau0
    cands = [tau0]
    for i in range(len(pt) - 1):
        mid = 0.5 * (pt[i] + pt[i + 1])
        if lo_t <= mid <= hi_t:
            cands.append(mid)
    if len(cands) > 60:
        cstep = len(cands) / 60.0
        cands = [cands[int(j * cstep)] for j in range(60)]
    best = None
    for tau in cands:
        if not _confirmable(pt, tau):
            continue
        span = max(t_end - tau, 1e-9)
        post = [(t, lv) for t, lv in window if t >= tau]
        if len(post) < 5:
            continue
        for shape in shapes:
            gs = [_rise_shape(_clip01((t - tau) / span), shape) for t, _ in post]
            den = sum(g * g for g in gs)
            if den <= 0:
                continue
            a = sum(g * (lv - l_hi) for g, (_, lv) in zip(gs, post)) / den
            for _ in range(10):
                num = 0.0
                den = 0.0
                for g, (_, lv) in zip(gs, post):
                    r = lv - l_hi - a * g
                    w = 1.0 if abs(r) <= delta else delta / max(abs(r), 1e-12)
                    num += w * g * (lv - l_hi)
                    den += w * g * g
                if den <= 0:
                    break
                a_new = num / den
                if abs(a_new - a) < 1e-9:
                    a = a_new
                    break
                a = a_new
            if a <= 0:
                continue
            if _flat_stretch(fbt, fby, tau, shape, a, t_end):
                continue
            loss = 0.0
            for t, lv in window:
                if t < tau:
                    pred = l_hi
                else:
                    pred = l_hi + a * _rise_shape(_clip01((t - tau) / span), shape)
                loss += _huber_rho((lv - pred) / delta)
            if best is None or loss < best[0]:
                best = (loss, tau)
    return best[1] if best is not None else tau0


def _post_slope(fbt, fby, fbw, tau):
    """Weighted slope of fine-bin levels after tau.

    Returns (growth, z): the fitted log growth across the post
    span and its z-score. Bins keep an end burst of duplicate
    timestamps from levering the fit.
    """
    idx = [i for i in range(len(fbt)) if fbt[i] >= tau]
    if len(idx) < 4:
        return 0.0, 0.0
    xs = [fbt[i] - tau for i in idx]
    ys = [fby[i] for i in idx]
    ws = [fbw[i] for i in idx]
    params, _loss = _fit_huber([[1.0] * len(xs), xs], ys, ws, 0.15)
    resid = [ys[i] - (params[0] + params[1] * xs[i]) for i in range(len(xs))]
    sigma = max(0.02, 1.4826 * _median(sorted(abs(r) for r in resid)))
    sw = sum(ws)
    xbar = sum(w * x for w, x in zip(ws, xs)) / sw
    sxx = sum(w * (x - xbar) ** 2 for w, x in zip(ws, xs))
    if sxx <= 0:
        return 0.0, 0.0
    se = sigma / math.sqrt(sxx)
    z = params[1] / se if se > 0 else 0.0
    return params[1] * xs[-1], z


# ----------------------------------------------------------------------
# End-of-series departure rule (insufficient data, rule C)
# ----------------------------------------------------------------------

def _mark_glitches(active):
    """Flag isolated single-reading upward glitches among active readings."""
    n = len(active)
    flags = [False] * n
    for i in range(n):
        neigh = [active[j][1] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if len(neigh) < 3:
            continue
        local = _median(sorted(neigh))
        if active[i][1] - local > math.log(2.6):
            before_ok = any(active[j][1] < local + math.log(1.5) for j in range(max(0, i - 4), i))
            after_ok = any(active[j][1] < local + math.log(1.5) for j in range(i + 1, min(n, i + 5)))
            if before_ok and after_ok:
                flags[i] = True
    return flags


def _check_tail_departure(active, pairs):
    """True when a clear upward departure is confined to the last
    2-5 active readings (glitches excluded) within the last 7 days."""
    flags = _mark_glitches(active)
    filt = [active[i] for i in range(len(active)) if not flags[i]]
    if len(filt) < 12:
        return False
    # Baseline references from pre-tail bins (exclude the last 5).
    pre = filt[:-5]
    if len(pre) < 8:
        return False
    _, pby, _ = _make_bins(pre)
    srt = sorted(pby)
    base_med = _median(srt)
    high_ref = _quantile(srt, 0.75)
    elev_cut = high_ref + math.log(1.22)
    # Maximal run of elevated readings at the very end.
    run = 0
    for i in range(len(filt) - 1, -1, -1):
        if filt[i][1] > elev_cut:
            run += 1
        else:
            break
    if run < 2 or run > 5:
        return False
    tail = filt[len(filt) - run:]
    tail_med = _median(sorted(lv for _, lv in tail))
    if tail_med - base_med < math.log(1.35):
        return False
    # A decaying tail looks like a restart transient, not a departure.
    if run >= 3 and tail[0][1] - tail[-1][1] > 0.35 and all(
        tail[j][1] >= tail[j + 1][1] for j in range(run - 1)
    ):
        return False
    # Time condition on full active timestamps (glitches kept).
    at = [t for t, _ in active]
    first_elev_t = tail[0][0]
    idx = bisect.bisect_left(at, first_elev_t)
    if idx <= 0:
        return False
    last_pre_t = at[idx - 1]
    last_active_t = at[-1]
    if last_active_t - 0.5 * (last_pre_t + first_elev_t) >= 7.0:
        return False
    # Baseline must be established before the departure.
    if last_pre_t - at[0] < 10.0:
        return False
    return True


# ----------------------------------------------------------------------
# Onset refinement on raw active readings
# ----------------------------------------------------------------------

def _model_cols(kind, times, tau, extra, t_end):
    if kind == "step":
        return _step_cols(times, tau, extra)
    if kind == "rise":
        return _rise_cols(times, tau, t_end, extra)
    return _spike_cols(times, tau, extra)


class _PrefixSums:
    """Weighted prefix sums over sorted points for O(1) segment LS."""

    def __init__(self, times, ys, ws=None):
        self.t = times
        self.w = ws if ws is not None else [1.0] * len(times)
        n = len(times)
        self.n = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1)
        self.st2 = [0.0] * (n + 1)
        self.st3 = [0.0] * (n + 1)
        self.st4 = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        self.st2y = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        for i in range(n):
            t, y, w = times[i], ys[i], self.w[i]
            t2 = t * t
            self.n[i + 1] = self.n[i] + w
            self.st[i + 1] = self.st[i] + w * t
            self.st2[i + 1] = self.st2[i] + w * t2
            self.st3[i + 1] = self.st3[i] + w * t2 * t
            self.st4[i + 1] = self.st4[i] + w * t2 * t2
            self.sy[i + 1] = self.sy[i] + w * y
            self.sty[i + 1] = self.sty[i] + w * t * y
            self.st2y[i + 1] = self.st2y[i] + w * t2 * y
            self.syy[i + 1] = self.syy[i] + w * y * y

    def seg(self, lo_t, hi_t):
        """(n, St, St2, St3, St4, Sy, Sty, St2y) for lo_t <= t < hi_t."""
        a = bisect.bisect_left(self.t, lo_t)
        b = bisect.bisect_left(self.t, hi_t)
        return (
            self.n[b] - self.n[a],
            self.st[b] - self.st[a],
            self.st2[b] - self.st2[a],
            self.st3[b] - self.st3[a],
            self.st4[b] - self.st4[a],
            self.sy[b] - self.sy[a],
            self.sty[b] - self.sty[a],
            self.st2y[b] - self.st2y[a],
        )

    def total_yy(self):
        return self.syy[-1]

    def total_y(self):
        return self.sy[-1]

    def total_n(self):
        return self.n[-1]


def _ls_loss_2col(ps, sg, sg2, sgy):
    """LS loss and params for y ~ L0 + a*g given sums of g."""
    n = ps.total_n()
    sy = ps.total_y()
    mat = [[n, sg], [sg, sg2 + 1e-12]]
    vec = [sy, sgy]
    params = _solve_linear(mat, vec)
    loss = ps.total_yy() - 2.0 * (params[0] * vec[0] + params[1] * vec[1]) + (
        params[0] * params[0] * mat[0][0]
        + 2.0 * params[0] * params[1] * mat[0][1]
        + params[1] * params[1] * mat[1][1]
    )
    return loss, params


def _ls_loss_candidate(ps, times, ys, kind, tau, extra, t_end):
    """Least-squares loss of the model at tau via prefix sums."""
    INF = float("inf")
    if kind == "step":
        ramp = extra
        if ramp <= 0.0:
            n_p, _, _, _, _, sy_p, _, _ = ps.seg(tau, INF)
            return _ls_loss_2col(ps, n_p, n_p, sy_p)
        n_w, st_w, st2_w, _, _, sy_w, sty_w, _ = ps.seg(tau, tau + ramp)
        n_a, _, _, _, _, sy_a, _, _ = ps.seg(tau + ramp, INF)
        sg = (st_w - tau * n_w) / ramp + n_a
        sg2 = (st2_w - 2.0 * tau * st_w + tau * tau * n_w) / (ramp * ramp) + n_a
        sgy = (sty_w - tau * sy_w) / ramp + sy_a
        return _ls_loss_2col(ps, sg, sg2, sgy)
    if kind == "rise":
        shape = extra
        d = max(t_end - tau, 1e-9)
        n_p, st_p, st2_p, st3_p, st4_p, sy_p, sty_p, st2y_p = ps.seg(tau, INF)
        if shape == "lin":
            sg = (st_p - tau * n_p) / d
            sg2 = (st2_p - 2.0 * tau * st_p + tau * tau * n_p) / (d * d)
            sgy = (sty_p - tau * sy_p) / d
            return _ls_loss_2col(ps, sg, sg2, sgy)
        if shape == "quad":
            d2 = d * d
            sg = (st2_p - 2.0 * tau * st_p + tau * tau * n_p) / d2
            sg2 = (
                st4_p
                - 4.0 * tau * st3_p
                + 6.0 * tau * tau * st2_p
                - 4.0 * tau ** 3 * st_p
                + tau ** 4 * n_p
            ) / (d2 * d2)
            sgy = (st2y_p - 2.0 * tau * sty_p + tau * tau * sy_p) / d2
            return _ls_loss_2col(ps, sg, sg2, sgy)
        if shape == "two":
            mid = tau + 0.5 * d
            n_1, _, _, _, _, sy_1, _, _ = ps.seg(tau, mid)
            n_2, _, _, _, _, sy_2, _, _ = ps.seg(mid, INF)
            sg = 0.5 * n_1 + n_2
            sg2 = 0.25 * n_1 + n_2
            sgy = 0.5 * sy_1 + sy_2
            return _ls_loss_2col(ps, sg, sg2, sgy)
        # pow shapes: iterate the post segment directly
        sg = sg2 = sgy = 0.0
        i0 = bisect.bisect_left(times, tau)
        for i in range(i0, len(times)):
            g = _rise_shape(_clip01((times[i] - tau) / d), shape)
            w = ps.w[i]
            sg += w * g
            sg2 += w * g * g
            sgy += w * g * ys[i]
        return _ls_loss_2col(ps, sg, sg2, sgy)
    # spike: three columns [1, p, q]
    dur = extra
    dec = min(4.0, dur)
    e1, e2 = tau + dur, tau + dur + dec
    n_a, _, _, _, _, sy_a, _, _ = ps.seg(tau, e1)
    n_b, st_b, st2_b, _, _, sy_b, sty_b, _ = ps.seg(e1, e2)
    n_c, _, _, _, _, sy_c, _, _ = ps.seg(e2, INF)
    # in the decay window s = (t - e1) / dec, p = 1 - s, q = s
    ss = (st_b - e1 * n_b) / dec
    ss2 = (st2_b - 2.0 * e1 * st_b + e1 * e1 * n_b) / (dec * dec)
    ssy = (sty_b - e1 * sy_b) / dec
    sp = n_a + (n_b - ss)
    sq = ss + n_c
    sp2 = n_a + (n_b - 2.0 * ss + ss2)
    sq2 = ss2 + n_c
    spq = ss - ss2
    spy = sy_a + (sy_b - ssy)
    sqy = ssy + sy_c
    n = ps.total_n()
    sy = ps.total_y()
    mat = [[n, sp, sq], [sp, sp2 + 1e-12, spq], [sq, spq, sq2 + 1e-12]]
    vec = [sy, spy, sqy]
    params = _solve_linear(mat, vec)
    loss = ps.total_yy() - 2.0 * sum(params[i] * vec[i] for i in range(3)) + sum(
        params[i] * params[j] * mat[i][j] for i in range(3) for j in range(3)
    )
    return loss, params


def _raw_sigma(active):
    if len(active) < 4:
        return 0.1
    diffs = sorted(abs(active[i + 1][1] - active[i][1]) for i in range(len(active) - 1))
    sigma = 1.4826 * _median(diffs) / math.sqrt(2.0)
    return min(0.4, max(0.02, sigma))



# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------

def _analyze(ts, vs):
    pairs = sorted((float(t), math.log(max(float(v), 1e-12))) for t, v in zip(ts, vs))
    info = {"n": len(pairs)}
    active = _split_active(pairs)
    info["active_n"] = len(active)
    if len(active) < 15:
        info["label"] = "insufficient_data"
        return info
    span = active[-1][0] - active[0][0]
    info["active_span"] = span
    if span < 14.0:
        info["label"] = "insufficient_data"
        return info
    bt, by, bw = _make_bins(active)
    # Collapse duplicate timestamps (an end burst) to one point so
    # trend and slope checks are not levered by repeated times.
    dedup = []
    for t, lv in active:
        if dedup and dedup[-1][0] == t:
            dedup[-1][1].append(lv)
        else:
            dedup.append((t, [lv]))
    active_d = [(t, _median(sorted(lvs))) for t, lvs in dedup]
    fbt, fby, fbw = _make_fine_bins(active_d)
    fits = _raw_scan(active)
    info["fits"] = fits
    info["sigma"] = fits["sigma"]
    info["spike_fit"] = fits["spike"]
    loss_const = fits["const_loss"]
    margin = max(2.5, 0.05 * loss_const)
    info["margin"] = margin

    step = fits["step"]
    rise = fits["rise"]
    spike = fits["spike"]

    step_ok = False
    step_ratio = 1.0
    if step is not None:
        step_ratio = math.exp(step["ls_params"][1])
        step_ok = (
            step_ratio >= 1.13
            and (loss_const - step["loss"]) > margin
            and _elevation_gate(active, bt, by, bw, step["tau"], "step")
        )
    rise_ok = False
    rise_ratio = 1.0
    if rise is not None:
        rise_ratio = math.exp(rise["ls_params"][1])
        rise_ok = (
            rise_ratio >= 1.25
            and (loss_const - rise["loss"]) > margin
            and _elevation_gate(active, bt, by, bw, rise["tau"], "rise")
        )
    spike_ok = False
    peak_ratio = 1.0
    rec_ratio = 1.0
    if spike is not None:
        a_log, b_log = spike["ls_params"][1], spike["ls_params"][2]
        peak_ratio = math.exp(a_log)
        rec_ratio = math.exp(b_log)
        recovery_ok = b_log <= 0.45 * a_log and rec_ratio <= 1.30
        rivals = [f["loss"] for f in (step, rise) if f is not None]
        rival_loss = min(rivals) if rivals else loss_const
        spike_ok = (
            peak_ratio >= 1.32
            and recovery_ok
            and (loss_const - spike["loss"]) > margin
            and spike["loss"] <= rival_loss - 1.0
            and _elevation_gate(active, bt, by, bw, spike["tau"], "spike", spike["dur"])
        )
    info.update(
        step_ok=step_ok, step_ratio=step_ratio,
        rise_ok=rise_ok, rise_ratio=rise_ratio,
        spike_ok=spike_ok, peak_ratio=peak_ratio, rec_ratio=rec_ratio,
    )

    label = None
    chosen = None
    if spike_ok:
        label, chosen = "spike_recovery", spike
    if label is None and (step_ok or rise_ok):
        slope_growth, slope_z = _post_slope(fbt, fby, fbw, step["tau"]) if step is not None else (0.0, 0.0)
        slope_rise = slope_growth >= math.log(1.10) and slope_z >= 1.8
        info["slope_growth"] = slope_growth
        info["slope_z"] = slope_z
        if step_ok and rise_ok:
            early_ok = _rise_early_elevation_ok(active, rise)
            trend = _post_trend(fbt, fby, fbw, min(step["tau"], rise["tau"]))
            info["post_trend"] = trend
            if rise["loss"] < step["loss"] - 8.0:
                label, chosen = "sustained_rise", rise
            elif rise["loss"] < step["loss"] - 2.0 and early_ok and (slope_rise or trend >= 1.25):
                label, chosen = "sustained_rise", rise
            elif slope_rise and rise["loss"] < step["loss"] + 3.0 and early_ok:
                label, chosen = "sustained_rise", rise
            elif trend >= 1.25 and early_ok and rise["loss"] < step["loss"] + 2.0:
                label, chosen = "sustained_rise", rise
            else:
                label, chosen = "step_stable", step
        elif rise_ok:
            label, chosen = "sustained_rise", rise
        elif (
            rise is not None
            and rise_ratio >= 1.20
            and (loss_const - rise["loss"]) > 0.7 * margin
            and rise["loss"] < step["loss"] + 3.0
            and (
                slope_rise
                or _post_trend(fbt, fby, fbw, min(step["tau"], rise["tau"])) >= 1.22
            )
            and _elevation_gate(active, bt, by, bw, rise["tau"], "rise")
            and _rise_early_elevation_ok(active, rise)
        ):
            label, chosen = "sustained_rise", rise
        else:
            label, chosen = "step_stable", step

    if label is None:
        if _check_tail_departure(active, pairs):
            info["label"] = "insufficient_data"
        else:
            info["label"] = "no_change"
        info["onset"] = None
        return info

    onset = chosen["tau"]
    if label == "sustained_rise":
        onset = _refine_rise_onset(active, chosen)
    onset = min(max(onset, pairs[0][0]), pairs[-1][0])
    info["label"] = label
    info["onset"] = onset
    info["tau0"] = chosen["tau"]
    return info


def classify(ts, vs):
    """Return (label, onset_time or None) for one series."""
    try:
        info = _analyze(ts, vs)
        label = info.get("label", "insufficient_data")
        onset = info.get("onset")
        if label in CHANGE_LABELS:
            if onset is None or not math.isfinite(onset):
                return ("insufficient_data", None)
            return (label, float(onset))
        return (label, None)
    except Exception:
        return ("insufficient_data", None)


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        answer = {"label": label, "onset_time": onset}
        out_path = os.path.join(out_dir, name[: -len(".in")] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
