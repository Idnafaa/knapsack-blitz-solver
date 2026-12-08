"""Exact 0/1 knapsack batch solver.

Reads the single ``/input/<id>.in`` file and writes ``/output/<id>.out``.
Input format: first integer T, then per case ``N W`` followed by N lines
``weight value``.  Output: one exact optimum per case.

Method (adaptive, always exact):
  * aggregate fast path when everything fits;
  * per-weight top-k reduction when capacity is small and items are many;
  * SWAR packed-field DP over Python big ints (capacity or value axis)
    for small / DP-shaped cases;
  * LP relaxation + reduced-cost fixing to shrink the problem to a small
    "core", solved by branch-and-bound with a fractional-knapsack bound;
  * meet-in-the-middle fallback for a hard core of <= 34 items.
"""

import os
import sys
from bisect import bisect_right
from itertools import accumulate

_const_cache = {}


def _consts(fields, width):
    """Repunit / guard-bit / full-mask constants for packed DP fields."""
    key = (fields << 7) | width if width < 128 else None
    got = _const_cache.get(key) if key is not None else None
    if got is None:
        repunit = ((1 << (width * fields)) - 1) // ((1 << width) - 1)
        got = (
            repunit,
            repunit << (width - 1),
            (1 << (width * fields)) - 1,
            (1 << width) - 1,
        )
        if fields <= 1024 and key is not None:
            _const_cache[key] = got
    return got


def packed_capacity(items, cap, value_bound):
    """Max value with weight <= cap.  items: (weight, value), weight <= cap.

    dp packs one field per capacity c: max value using weight <= c.
    Transition adds v to every field, shifts fields up by w (so fields
    below w become zero, never phantom-feasible), then SWAR-max.
    Field width leaves a guard bit above value_bound, so no field can
    carry into its neighbour in any field that survives the mask.
    """
    width = value_bound.bit_length() + 1
    repunit, guard, full, field_mask = _consts(cap + 1, width)
    dp = 0
    shift_guard = width - 1
    for w, v in items:
        cand = ((dp + v * repunit) << (w * width)) & full
        high = ((cand | guard) - dp) & guard
        dp ^= (dp ^ cand) & ((high >> shift_guard) * field_mask)
    return dp >> (cap * width)


def packed_value(items, cap, value_bound):
    """Max value <= value_bound with weight <= cap (DP over value axis).

    dp packs one field per value x: minimum weight achieving exactly x,
    capped at cap + 1 (INF).  Transition shifts fields up by v; the low
    v fields are forced to INF so they cannot look achievable.
    """
    inf = cap + 1
    max_w = 0
    max_v = 0
    for w, v in items:
        if w > max_w:
            max_w = w
        if v > max_v:
            max_v = v
    width = (inf + max_w).bit_length() + 1
    fields = value_bound + 1
    repunit, guard, full, field_mask = _consts(fields, width)
    inf_all = inf * repunit
    dp = inf_all - inf  # field 0 = 0, every other field INF
    low_fill = [None] * (max_v + 1)
    shift_guard = width - 1
    for w, v in items:
        fill = low_fill[v]
        if fill is None:
            fill = inf * (repunit >> ((fields - v) * width))
            low_fill[v] = fill
        cand = (((dp + w * repunit) << (v * width)) & full) | fill
        high = ((dp | guard) - cand) & guard
        dp ^= (dp ^ cand) & ((high >> shift_guard) * field_mask)
    # Suffix minima by doubling: d[x] = min weight achieving value >= x.
    d = dp
    step = 1
    while step <= value_bound:
        shifted = d >> (step * width)
        shifted |= inf_all << ((fields - step) * width)
        shifted &= full
        high = ((d | guard) - shifted) & guard
        d ^= (d ^ shifted) & ((high >> shift_guard) * field_mask)
        step *= 2
    lo, hi = 0, value_bound
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ((d >> (mid * width)) & field_mask) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return lo


def branch_and_bound(core, cap, best, node_cap):
    """Exact DFS over density-sorted core items (density, weight, value).

    Fractional-knapsack bound from prefix sums + bisect.  Returns the best
    core value found (at least ``best``), or None if node_cap is exceeded.
    Pruning uses bound <= best + 0.5: values are integers and float error
    in the bound is far below 0.5 at these magnitudes, so no solution
    beating ``best`` can be pruned.
    """
    n = len(core)
    weights = [w for _, w, _ in core]
    values = [v for _, _, v in core]
    density = [d for d, _, _ in core]
    pref_w = list(accumulate(weights, initial=0))
    pref_v = list(accumulate(values, initial=0))
    stack = [(0, cap, 0)]
    nodes = 0
    br = bisect_right
    while stack:
        i, room, val = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        while i < n and weights[i] > room:
            i += 1
        if i >= n:
            if val > best:
                best = val
            continue
        j = br(pref_w, pref_w[i] + room, i, n + 1) - 1
        if j >= n:
            total = val + pref_v[n] - pref_v[i]
            if total > best:
                best = total
            continue
        bound = val + pref_v[j] - pref_v[i] + (room - pref_w[j] + pref_w[i]) * density[j]
        if bound <= best + 0.5:
            continue
        stack.append((i + 1, room, val))
        taken = val + values[i]
        if taken > best:
            best = taken
        stack.append((i + 1, room - weights[i], taken))
    return best


def meet_in_the_middle(core, cap):
    """Exact optimum for a hard core via subset enumeration of both halves.

    Right-half subsets are enumerated as single packed keys
    ``(weight << value_bits) | value`` so one integer sort orders them by
    weight; a prefix maximum of value then answers each left subset with
    one bisect.
    """
    n = len(core)
    half = n // 2
    left, right = core[:half], core[half:]
    value_bits = sum(v for _, _, v in right).bit_length()
    keys = [0]
    for _, w, v in right:
        delta = (w << value_bits) | v
        keys += [x + delta for x in keys]
    keys.sort()
    sorted_w = [k >> value_bits for k in keys]
    keep = bisect_right(sorted_w, cap)
    sorted_w = sorted_w[:keep]
    value_mask = (1 << value_bits) - 1
    best_v_for_w = list(accumulate([k & value_mask for k in keys[:keep]], max))
    sub_w = [0]
    sub_v = [0]
    for _, w, v in left:
        sub_w += [x + w for x in sub_w]
        sub_v += [x + v for x in sub_v]
    best = 0
    br = bisect_right
    for w, v in zip(sub_w, sub_v):
        if w <= cap:
            total = v + best_v_for_w[br(sorted_w, cap - w) - 1]
            if total > best:
                best = total
    return best


def reduce_by_weight(items, cap):
    """Keep, per weight w, only the floor(cap / w) most valuable items.

    No feasible solution can use more than that many items of weight w,
    and among those it would always prefer the most valuable ones.
    """
    buckets = [[] for _ in range(cap + 1)]
    for w, v in items:
        buckets[w].append(v)
    out = []
    for w in range(1, cap + 1):
        bucket = buckets[w]
        limit = cap // w
        if len(bucket) > limit:
            bucket.sort(reverse=True)
            del bucket[limit:]
        out += [(w, v) for v in bucket]
    return out


def solve_case(cap, weights, values):
    # Many tiny cases: packed DP directly, minimal per-case overhead.
    if len(weights) <= 16 and cap <= 128:
        base = 0
        if 0 in weights:
            base = sum(v for w, v in zip(weights, values) if w == 0 and v > 0)
        items = [(w, v) for w, v in zip(weights, values) if 0 < w <= cap and v > 0]
        if not items:
            return base
        return base + packed_capacity(items, cap, sum(values))
    if sum(weights) <= cap:
        return sum(values)
    base = 0
    if 0 in weights:
        base = sum(v for w, v in zip(weights, values) if w == 0 and v > 0)
    items = [(w, v) for w, v in zip(weights, values) if 0 < w <= cap and v > 0]
    if not items:
        return base
    n = len(items)

    # Small capacity, many items: per-weight reduction, then packed DP.
    if cap <= 1024 and n > 32 * cap and n > 2000:
        items = reduce_by_weight(items, cap)
        return base + packed_capacity(items, cap, sum(v for _, v in items))

    # Everything usable may still fit once over-capacity items are dropped.
    total_v = sum(v for _, v in items)
    if sum(w for w, _ in items) <= cap:
        return base + total_v

    # Tiny DP-shaped case: packed capacity DP directly (constants cached).
    if n * (cap + 1) * (total_v.bit_length() + 1) <= 60000:
        return base + packed_capacity(items, cap, total_v)

    # LP relaxation in density order + greedy incumbent.
    ordered = sorted(((v / w, w, v) for w, v in items), reverse=True)
    pref_w = list(accumulate([w for _, w, _ in ordered], initial=0))
    pref_v = list(accumulate([v for _, _, v in ordered], initial=0))
    brk = bisect_right(pref_w, cap) - 1
    if brk >= n:
        return base + pref_v[n]
    lam = ordered[brk][0]
    lp_bound = pref_v[brk] + (cap - pref_w[brk]) * lam
    room = cap
    incumbent = 0
    for _, w, v in ordered:
        if w <= room:
            room -= w
            incumbent += v
    if lp_bound < incumbent + 0.9:
        return base + incumbent

    # Reduced-cost fixing: an item whose flip penalty exceeds the LP gap
    # (plus a safety margin) has the same status in every solution that
    # could beat the incumbent.  The rest form the core.
    threshold = lp_bound - incumbent + 2.0
    pre, post = ordered[:brk], ordered[brk:]
    fixed = [t for t in pre if t[2] - lam * t[1] > threshold]
    core = [t for t in pre if t[2] - lam * t[1] <= threshold]
    core += [t for t in post if lam * t[1] - t[2] <= threshold]
    fixed_w = sum(t[1] for t in fixed)
    fixed_v = sum(t[2] for t in fixed)
    cap2 = cap - fixed_w
    core = [t for t in core if t[1] <= cap2]
    if not core:
        return base + incumbent
    core_v = sum(t[2] for t in core)
    value_bound = min(core_v, int(lp_bound + 0.9) - fixed_v)
    core = [t for t in core if t[2] <= value_bound]
    if not core:
        return base + incumbent

    # Cost estimates (field-bit operations) for the two packed DPs.
    huge = 1 << 62
    cap_cost = (
        len(core) * (cap2 + 1) * (value_bound.bit_length() + 1)
        if cap2 <= 4000000
        else huge
    )
    max_core_w = max(t[1] for t in core)
    val_cost = (
        len(core) * (value_bound + 1) * ((cap2 + 1 + max_core_w).bit_length() + 1)
        if value_bound <= 4000000
        else huge
    )
    dp_cost = min(cap_cost, val_cost)

    # Branch-and-bound on a modest core, with a node budget scaled to the
    # fallback cost so a hard core never wastes more than the fallback.
    if len(core) <= 44:
        if dp_cost >= huge:
            # Near-uniform densities make branch-and-bound explode while
            # meet-in-the-middle is predictable; spend little there.
            node_cap = 4000 if core[0][0] < 3.0 * core[-1][0] else 20000
        else:
            node_cap = max(1000, min(30000, dp_cost // 1500))
        got = branch_and_bound(core, cap2, incumbent - fixed_v, node_cap)
        if got is not None:
            return base + max(incumbent, fixed_v + got)

    if dp_cost <= 60000000:
        plain = [(w, v) for _, w, v in core]
        if cap_cost <= val_cost:
            core_opt = packed_capacity(plain, cap2, value_bound)
        else:
            core_opt = packed_value(plain, cap2, value_bound)
        return base + max(incumbent, fixed_v + core_opt)
    if len(core) <= 34:
        return base + max(incumbent, fixed_v + meet_in_the_middle(core, cap2))
    got = branch_and_bound(core, cap2, incumbent - fixed_v, 1 << 62)
    return base + max(incumbent, fixed_v + got)


def main():
    in_path = None
    out_path = None
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = "/input/" + name
            out_path = "/output/" + name[:-3] + ".out"
            break
    if in_path is None and len(names) == 1:
        name = names[0]
        in_path = "/input/" + name
        out_path = "/output/" + name.rsplit(".", 1)[0] + ".out"
    if in_path is None:
        # Local-testing fallback only; grading always provides /input.
        if len(sys.argv) > 1:
            in_path = sys.argv[1]
            out_path = sys.argv[2] if len(sys.argv) > 2 else None
        elif os.environ.get("KNAPSACK_INPUT"):
            in_path = os.environ["KNAPSACK_INPUT"]
            out_path = os.environ.get("KNAPSACK_OUTPUT")
        if in_path is not None and out_path is None:
            out_path = in_path[:-3] + ".out" if in_path.endswith(".in") else in_path + ".out"
    if in_path is None:
        return
    with open(in_path, "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    if numbers:
        pos = 1
        for _ in range(numbers[0]):
            count = numbers[pos]
            cap = numbers[pos + 1]
            pos += 2
            weights = numbers[pos:pos + 2 * count:2]
            values = numbers[pos + 1:pos + 2 * count:2]
            pos += 2 * count
            answers.append(solve_case(cap, weights, values))
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    text = "\n".join(map(str, answers))
    if text:
        text += "\n"
    with open(out_path, "wb") as handle:
        handle.write(text.encode())


if __name__ == "__main__":
    main()
