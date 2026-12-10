"""Exact 0/1 knapsack batch solver (make.fun program/v1 entry).

The grader mounts one batch at /input/<id>.in; answers go to
/output/<id>.out, one optimum per line.  Input is whitespace separated
integers: T, then per case N W and N weight/value pairs.

Strategy, chosen per case so every regime in the brief stays fast:
  * everything fits -> plain sum;
  * tiny capacity with a flood of items -> keep only the best few items
    of each weight, then a packed DP;
  * small DP-shaped cases -> SWAR packed-field DP over one big int
    (capacity axis, or value axis when values are the small side);
  * otherwise sort by density, take the LP relaxation break point,
    fix every item whose reduced-cost penalty beats the LP gap, and
    solve the remaining core exactly (branch-and-bound with a
    fractional bound, packed DP, or meet-in-the-middle for a hard
    core).  All paths are exact; floats only guide pruning with a
    safety margin, never the answer itself.
"""

import os
import sys
from bisect import bisect_right
from itertools import accumulate, repeat

# Cache of SWAR constants keyed by (field count, field width) packed
# into one int.  Many small cases share the same geometry.
_swar_cache = {}


def _field_constants(field_count, field_width):
    """(ones, top_bits, whole_mask, one_field) for a packed table.

    ones carries a 1 in the lowest bit of each field, top_bits the
    guard bit of each field, whole_mask covers exactly field_count
    fields, and one_field is a single field of all ones.
    """
    cache_key = field_count * 128 + field_width
    cached = _swar_cache.get(cache_key)
    if cached is not None:
        return cached
    total_bits = field_width * field_count
    ones = ((1 << total_bits) - 1) // ((1 << field_width) - 1)
    cached = (ones, ones << (field_width - 1), (1 << total_bits) - 1,
              (1 << field_width) - 1)
    if field_count <= 2048:
        _swar_cache[cache_key] = cached
    return cached


def dp_over_capacity(items, cap, bound):
    """Optimum value with total weight <= cap, via packed fields.

    Field c of the big int holds the best value using weight at most
    c.  Taking an item adds its value to every field at once, shifts
    the fields up by its weight (fields below the weight become zero,
    so nothing phantom-feasible appears), and a SWAR max keeps the
    better of take/skip per field.  Field width leaves one guard bit
    above `bound`, so a field can never carry into its neighbour.
    Requires every item weight <= cap and value <= bound.
    """
    field_width = bound.bit_length() + 1
    ones, top_bits, whole_mask, one_field = _field_constants(cap + 1, field_width)
    table = 0
    top_shift = field_width - 1
    for weight, value in items:
        shifted = ((table + value * ones) << (weight * field_width)) & whole_mask
        # The guard bit of (shifted - table) marks fields where taking
        # this item is at least as good as skipping it.
        better = ((shifted | top_bits) - table) & top_bits
        table ^= (table ^ shifted) & ((better >> top_shift) * one_field)
    return table >> (cap * field_width)


def dp_over_value(items, cap, bound):
    """Optimum value (at most `bound`) with total weight <= cap.

    Field x holds the minimum weight achieving value exactly x,
    capped at cap + 1 (infinity).  Taking an item adds its weight to
    every field and shifts fields up by its value; the low fields the
    shift vacates are forced back to infinity.  A SWAR min merges
    take/skip, then doubling passes turn the table into suffix minima
    (min weight for value at least x) and a binary search reads off
    the largest reachable value within cap.
    """
    unreachable = cap + 1
    heaviest = max(weight for weight, _ in items)
    priciest = max(value for _, value in items)
    field_width = (unreachable + heaviest).bit_length() + 1
    field_count = bound + 1
    ones, top_bits, whole_mask, one_field = _field_constants(field_count, field_width)
    unreachable_all = unreachable * ones
    # Field 0 starts at weight 0; every other field is unreachable.
    table = unreachable_all - unreachable
    low_fill = {}
    top_shift = field_width - 1
    for weight, value in items:
        fill = low_fill.get(value)
        if fill is None:
            fill = unreachable * (ones >> ((field_count - value) * field_width))
            low_fill[value] = fill
        shifted = (((table + weight * ones) << (value * field_width)) & whole_mask) | fill
        better = ((table | top_bits) - shifted) & top_bits
        table ^= (table ^ shifted) & ((better >> top_shift) * one_field)
    # Doubling passes: suffix[x] becomes the min weight reaching >= x.
    suffix = table
    step = 1
    while step <= bound:
        pulled = ((suffix >> (step * field_width))
                  | (unreachable_all << ((field_count - step) * field_width))) & whole_mask
        better = ((suffix | top_bits) - pulled) & top_bits
        suffix ^= (suffix ^ pulled) & ((better >> top_shift) * one_field)
        step += step
    # Largest value whose suffix minimum still fits the capacity.
    low, high = 0, bound
    while low < high:
        middle = (low + high + 1) // 2
        if ((suffix >> (middle * field_width)) & one_field) <= cap:
            low = middle
        else:
            high = middle - 1
    return low


def branch_and_bound(ws, vs, ds, cap, best, node_cap):
    """Exact search over a density-sorted core (parallel lists).

    The bound at a node is the fractional-knapsack fill of the
    remaining room, read from prefix sums with one bisect.  Returns
    the best core value found (at least `best`), or None when the
    node budget runs out so the caller can fall back to a DP.
    Pruning at bound <= best + 0.5 is safe: values are integers and
    float error in the bound is far below 0.5 at these magnitudes.
    """
    count = len(ws)
    cum_w = list(accumulate(ws, initial=0))
    cum_v = list(accumulate(vs, initial=0))
    whole_w, whole_v = cum_w[count], cum_v[count]
    pending = [(0, cap, 0)]
    visited = 0
    while pending:
        idx, room, taken_v = pending.pop()
        visited += 1
        if visited > node_cap:
            return None
        while idx < count and ws[idx] > room:
            idx += 1
        if idx >= count:
            if taken_v > best:
                best = taken_v
            continue
        if room >= whole_w - cum_w[idx]:
            tot = taken_v + whole_v - cum_v[idx]
            if tot > best:
                best = tot
            continue
        # Fractional fill: whole items up to `fill`, then part of it.
        fill = bisect_right(cum_w, cum_w[idx] + room, idx, count + 1) - 1
        bound = (taken_v + cum_v[fill] - cum_v[idx]
                 + (room - cum_w[fill] + cum_w[idx]) * ds[fill])
        if bound <= best + 0.5:
            continue
        pending.append((idx + 1, room, taken_v))
        pending.append((idx + 1, room - ws[idx], taken_v + vs[idx]))
    return best


def meet_in_the_middle(ws, vs, cap):
    """Exact optimum for a hard core by splitting it in half.

    Right-half subsets are packed into single keys (weight in the
    high bits, value in the low bits) so one sort orders them by
    weight; a scan keeps the Pareto frontier (strictly increasing
    value).  Each left-half subset then asks the frontier for the
    best right value that still fits, answered for all subsets at
    once with map() over the C bisect.
    """
    n = len(ws)
    half = n // 2
    right_w, right_v = ws[half:], vs[half:]
    left_w, left_v = ws[:half], vs[:half]
    value_bits = sum(right_v).bit_length()
    keys = [0]
    for w, v in zip(right_w, right_v):
        delta = (w << value_bits) | v
        keys += [x + delta for x in keys]
    keys.sort()
    mask = (1 << value_bits) - 1
    front_w = []
    front_v = [-1 << 62]  # sentinel at index 0 for infeasible queries
    add_w, add_v = front_w.append, front_v.append
    best_v = -1
    for k in keys:
        w = k >> value_bits
        if w > cap:
            break
        v = k & mask
        if v > best_v:
            add_w(w)
            add_v(v)
            best_v = v
    sub_w = [0]
    sub_v = [0]
    for w, v in zip(left_w, left_v):
        sub_w += [x + w for x in sub_w]
        sub_v += [x + v for x in sub_v]
    slots = map(bisect_right, repeat(front_w), map(cap.__sub__, sub_w))
    return max(map(int.__add__, sub_v, map(front_v.__getitem__, slots)))


def trim_by_weight(ws, vs, cap):
    """Keep only the floor(cap / w) most valuable items of each weight.

    No feasible set uses more than that many items of one weight, and
    it would always pick the most valuable ones, so the rest can go.
    Turns a flood of tiny-weight items into a few hundred survivors.
    """
    buckets = [[] for _ in range(cap + 1)]
    for w, v in zip(ws, vs):
        if w <= cap and v > 0:
            buckets[w].append(v)
    kept = []
    for w in range(1, cap + 1):
        bucket = buckets[w]
        limit = cap // w
        if len(bucket) > limit:
            bucket.sort(reverse=True)
            del bucket[limit:]
        kept += [(w, v) for v in bucket]
    return kept


def solve_case(cap, ws, vs):
    """Exact optimum for one case.  ws/vs are parallel lists."""
    n = len(ws)
    if n == 0:
        return 0
    # Small DP-shaped case first: packed DP straight away, no sorting
    # and no preliminary scans.  (Zero-weight items are fine here:
    # they shift by zero fields and add their value everywhere.)
    if n <= 20 and cap <= 256:
        items = [(w, v) for w, v in zip(ws, vs) if w <= cap and v > 0]
        if not items:
            return 0
        return dp_over_capacity(items, cap, sum(vs))
    if sum(ws) <= cap:
        return sum(vs)
    base = 0
    if n <= 4000 and 0 in ws:
        # Zero-weight items (outside the stated bounds, handled anyway):
        # take every positive one, then solve the rest normally.
        base = sum(v for w, v in zip(ws, vs) if w == 0 and v > 0)
        pairs = [(w, v) for w, v in zip(ws, vs) if w > 0]
        if not pairs:
            return base
        ws = [p[0] for p in pairs]
        vs = [p[1] for p in pairs]
        n = len(ws)
        if sum(ws) <= cap:
            return base + sum(vs)

    # A flood of items against a tiny capacity: trim, then packed DP.
    if cap <= 1024 and n > 2000 and n > 32 * cap:
        kept = trim_by_weight(ws, vs, cap)
        if not kept:
            return base
        return base + dp_over_capacity(kept, cap, sum(v for _, v in kept))

    # Many items but most too heavy to use: drop them once, up front.
    if n > 1500 and max(ws) > cap:
        pairs = [(w, v) for w, v in zip(ws, vs) if 0 < w <= cap and v > 0]
        if not pairs:
            return base
        ws = [p[0] for p in pairs]
        vs = [p[1] for p in pairs]
        n = len(ws)
        if sum(ws) <= cap:
            return base + sum(vs)

    # Density order via an index sort: sorting plain indices with a
    # list __getitem__ key beats building and comparing tuples.
    dens = [v / w for w, v in zip(ws, vs)]
    order = sorted(range(n), key=dens.__getitem__, reverse=True)
    ow = [ws[k] for k in order]
    ov = [vs[k] for k in order]

    # LP relaxation: take items in density order until one breaks.
    room = cap
    pre_v = 0
    i = 0
    while i < n and ow[i] <= room:
        room -= ow[i]
        pre_v += ov[i]
        i += 1
    if i >= n:
        return base + pre_v
    lam = dens[order[i]]
    lp_bound = pre_v + room * lam

    # Greedy incumbent: keep scanning, take whatever still fits.
    incumbent = pre_v
    rest = room
    for k in range(i, n):
        if ow[k] <= rest:
            rest -= ow[k]
            incumbent += ov[k]
    if lp_bound < incumbent + 0.9:
        # No integer solution can beat the incumbent.
        return base + incumbent

    # Reduced-cost fixing: flipping an item whose penalty
    # |v - lam*w| exceeds the LP gap (plus margin) can never beat
    # the incumbent, so pre-break items with a large penalty are in
    # every contender and post-break ones are in none.  The items
    # left undecided form the core.
    threshold = lp_bound - incumbent + 2.0
    core_idx = []
    fixed_w = fixed_v = 0
    for k in range(n):
        penalty = ov[k] - lam * ow[k]
        if -threshold <= penalty <= threshold:
            core_idx.append(k)
        elif k < i and penalty > threshold:
            fixed_w += ow[k]
            fixed_v += ov[k]
    core_cap = cap - fixed_w
    core_idx = [k for k in core_idx if ow[k] <= core_cap]
    if not core_idx:
        return base + incumbent
    cw = [ow[k] for k in core_idx]
    cv = [ov[k] for k in core_idx]
    cd = [dens[order[k]] for k in core_idx]
    core_n = len(cw)
    need = incumbent - fixed_v  # core value that merely ties greedy

    # Rough packed-DP cost in field-bit operations, arithmetic only:
    # the exact bound is only needed if the search below fails.
    value_bound = int(lp_bound + 0.9) - fixed_v
    huge = 1 << 62
    cap_cost = core_n * (core_cap + 1) * (value_bound.bit_length() + 1) if core_cap <= 4000000 else huge
    val_cost = (
        core_n * (value_bound + 1) * ((2 * core_cap + 1).bit_length() + 1)
        if value_bound <= 4000000
        else huge
    )
    dp_cost = cap_cost if cap_cost < val_cost else val_cost

    # Branch-and-bound first on a modest core, with a node budget
    # scaled to the fallback so a hard core never wastes much time.
    if core_n <= 44:
        if dp_cost >= huge:
            # Density spread predicts the search size: near-identical
            # densities (subset-sum-like) explode, so go straight to
            # meet-in-the-middle; a modest spread usually finishes
            # well inside the budget and beats enumerating halves.
            ratio = cd[0] / cd[-1] if cd[-1] > 0 else huge
            node_cap = 1000 if ratio < 1.002 else 30000
        else:
            node_cap = max(1000, min(30000, dp_cost // 1500))
        got = branch_and_bound(cw, cv, cd, core_cap, need, node_cap)
        if got is not None:
            return base + max(incumbent, fixed_v + got)

    if dp_cost <= 60000000:
        items = list(zip(cw, cv))
        bound = max(value_bound, max(cv))
        if cap_cost <= val_cost:
            core_opt = dp_over_capacity(items, core_cap, bound)
        else:
            core_opt = dp_over_value(items, core_cap, bound)
        return base + max(incumbent, fixed_v + core_opt)
    if core_n <= 34:
        return base + max(incumbent, fixed_v + meet_in_the_middle(cw, cv, core_cap))
    got = branch_and_bound(cw, cv, cd, core_cap, need, huge)
    return base + max(incumbent, fixed_v + got)


def _locate_batch():
    """(input path, output path) for the mounted batch, or argv fallback."""
    try:
        mounted = sorted(os.listdir("/input"))
    except OSError:
        mounted = []
    chosen = next((name for name in mounted if name.endswith(".in")), None)
    if chosen is None and len(mounted) == 1:
        chosen = mounted[0]
    if chosen is not None:
        stem = chosen[:-3] if chosen.endswith(".in") else chosen.rsplit(".", 1)[0]
        return "/input/" + chosen, "/output/" + stem + ".out"
    if len(sys.argv) > 1:  # local testing; grading always mounts /input
        return sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1] + ".out"
    return None, None


def main():
    source, target = _locate_batch()
    if source is None:
        return
    with open(source, "rb") as stream:
        flat = list(map(int, stream.read().split()))
    lines = []
    cursor = 1
    for _ in range(flat[0] if flat else 0):
        item_count, capacity = flat[cursor], flat[cursor + 1]
        cursor += 2
        weights = flat[cursor:cursor + 2 * item_count:2]
        values = flat[cursor + 1:cursor + 2 * item_count:2]
        cursor += 2 * item_count
        lines.append(str(solve_case(capacity, weights, values)))
    folder = os.path.dirname(target)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(target, "w") as stream:
        stream.write("\n".join(lines) + ("\n" if lines else ""))


if __name__ == "__main__":
    main()
