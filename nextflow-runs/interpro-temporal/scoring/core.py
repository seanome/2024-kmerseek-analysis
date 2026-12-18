"""Temporal domains, coordinates zero based, end exclusive. Python >=3.10."""
from collections import Counter, defaultdict
from fractions import Fraction
import math
import random


def residues(row):
    out = set()
    for a, b in row["fragments"]:
        if type(a) != int or type(b) != int or not 0 <= a < b:
            raise ValueError("invalid interval")
        out.update(range(a, b))
    if not out:
        raise ValueError("empty instance")
    return out


def runs(values):
    parts = []
    for i in sorted(set(values)):
        if parts and parts[-1][1] == i:
            parts[-1][1] += 1
        else:
            parts.append([i, i + 1])
    return parts


def rank(rows, mode):
    """One query. Input contains no annotation fields needed for ranking."""
    if mode not in ("bits", "jaccard", "region_evalue"):
        raise ValueError("unsupported score")
    best, rejected = {}, Counter()
    for row in rows:
        if row["identical"] is True:
            rejected["identical"] += 1
            continue
        if row["identical"] is not False:
            raise ValueError("identical must be boolean")
        try:
            s = float(row[mode])
            e = float(row["evalue"]) if mode == "bits" else 0.
        except (ValueError, KeyError, TypeError):
            rejected["missing_or_malformed"] += 1
            continue
        if not math.isfinite(s) or not math.isfinite(e):
            rejected["nonfinite"] += 1
            continue
        if s < 0 or e < 0 or (mode == "jaccard" and s > 1):
            rejected["out_of_range"] += 1
            continue
        t = row["target"]
        strength = -s if mode == "region_evalue" else s
        key = (-strength, e, t, tuple(row["coordinates"]), row["id"])
        if t not in best or key < best[t][0]:
            best[t] = key, dict(row, strength=strength)
    return {"hits": [dict(r, rank=i) for i, (_, r) in
                     enumerate(sorted(best.values())[:100], 1)],
            "rejected": dict(rejected), "distinct": len(best)}


def traceback(target, query):
    import Bio
    from Bio import Align
    from Bio.Align import substitution_matrices
    if Bio.__version__ != "1.85":
        raise RuntimeError("requires biopython==1.85")
    aligner = Align.PairwiseAligner(mode="local")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aln = next(iter(aligner.align(target, query)), None)
    if aln is None:
        return {}
    return {int(i): int(j) for i, j in zip(*aln.indices) if i >= 0 and j >= 0}


def project(calls, mapping, length):
    out = []
    for row in calls:
        a = residues(row)
        if max(a) >= length:
            raise ValueError("target call outside sequence")
        b = {mapping[i] for i in a if i in mapping}
        if 2 * len(b) >= len(a):
            out.append(dict(row, fragments=runs(b), mapped=len(b), size=len(a)))
    return out


def transfer(ranked, targets, query, align=traceback):
    if not ranked["hits"]:
        return {"status": "no_hit", "strength": None, "calls": [], "families": []}
    h = ranked["hits"][0]
    target = targets[h["target"]]
    calls = target["calls"]
    mapped = project(calls, align(target["sequence"], query),
                     len(target["sequence"])) if calls else []
    return dict(target=h["target"], strength=h["strength"], calls=mapped,
                families=sorted(set(r["acc"] for r in calls)),
                status="mapped" if mapped else "unprojectable" if calls else "unlabelled")


def match(left, right, threshold=80):
    """Single accession. Hungarian min-cost assignment with zero-weight padding."""
    a, b = list(map(residues, left)), list(map(residues, right))
    n = max(len(a), len(b))
    cost = [[0] * n for _ in range(n)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            k = len(x & y)
            if 100 * k >= threshold * max(len(x), len(y)):
                cost[i][j] = -(n + 1) - Fraction(k, len(x | y))
    u, v, p, prev = ([0] * (n + 1) for _ in range(4))
    for i in range(1, n + 1):
        p[0], j = i, 0
        used, dist = set(), [math.inf] * (n + 1)
        while p[j]:
            used.add(j)
            r = p[j]
            for k in range(1, n + 1):
                if k in used:
                    continue
                d = cost[r-1][k-1] - u[r] - v[k]
                if d < dist[k]:
                    dist[k], prev[k] = d, j
            step, nxt = min((dist[k], k) for k in range(1, n+1) if k not in used)
            for k in range(n + 1):
                if k in used:
                    u[p[k]] += step
                    v[k] -= step
                else:
                    dist[k] -= step
            j = nxt
        while j:
            p[j] = p[prev[j]]
            j = prev[j]
    return sorted((p[j]-1, j-1) for j in range(1, n+1) if cost[p[j]-1][j-1])


def group(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["acc"]].append(dict(r, fragments=runs(residues(r))))
    for group_rows in by.values():
        group_rows.sort(key=lambda r: (r["fragments"], r["id"]))
    return by


def additions(old, predicted, domains):
    occupied = set().union(*map(residues, old))
    seen, out = set(), []
    for r in sorted(predicted, key=lambda r: r["id"]):
        key = r["acc"], frozenset(residues(r))
        if key[0] in domains and not key[1] & occupied and key not in seen:
            seen.add(key)
            out.append(dict(r, fragments=runs(key[1])))
    return out


def delta(old, new, stable_domains, threshold=80):
    """All Pfam calls on each side. stable_domains is the strict two-release mask."""
    a, b = group(old), group(new)
    occupied = set().union(*map(residues, old))
    ledger = []
    for acc in sorted(a.keys() | b.keys()):
        x, y = a[acc], b[acc]
        pairs = match(x, y, threshold)
        local = []
        for side, rows, other, matched, change in [
            ("old", x, y, dict(pairs), "loss"),
            ("new", y, x, {j: i for i, j in pairs}, "gain")]:
            union = set().union(*map(residues, other))
            for i, r in enumerate(rows):
                loc = residues(r)
                mate = other[matched[i]] if i in matched else None
                if mate:
                    state = "unchanged" if loc == residues(mate) else "shifted"
                else:
                    state = "remodelled" if loc & union else change
                local.append(dict(r, side=side, status=state, mate=mate and mate["id"],
                                  prior_fraction=len(loc & occupied)/len(loc),
                                  eligible=state == "gain" and acc in stable_domains
                                  and not (loc & occupied)))
        moved = {"gain", "loss"} <= {r["status"] for r in local}
        ledger.extend(dict(r, relocation=moved and r["status"] in ("gain", "loss"))
                      for r in local)
    return ledger


def tune(rows):
    buckets = Counter()
    n = 0
    seen = set()
    for r in rows:
        if r["split"] != "dev" or r["seed"] not in (0, 1) or r["complete"] is not True:
            raise ValueError("requires complete dev real and seed-1 decoy jobs")
        key = r["query"], r["seed"]
        if key in seen:
            raise ValueError("duplicate query")
        seen.add(key)
        n += r["seed"]
        if r["strength"] is not None:
            if not math.isfinite(r["strength"]):
                raise ValueError("invalid strength")
            buckets[r["strength"]] += len(r["calls"]) * r["seed"]
        elif r["calls"]:
            raise ValueError("no hit with calls")
    if not n:
        raise ValueError("no valid decoys")
    curve = [{"cutoff": "reject", "count": 0}]
    total = 0
    for s in sorted(buckets, reverse=True):
        total += buckets[s]
        curve.append(dict(cutoff=s, count=total))
    curve.append(dict(cutoff="accept", count=total))
    return dict(n=n, curve=curve,
                cutoff=next(r["cutoff"] for r in reversed(curve) if 100*r["count"] <= n))


def apply(row, cutoff):
    s = row["strength"]
    return row["calls"] if s is not None and (cutoff == "accept" or
            cutoff != "reject" and s >= cutoff) else []


def ratio(a, b):
    return a/b if b else None


def score(rows, threshold=80):
    tp = proposed = eligible = covered = predicted = actual = empty = 0
    hits, seen, blocks = [], set(), []
    for r in rows:
        q = r["query"]
        if q in seen:
            raise ValueError("duplicate query")
        seen.add(q)
        a, b = group(r["gains"]), group(r["calls"])
        empty += not b
        for acc in sorted(a.keys() | b.keys()):
            x, y = a[acc], b[acc]
            pairs = match(x, y, threshold)
            blocks.append(dict(query=q, cluster=r["cluster"], acc=acc,
                               tp=len(pairs), eligible=len(x), proposed=len(y)))
            tp += len(pairs)
            proposed += len(y)
            eligible += len(x)
            ax, by = (set().union(*map(residues, z)) for z in (x, y))
            covered += len(ax & by)
            predicted += len(by)
            actual += len(ax)
            for i, j in pairs:
                u, v = residues(x[i]), residues(y[j])
                hits.append(dict(query=q, acc=acc, gain=x[i]["id"], call=y[j]["id"],
                                 iou=len(u & v)/len(u | v),
                                 start=min(v)-min(u), end=max(v)-max(u)))
    return dict(queries=len(seen), abstentions=empty, tp=tp, proposed=proposed,
                unconfirmed=proposed-tp, eligible=eligible, recall=ratio(tp, eligible),
                confirmed_fraction=ratio(tp, proposed), matches=hits, blocks=blocks,
                residues=dict(tp=covered, proposed=predicted, eligible=actual,
                              recall=ratio(covered, actual), confirmation=ratio(covered, predicted)))


def contrast(rows):
    result = {}
    for field in ["cluster", "acc"]:
        grouped = defaultdict(lambda: [0, 0])
        if field == "cluster":
            for r in rows:
                grouped[r["cluster"]] = [0, 0]
        for arm, sign in [("left", 1), ("right", -1)]:
            for block in score([dict(r, calls=r[arm]) for r in rows])["blocks"]:
                g = grouped[block[field]]
                g[0] += sign*block["tp"]
                if sign == 1:
                    g[1] += block["eligible"]
        groups = [grouped[k] for k in sorted(grouped)]
        n = sum(b > 0 for a, b in groups)
        rng = random.Random(20261218)
        values = []
        for _ in range(2000):
            a = b = 0
            for x, y in rng.choices(groups, k=len(groups)):
                a += x
                b += y
            if b:
                values.append(a/b)
        values.sort()

        def quantile(f):
            i = (len(values)-1)*f
            return values[int(i)] + (i-int(i))*(values[math.ceil(i)]-values[int(i)])

        result[field] = dict(contributing=n, undefined=2000-len(values),
                             difference=ratio(sum(x for x,y in groups), sum(y for x,y in groups)),
                             ci=[quantile(.025), quantile(.975)] if n >= 2 and values else None)
    return result
