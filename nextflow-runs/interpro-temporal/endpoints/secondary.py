"""Score normalized, frozen inputs from stdin. Results are JSON on stdout."""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from statistics import mean


def avg(values):
    values = list(values)
    return mean(values) if values else None


def chance(n, m, depth):
    """P(at least one positive) with uniform sampling without replacement."""
    if not 0 <= m <= n or not 0 <= depth <= n:
        raise ValueError("invalid population")
    if depth > n - m:
        return 1.0
    return -math.expm1(sum(math.log1p(-m / (n-i)) for i in range(depth)))


def retrieval(reference, membership, queries, rankings, entries, strata=None, draws=1000):
    # Inputs are unique sequence IDs from disjoint clusters. Empty lists are explicit.
    pool = set(reference)
    if (len(pool) != len(reference) or set(membership) != pool or pool.intersection(queries)
            or set(queries) != set(rankings)):
        raise ValueError("incomplete or overlapping universe")
    allowed = set(entries)
    positives = defaultdict(set)
    for target, labels in membership.items():
        for entry in allowed.intersection(labels):
            positives[entry].add(target)
    rows, missing = [], []
    for q in sorted(queries):
        ranked = rankings[q]
        if len(set(ranked)) != len(ranked) or not pool.issuperset(ranked):
            raise ValueError("duplicate or foreign target")
        for entry in sorted(allowed.intersection(queries[q])):
            m = len(positives[entry])
            if not m:
                missing.append([q,entry])
                continue
            rank = next((i for i,t in enumerate(ranked[:100],1) if t in positives[entry]),None)
            row = dict(query=q, entry=entry, positives=m, rank=rank, rr100=1/rank if rank else 0)
            for k in (1,10,100):
                row[f"hit{k}"] = int(rank is not None and rank <= k)
                row[f"expected{k}"] = chance(len(pool),m,min(k,len(ranked)))
            rows.append(row)
    metrics = {}
    for metric in ("hit1","hit10","hit100","rr100"):
        groups = defaultdict(list)
        for row in rows:
            groups[row["entry"]].append(row[metric])
        metrics[metric] = dict(micro=avg(r[metric] for r in rows),
                               macro=avg(mean(g) for g in groups.values()))
    result = dict(n=len(pool), tasks=rows, no_reference=missing, metrics=metrics)
    if strata is not None and rows:
        if set(strata) != pool or draws < 1:
            raise ValueError("incomplete strata or invalid replicate count")
        bins = defaultdict(list)
        for t in sorted(pool):
            kingdom, length = strata[t]
            if not kingdom or type(length) != int or length <= 0:
                raise ValueError("invalid stratum")
            bins[kingdom, sum(length >= b for b in (100,300,600))].append(t)
        rng = random.Random(20261218)
        null = []
        for _ in range(draws):
            lookup = {}
            for group in bins.values():
                shuffled = group.copy()
                rng.shuffle(shuffled)
                lookup.update(zip(group, shuffled))
            null.append(mean(any(r["entry"] in membership[lookup[t]]
                                 for t in rankings[r["query"]][:10]) for r in rows))
        result.update(null_hit10=null, singleton_targets=sum(len(g)==1 for g in bins.values()))
    return result


def go(queries, old, later, predictions, parents, root, high_throughput=False, propagate=True):
    """One ontology at a time. Canonical t0 terms and unambiguous evidence rows."""
    cohort = set(queries)
    if (len(cohort) != len(queries) or root not in parents or set(old)!=cohort or
            set(later)!=cohort or any(set(p)!=cohort for p in predictions.values())):
        raise ValueError("missing protein, extra protein or missing root")
    codes = set("EXP IDA IPI IMP IGI IEP".split())
    if high_throughput:
        codes.update("HTP HDA HMP HGI HEP".split())

    def closure(terms):
        result = set()
        stack = list(terms)
        while stack:
            term = stack.pop()
            if term not in parents:
                raise ValueError("unmapped prediction or ontology edge")
            if term not in result:
                result.add(term)
                if propagate:
                    stack.extend(parents[term])
        return result - {root}

    def evidence(rows):
        pos, neg = set(), set()
        for term, code, qualifier in rows:
            if code in codes:
                (neg if "NOT" in qualifier.split("|") else pos).add(term)
        return pos, neg

    truth, counts = {}, defaultdict(int)
    for q in sorted(cohort):
        prior, negative = evidence(old[q])
        positive, later_negative = evidence(later[q])
        if prior:
            counts["prior_knowledge"] += 1
        elif positive & (negative | later_negative):
            counts["conflict"] += 1
        else:
            counts["unmapped_terms"] += len(positive - parents.keys())
            actual = closure(positive & parents.keys())
            if actual:
                truth[q] = actual
            else:
                counts["no_scoreable_gain"] += 1
    results, calls = {}, {}
    for method, pred in predictions.items():
        calls[method] = c = {q:closure(pred[q]) for q in sorted(cohort)}
        p = avg(len(c[q]&truth[q])/len(c[q]) for q in truth if c[q])
        r = avg(len(c[q]&truth[q])/len(truth[q]) for q in truth)
        f = None if p is None or r is None else (2*p*r/(p+r) if p+r else 0)
        results[method] = dict(precision=p,recall=r,f1=f,called=sum(bool(c[q]) for q in truth),
                               called_all=sum(map(bool,c.values())))
    increment = None
    if {"ips","kmerseek","mmseqs2"} <= calls.keys():
        increment = dict(both=0,kmerseek=0,mmseqs2=0,neither=0)
        for q, terms in truth.items():
            if not calls["ips"][q]:
                k = bool(terms & calls["kmerseek"][q])
                m = bool(terms & calls["mmseqs2"][q])
                increment["both" if k and m else "kmerseek" if k else "mmseqs2" if m else "neither"] += 1
    return dict(total=len(cohort),eligible=len(truth),audit=counts,metrics=results,no_ips=increment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint",choices=["retrieval","go"])
    fn = retrieval if parser.parse_args().endpoint == "retrieval" else go
    print(json.dumps(fn(**json.load(sys.stdin)), sort_keys=True, allow_nan=False))
