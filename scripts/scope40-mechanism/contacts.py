"""Audit the frozen directed cohort and score independently validated seed traces."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASELINE = "22ad7636f2e37bbeecfd17527776e265e46ff2b2e2a4d246e1ea93621b0a6a21"
SEED = 20261218
COMPONENTS = {"ATP", "GTP", "NAD", "NAP", "FAD"}
DOMINANT = ("c.37.1", "c.2.1", "c.3.1")
CUTOFFS = (4.0, 3.5, 5.0)


def read_cohort(path):
    pairs = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["query"], row["target"]
            q, t = row["q_sccs"], row["t_sccs"]
            a, b = q.rsplit(".", 1)[0], t.rsplit(".", 1)[0]
            fold = a.rsplit(".", 1)[0]
            level = "family" if q == t else "superfamily" if a == b else "fold"
            if (key in pairs or key[0] == key[1] or fold != b.rsplit(".", 1)[0]
                    or level != row["label"] or len(q.split(".")) != 4 or len(t.split(".")) != 4):
                raise ValueError(f"invalid pair or hierarchy {key}")
            settings = sorted(set(row["settings"].split(";")))
            if len(settings) != int(row["n_settings"]) or "" in settings:
                raise ValueError(f"invalid settings {key}")
            pairs[key] = dict(qid=key[0], tid=key[1], query_sf=a, target_sf=b,
                              fold=fold, level=level, settings=settings,
                              lengths=[int(row["q_len"]), int(row["t_len"])])
    return pairs


def geometry(domain):
    """Build phosphate distance vector from reviewed experimental heavy atoms."""
    if domain.get("assembly_verified") is not True:
        return None
    residues = domain["residues"]
    atoms = [r["xyz"] if r and r["complete"] is True else [] for r in residues]
    ligand_atoms = []
    for lig in domain["ligands"]:
        if lig["ccd"] not in COMPONENTS or lig.get("verified") is not True:
            continue
        coords = lig["xyz"]
        phosphate = lig["phosphate"]
        if not phosphate or any(atom not in coords for atom in phosphate):
            continue
        for v in coords.values():
            validate_xyz(v)
        # Keep binding eligibility independent of the seed and of the contact cutoff.
        if any(math.dist(validate_xyz(x), y) <= 5 for group in atoms for x in group
               for y in coords.values()):
            ligand_atoms.extend(coords[name] for name in phosphate)
    if not ligand_atoms:
        return None
    result = []
    previous = None
    seen = set()
    for r, group in zip(residues, atoms):
        segment = r["segment"] if r else None
        if segment is not None and segment != previous:
            if segment in seen:
                raise ValueError("segment IDs must denote contiguous runs")
            seen.add(segment)
        previous = segment
        if not group or not segment:
            result.append(None)
        else:
            distance = min(math.dist(validate_xyz(x), y) for x in group for y in ligand_atoms)
            result.append((segment, distance))
    return result


def validate_xyz(v):
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError("invalid coordinates")
    return v


def sample_indices(size, rng):
    if size <= 1000:
        return range(size)
    # Floyd sampling avoids materializing the product, even above sys.maxsize.
    chosen = set()
    for high in range(size - 1000, size):
        i = rng.randrange(high + 1)
        chosen.add(high if i in chosen else i)
    return sorted(chosen)


def score(pair, trace, domains):
    if not trace or trace.get("verified") is not True:
        return {"status": "missing_trace"}
    seeds = trace["seeds"]
    if {s["setting"] for s in seeds} != set(pair["settings"]):
        return {"status": "incomplete_trace"}
    sides = [domains.get(pair[k]) for k in ("qid", "tid")]
    if any(v is None for v in sides):
        return {"status": "unavailable_structure_or_ligand"}
    if list(map(len, sides)) != pair["lengths"]:
        raise ValueError("sequence length mismatch")
    links = set()
    used = defaultdict(set)
    for s in seeds:
        k = s["k"]
        if type(k) is not int or k <= 0 or f".k{k}." not in s["setting"]:
            raise ValueError("invalid seed length")
        for side, start in enumerate((s["q"], s["t"])):
            v = sides[side]
            if type(start) is not int or start < 0 or start + k > len(v):
                raise ValueError("invalid trace offset")
            window = v[start:start+k]
            if None in window or len({r[0] for r in window}) != 1:
                return {"status": "unobservable_or_discontinuous_seed"}
            used[side, window[0][0]].update(range(start, start + k))
        links.update((s["q"] + i, s["t"] + i) for i in range(k))

    shifts = {}
    for (side, segment), positions in used.items():
        v = sides[side]
        shifts[side, segment] = [
            d for d in range(-min(positions), len(v) - max(positions))
            if all(v[i+d] and v[i+d][0] == segment for i in positions)
        ]
    total = math.prod(map(len, shifts.values()))
    if total < 2:
        return {"status": "no_alternative_placement", "placements": total}

    def nearest(translation):
        # Minimum over linked offsets of the larger of the two contact distances.
        return min(max(sides[side][i + translation[side, sides[side][i][0]]][1]
                       for side, i in enumerate(link)) for link in links)

    observed = nearest(dict.fromkeys(shifts, 0))
    seed = f"{SEED}|{pair['qid']}|{pair['tid']}".encode()
    draws = sample_indices(total, random.Random(hashlib.sha256(seed).digest()))
    null = []
    for index in draws:
        move = {}
        for key in sorted(shifts):
            index, digit = divmod(index, len(shifts[key]))
            move[key] = shifts[key][digit]
        null.append(nearest(move))
    return dict(status="eligible", placements=total, draws=len(null), distance=observed,
                scores={str(c): [int(observed <= c), sum(x <= c for x in null)/len(null)]
                        for c in CUTOFFS})


def summarize(rows, cutoff, exclude):
    cohort = [p for p in rows if p["query_sf"] not in exclude and p["target_sf"] not in exclude]
    status = Counter(p["status"] for p in cohort)
    counts = defaultdict(list)
    observed = expected = 0
    for p in cohort:
        if p["status"] == "eligible":
            x, y = p["scores"][str(cutoff)]
            observed += x
            expected += y
            counts[p["fold"]].append(x-y)
    result = dict(excluded=list(exclude), cutoff=cutoff, cohort=len(cohort),
                  statuses=dict(status), folds=len(counts), descriptive=len(counts) < 20,
                  available=bool(counts))
    n = status["eligible"]
    if not n:
        return result
    blocks = [(sum(v), len(v)) for _, v in sorted(counts.items())]
    reps = []
    if len(blocks) > 1:
        rng = random.Random(SEED)
        for _ in range(2000):
            values, sizes = zip(*rng.choices(blocks, k=len(blocks)))
            reps.append(sum(values)/sum(sizes))
    bounds = statistics.quantiles(reps, n=40, method="inclusive") if reps else []
    result.update(observed=observed, expected=expected, difference=(observed-expected)/n,
                  log2_ratio=math.log2(observed/expected) if observed and expected else None,
                  replicates=len(reps), interval=[bounds[0], bounds[-1]] if reps else None)
    return result


def load_rows(path, keys):
    out = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[k] for k in keys)
            if key in out:
                raise ValueError(f"duplicate {key}")
            out[key] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--domains", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--require-baseline", action="store_true")
    args = parser.parse_args()
    if bool(args.domains) != bool(args.traces):
        parser.error("supply both --domains and --traces or neither")
    pairs = read_cohort(args.pairs)
    counts = Counter(p["level"] for p in pairs.values())
    unordered = len({tuple(sorted(k)) for k in pairs})
    if args.require_baseline and (unordered != 1805 or counts != dict(
            family=246, superfamily=1270, fold=778)):
        parser.error("archived count mismatch")
    report = dict(directed=len(pairs), unordered=unordered, levels=dict(counts),
                  seed=SEED, inputs={}, primary="unavailable")
    for name in ("pairs", "domains", "traces"):
        path = getattr(args, name)
        if path:
            report["inputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.require_baseline and report["inputs"]["pairs"] != BASELINE:
        parser.error("baseline bytes differ from the archived PR 249 cohort")
    if args.domains:
        domains = {key: geometry(row) for (key,), row in load_rows(args.domains, ["id"]).items()}
        traces = load_rows(args.traces, ["qid", "tid"])
        if traces.keys() - pairs.keys() or any(r["arm"] != "real" for r in traces.values()):
            parser.error("expected real directed traces from this cohort only")
        rows = [dict(pairs[k], **score(pairs[k], traces.get(k), domains)) for k in sorted(pairs)]
        report["pairs"] = rows
        report["contrasts"] = [
            summarize(rows, c, group) for c in CUTOFFS
            for group in [(), *((s,) for s in DOMINANT), DOMINANT]
        ]
        if report["contrasts"][0]["available"]:
            report["primary"] = "contrasts[0]"
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
