"""Compare locked, localized t0 predictions on normalized Pfam snapshots."""
import argparse
import json
import sys
import core


def collapse(rows):
    """Collapse integrated locations around deterministic representatives."""
    groups = core.group(rows)
    out = []
    for acc in sorted(groups):
        candidates = sorted(groups[acc], key=lambda x: (-len(core.residues(x)),
                            x["fragments"], x["member"], x["id"]))
        while candidates:
            top, rest = candidates[0], candidates[1:]
            x = core.residues(top)
            candidates, support = [], [top["id"]]
            for row in rest:
                y = core.residues(row)
                if 5 * len(x & y) >= 4 * max(len(x),len(y)):
                    support.append(row["id"])
                else:
                    candidates.append(row)
            out.append(dict(top, support=support))
    return out


def compare(clusters, old, new, left, right, domains, stable_domains, threshold=80):
    if not set(stable_domains) <= set(domains):
        raise ValueError("future-only domain in stable set")
    if not clusters or any(set(x) != set(clusters) for x in (old,new,left,right)):
        raise ValueError("incomplete query coverage")
    rows = []
    for q in sorted(clusters):
        ledger = core.delta(old[q],new[q],stable_domains,threshold)
        rows.append(dict(query=q, cluster=clusters[q], gains=[r for r in ledger if r["eligible"]],
                         left=core.additions(old[q],left[q],domains),
                         right=core.additions(old[q],right[q],domains)))
    result = {side: core.score([dict(row,calls=row[side]) for row in rows],threshold)
              for side in ("left","right")}
    if threshold == 80:
        result["paired"] = core.contrast(rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["compare","collapse"])
    task = p.parse_args().task
    print(json.dumps((compare if task == "compare" else collapse)(**json.load(sys.stdin)),
                     sort_keys=True, allow_nan=False))
