"""Inventory the union of the curve and exclusive-pair controls. No submission."""
import argparse
import hashlib
import json
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[2] / "docs/scope40-v060"


def search(setting):
    pattern = r"([a-z0-9_]+)\.k([1-9][0-9]*)\.([a-z0-9_]+(?:\.[0-9]+)?)"
    match = re.fullmatch(pattern, setting)
    if not match:
        raise ValueError(f"unrecognized setting {setting}")
    return ":".join(match.groups())


def settings():
    d = json.loads((DATA / "selections.json").read_text())
    c, p, u = (set(d[k]) for k in ("curves","only_pairs","all"))
    if (len(c),len(p),len(c & p),len(u)) != (23,16,8,31) or c | p != u:
        raise ValueError("reconcile changed setting membership")
    if any(len(d[k]) != len(set(d[k])) for k in ("curves","only_pairs","all")):
        raise ValueError("duplicate settings")
    original = (DATA / "shuffled_searches.txt").read_text().splitlines()
    if sorted(original) != sorted(map(search,p)):
        raise ValueError("historical exclusive settings changed")
    return sorted(u)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def inventory(names, data, files):
    if (data["version"],data["shuffle_k"],data["seed"]) != ("0.6.0",2,1):
        raise ValueError("wrong protocol")
    for field in ("image","real_target","shuffled_fasta"):
        if not re.fullmatch("[0-9a-f]{64}",data.get(field) or ""):
            raise ValueError(f"{field} is missing or not a 64-character lowercase SHA256 hash")
    ids = set()
    for row in data["rows"]:
        key = row["setting"]
        if key in ids or key not in names:
            raise ValueError("duplicate or foreign setting")
        ids.add(key)
        state = row["state"]
        if state not in ("missing","running","verified","unknown","stale"):
            raise ValueError("invalid state")
        if state in ("missing","running","verified"):
            if not row.get("audit") or not re.fullmatch("[0-9a-f]{64}",row.get("index","")):
                raise ValueError("missing audit evidence or index digest")
        if state == "running" and not str(row.get("job","")).isdigit():
            raise ValueError("missing job ID")
        if state == "verified":
            if (row["completed_queries"] != 15177 or
                    digest(files / row["path"]) != row["sha256"]):
                raise ValueError("coverage or artifact mismatch")
    if ids != set(names):
        raise ValueError("incomplete inventory")
    if any(r["state"] in ("stale","unknown") for r in data["rows"]):
        raise ValueError("resolve unknown or stale units before planning")
    return sorted(search(r["setting"]) for r in data["rows"] if r["state"] == "missing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--inventory",type=Path)
    a = p.parse_args()
    names = settings()
    if a.inventory:
        pending = inventory(names,json.loads(a.inventory.read_text()),a.inventory.parent)
        text = "".join(s + "\n" for s in pending)
        print(f"{len(pending)} missing of {len(names)}. No job submitted.")
    else:
        rows = [dict(setting=s,state="unknown",index="",audit="") for s in names]
        text = json.dumps(dict(version="0.6.0",shuffle_k=2,seed=1,image="",
                               real_target="",shuffled_fasta="",rows=rows),indent=2)+"\n"
    with a.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()
