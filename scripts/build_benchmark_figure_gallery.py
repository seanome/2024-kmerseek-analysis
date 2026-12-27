#!/usr/bin/env python3
from pathlib import Path
from shrink_png import shrink_png_bytes
import argparse, base64, csv, hashlib, html, json, subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Recover all saved figures for the three benchmark analyses."
)
for key in ["scope", "results", "midi"]:
    parser.add_argument("--source-" + key, type=Path, required=True)
parser.add_argument("--leaderboard-image", type=Path, required=True)
args = parser.parse_args()
OUT = ROOT / "docs/dec16-figure-gallery"
(OUT / "images").mkdir(parents=True, exist_ok=True)
rows = []
seen = {}


def add(raw, title, group, source, version, caption="", commit=""):
    source_digest = hashlib.sha256(raw).hexdigest()
    raw = shrink_png_bytes(raw) or raw
    digest = hashlib.sha256(raw).hexdigest()
    if digest in seen:
        rows[seen[digest]]["also_in"].append(source)
        return
    name = f"{len(rows)+1:03d}-{digest[:12]}.png"
    (OUT / "images" / name).write_bytes(raw)
    rows.append(
        dict(
            id=len(rows) + 1,
            title=title,
            group=group,
            source=source,
            version=version,
            caption=caption,
            commit=commit,
            sha256=digest,
            source_sha256=source_digest,
            image="images/" + name,
            also_in=[],
        )
    )
    seen[digest] = len(rows) - 1


repos = {k: getattr(args, "source_" + k) for k in ["scope", "results", "midi"]}
commits = {
    k: subprocess.check_output(
        ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
    ).strip()
    for k, p in repos.items()
}
for name, title in [
    ("scope40_versions_by_alphabet", "All alphabets: sorted by 0.6 fold score"),
    ("scope40_versions_foldseek", "SCOPe40: 0.5, 0.6 and published Foldseek"),
]:
    p = ROOT / "docs/scope40-06-comparison" / f"{name}.png"
    add(
        p.read_bytes(),
        title,
        "SCOPe40",
        "docs/scope40-06-comparison/" + p.name,
        "New 0.5 / 0.6 comparison",
        "5,713 fixed queries. Database-relative sensitivity AUC. Settings selected by family score, unchanged across levels. Foldseek is a published search with adjusted denominators, not a new identical-database search.",
    )
notebooks = [
    (
        "scope",
        "277_scope40_kmerseek_0.4_auc_19_alphabets_six_settings.ipynb",
        "SCOPe40",
        "Historical 0.4",
    ),
    (
        "midi",
        "252_deep_twilight_controls.ipynb",
        "midi-plus / Pfam",
        "Historical deep-twilight controls",
    ),
    ("midi", "280_time_split_pfam_33_to_38.ipynb", "Time-split", "Historical full run"),
]
coverage = []
for repo, name, group, version in notebooks:
    p = repos[repo] / "notebooks" / name
    nb = json.loads(p.read_text())
    caption = ""
    n = 0
    for ci, c in enumerate(nb["cells"]):
        if c["cell_type"] == "markdown":
            caption = "".join(c["source"])
        for oi, o in enumerate(c.get("outputs", [])):
            if "image/png" not in o.get("data", {}):
                continue
            raw = o["data"]["image/png"]
            raw = "".join(raw) if isinstance(raw, list) else raw
            title = (
                caption.split("\n")[0].lstrip("# ").strip()[:180]
                or f"Notebook {name[:3]}, cell {ci}"
            )
            add(
                base64.b64decode(raw),
                title,
                group,
                f"notebooks/{name}:cell{ci}:output{oi}",
                version,
                caption,
                commits[repo],
            )
            n += 1
    coverage.append(dict(notebook=name, saved_png_outputs=n))
for repo, group, patterns in [
    ("results", "SCOPe40", ["scope40_*.png"]),
    (
        "midi",
        "midi-plus / Pfam",
        [
            "midi_plus_05*.png",
            "pfamn_*.png",
            "qfo_midi*.png",
            "no_search_baselines_midi_plus*.png",
            "fig1_option2_domain_placement_qfo_pfam_midi.png",
            "midi_plus_gbmr7*.png",
            "annotator_tools/*midi_plus.png",
            "annotator_tools/placement_exact_vs_line_fixture.png",
        ],
    ),
    ("midi", "Time-split", []),
]:
    for pattern in patterns:
        for p in sorted((repos[repo] / "figures").glob(pattern)):
            relative = str(p.relative_to(repos[repo]))
            title = p.stem.replace("_", " ")
            caption = "Original saved figure; historical settings and denominators are those printed in the figure. It has not been relabeled as 0.6."
            if p.name == "scope40_results_section_kmerseek_vs_foldseek_tea_mmseqs2.png":
                caption += " This historical manuscript panel combines 0.5 with the later 0.5.1 protein20 repair; the new comparison above uses actual 0.5.0."
            add(
                p.read_bytes(),
                title,
                group,
                relative,
                "Historical saved figure",
                caption,
                commits[repo],
            )
for name in [
    "scope40_fp_per_query_tools_and_kmerseek_v050.png",
    "scope40_reported_evalue_against_measured_kmerseek_v050.png",
]:
    commit = "d09b7253caa9b87225537ad990cd42ec3b287a6f"
    raw = subprocess.check_output(
        ["git", "-C", str(repos["results"]), "show", commit + ":figures/" + name]
    )
    add(
        raw,
        name.removesuffix(".png").replace("_", " "),
        "SCOPe40",
        "figures/" + name,
        "Historical 0.5 calibration",
        "Original calibration figure. No 0.6 calibration result is inferred from it.",
        commit,
    )
for p in sorted((repos["midi"] / "notebooks/figures_280").glob("*.png")):
    add(
        p.read_bytes(),
        p.stem.replace("_", " "),
        "Time-split",
        str(p.relative_to(repos["midi"])),
        "Historical full run",
        "Original notebook 280 export. These are not results from the new 0.6 pilot.",
        commits["midi"],
    )
add(
    args.leaderboard_image.read_bytes(),
    "Leaderboard with the measured 0.6 pilot",
    "midi-plus / Pfam",
    "seanome/protein-function-annotation-leaderboard/screenshots/leaderboard-06-pilot.png",
    "New 0.6 pilot",
    "998 human queries, two targets and four extended settings. Raw calls, Pfam truth, zebrafish. Full historical benchmark coverage is not implied.",
    "fd0d1fca68f7a4327ac14d3d2299ecfbad88b43b",
)
(OUT / "manifest.json").write_text(
    json.dumps(dict(figures=rows, notebook_coverage=coverage), indent=2) + "\n"
)
with (OUT / "figures.tsv").open("w") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "id",
            "group",
            "title",
            "version",
            "source",
            "commit",
            "sha256",
            "image",
        ],
        delimiter="\t",
        extrasaction="ignore",
    )
    w.writeheader()
    w.writerows(rows)
css = """*{box-sizing:border-box}body{margin:0;background:#fcfcfb;color:#171717;font:16px/1.5 Arial,sans-serif}header,main{max-width:1200px;margin:auto;padding:20px}h1{font-size:28px;margin:0}p{max-width:100ch}.controls{position:sticky;top:0;background:#f9f9f7;padding:12px 20px;z-index:2;border-bottom:1px solid #ccc;display:flex;gap:12px;align-items:center;flex-wrap:wrap}input,select,button,a{font:inherit}input{max-width:100%;width:260px}button{padding:4px 10px}a{color:#00638c}details.figure{border-bottom:1px solid #ccc;padding:12px 0;scroll-margin-top:140px}summary{cursor:pointer;font-weight:bold;overflow-wrap:anywhere}summary small{font-weight:normal;display:block;color:#555}figure{margin:12px 0}img{display:block;width:100%;height:auto;background:white}figcaption{padding:10px;border-left:3px solid #0072b2}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 Arial}code{overflow-wrap:anywhere}.notice{border-left:4px solid #b77700;padding-left:12px}details[hidden]{display:none}.meta{font-size:13px;overflow-wrap:anywhere}@media(max-width:600px){header,main{padding:12px}.controls{gap:6px;padding:8px}h1{font-size:23px}}"""
body = (
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCOPe40, Pfam and time-split — figure collection</title><style>"""
    + css
    + """</style><header><h1>SCOPe40, midi-plus/Pfam and time-split</h1><p>Recovered notebook panels and saved reports, plus the new 0.6 comparisons. Every figure below is included at its original resolution. Search and filter the collection, or open any image separately.</p><p class="notice"><b>Versions matter.</b> Historical panels retain their original scoring rules. SCOPe40 notebook 277 includes reported-hit denominators in early sections, so those values must not be compared directly with the new database-relative scores. The new 0.6 Pfam run is a pilot. The 0.6 time-split pilot has no held-out test instances; it cannot provide a new test-recall figure.</p><details><summary>What is still unavailable for 0.6?</summary><p>SCOPe40 per-query curves, shuffled-query controls, combined-alphabet searches and E-value calibration were not generated for this comparison. Historical panels are shown below. A full nine-species Pfam run and a time-split held-out evaluation are also unavailable from these pilots. Missing results are not zero scores.</p></details></header><div class="controls"><label>Search <input id="search" type="search"></label><label>Analysis <select id="group"><option>All</option><option>SCOPe40</option><option>midi-plus / Pfam</option><option>Time-split</option></select></label><button id="expand">Expand all</button><button id="collapse">Collapse all</button><button id="download">Download shown TSV</button><span id="count" aria-live="polite"></span><details><summary>Help</summary>Search matches every word. j/k move between figures, Enter opens a focused figure, Escape collapses all. Images open at full resolution.</details></div><main>"""
)
for r in rows:
    e = lambda k: html.escape(str(r[k]))
    body += f'<details class="figure" open data-group="{e("group")}" data-id="{r["id"]}"><summary>{r["id"]}. {e("title")}<small>{e("group")} · {e("version")}</small></summary><figure><a href="{e("image")}"><img loading="lazy" src="{e("image")}" alt="{e("title")}"></a><figcaption><pre>{e("caption")}</pre><div class="meta">Source: {e("source")}<br>Source commit: {e("commit") or "New comparison in this PR"}<br>SHA-256: {e("sha256")}</div></figcaption></figure></details>'
body += r"""</main><script>const rows=[...document.querySelectorAll('details.figure')], search=document.querySelector('#search'),group=document.querySelector('#group');function visible(){return rows.filter(r=>!r.hidden)}function filter(){let terms=search.value.toLowerCase().split(/\s+/).filter(Boolean);rows.forEach(r=>r.hidden=(group.value!=='All'&&r.dataset.group!==group.value)||!terms.every(t=>r.textContent.toLowerCase().includes(t)));document.querySelector('#count').textContent=`${visible().length} of ${rows.length} figures`;}search.oninput=group.onchange=filter;document.querySelector('#expand').onclick=()=>visible().forEach(r=>r.open=true);document.querySelector('#collapse').onclick=()=>visible().forEach(r=>r.open=false);document.querySelector('#download').onclick=()=>{let lines=['id\tanalysis\ttitle'];visible().forEach(r=>lines.push([r.dataset.id,r.dataset.group,r.querySelector('summary').innerText.replace(/[\t\n]+/g,' ')].join('\t')));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/tab-separated-values'}));a.download='shown-figures.tsv';a.click();URL.revokeObjectURL(a.href)};document.addEventListener('keydown',e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='Escape')rows.forEach(r=>r.open=false);if(['j','k'].includes(e.key)){let v=visible(),i=v.findIndex(r=>r.contains(document.activeElement));i=Math.max(0,Math.min(v.length-1,i+(e.key==='j'?1:-1)));v[i]?.querySelector('summary').focus();e.preventDefault()}});filter();</script></html>"""
(OUT / "index.html").write_text(body)
print(
    json.dumps(
        {
            "figures": len(rows),
            "groups": {
                g: sum(r["group"] == g for r in rows)
                for g in sorted(set(r["group"] for r in rows))
            },
            "notebooks": coverage,
        },
        indent=2,
    )
)
