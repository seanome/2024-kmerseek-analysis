"""Estimate search cost and region volume from completed, explicitly recorded QfO tasks."""
import argparse
import json
import math
import re
from pathlib import Path
from prepare_pilot import gb, seconds


def estimate(history, settings=None):
    settings = settings or json.loads(Path(__file__).with_name("settings79.json").read_text())
    requested = {f"{a}:{k}" for a,k in settings}
    species = {r['label']: r['fasta_bytes'] for r in history['species'] if r['proteome'].startswith('UP')}
    rows = history['tasks']
    assert len(species) == 78
    assert all(r['status'] in ('COMPLETED', 'CACHED') for r in rows), 'Unresolved failed task history'
    bounds = {}
    for row in rows:
        if row['process'] != 'kmerseekSearch' or row['status'] != 'COMPLETED':
            continue
        match = re.fullmatch(r'(.+?)_(.+)_k(\d+)_lcfalse', row['tag'])
        assert match, row['tag']
        target, alphabet, k = match.groups()
        query = Path(row['run']).name.split('_vs_')[0] if '_vs_' in row['run'] else 'human'
        product = species[query] * species[target]
        key = f'{alphabet}:{k}'
        if key not in requested: continue
        bound = bounds.setdefault(key, dict(seconds_per_byte_product=0, regions_per_byte_product=0))
        bound['seconds_per_byte_product'] = max(bound['seconds_per_byte_product'], seconds(row['realtime']) / product)
        if row.get('regions_bytes') is not None:
            bound['regions_per_byte_product'] = max(bound['regions_per_byte_product'], row['regions_bytes'] / product)
    assert set(bounds) == requested, f'Missing measured settings: {sorted(requested - set(bounds))}'
    assert all(b['regions_per_byte_product'] > 0 for b in bounds.values())
    pair_product = sum(q*t for qname,q in species.items() for tname,t in species.items() if qname != tname)
    search_hours = sum(b['seconds_per_byte_product'] for b in bounds.values()) * pair_product / 3600
    regions = sum(b['regions_per_byte_product'] for b in bounds.values()) * pair_product
    pilot_product = species['mouse'] * species['human']
    selected = [r for r in rows if r['process'] in ('kmerseekIndex','kmerseekSearch') and r['status']=='COMPLETED']
    return dict(species=78,pairs=78*77,settings=len(settings),searches=78*77*len(settings),
        search_task_hours_estimate=search_hours, search_cpu_hours_estimate=search_hours*4,
        retained_regions_bytes_estimate=regions,
        mouse_human=dict(serial_search_hours_estimate=sum(b['seconds_per_byte_product'] for b in bounds.values())*pilot_product/3600,
            regions_bytes_estimate=sum(b['regions_per_byte_product'] for b in bounds.values())*pilot_product,
            max_search_hours_estimate=max(b['seconds_per_byte_product'] for b in bounds.values())*pilot_product/3600),
        history=dict(tasks=len(rows),traces=history['traces'],max_index_search_prior_ask_gb=max(gb(r['memory']) for r in selected),
            max_search_peak_gb=max(gb(r['peak_rss']) for r in selected if r['process']=='kmerseekSearch')),
        expanded_pilot_asks=dict(index_gb=96,search_gb=128,score_gb=192,search_hours=8,score_hours=12,
            allocation_gb=384,allocation_cpus=16,allocation_hours=48,search_concurrency=2),
        limitations='Maximum observed per-setting rates scaled by query and target FASTA byte products. Extrapolations, not upper bounds. CPU total excludes indexing, scoring, validation and queue wait. Full scoring resources remain unvalidated. No full-run submission is authorized by this file alone.',
        rates=bounds)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('history',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(estimate(json.loads(args.history.read_text())),indent=2)+'\n')
