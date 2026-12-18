"""Local, offline verification and preparation. Never submits jobs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sys

AA = 'ACDEFGHIKLMNPQRSTVWY'
T0 = '108.0'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(s):
    return hashlib.sha256(s.encode('ascii')).hexdigest()


def digest(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')


def verify(lock, expected):
    check(digest(lock) == expected, 'lock digest mismatch')
    cfg = read(lock)
    root = Path(lock).parent
    for path, checksum in cfg['files'].items():
        check(digest(root / path) == checksum, 'artifact mismatch ' + path)
    index = cfg['index']
    check(index in cfg['files'], 'index unpinned')
    supported = read(root / index)['interpro']
    check(cfg['tag'] == '6.0.3.0' and re.fullmatch('[a-f0-9]{40}', cfg['commit']),
          'unsupported tag or commit')
    check(cfg['matches_api'] is False and cfg['version_check'] is True, 'unsafe flags')
    apps = cfg['applications']
    check('Pfam' in apps and len(set(apps)) == len(apps), 'require unique apps and Pfam')
    arms = cfg['releases']
    check({T0, '110.0'} <= set(arms) <= {T0, '109.0', '110.0'}, 'bad endpoints')
    for rel, arm in arms.items():
        check(rel in supported and arm['release'] == rel, 'release mismatch')
        check(arm['manifest'] in cfg['files'], 'missing manifest')
        check(set(arm['members']) == set(apps), 'app mismatch')
        for name, member in arm['members'].items():
            base = arms[T0]['members'][name]
            check(member['version'] and member['library'], 'missing member metadata')
            for key in ('image', 'binary', 'command_template', 'masking', 'postprocess',
                        'models', 'thresholds', 'clans', 'mapping'):
                check(re.fullmatch('[a-f0-9]{64}', member[key]), 'bad digest ' + key)
                if key not in ('models', 'thresholds', 'clans', 'mapping'):
                    check(member[key] == base[key], 'implementation changed ' + key)
    return cfg


def corpus(path, alphabet=AA):
    check(set(AA) <= set(alphabet) <= set('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 'bad alphabet')
    groups, excluded, seen = {}, [], set()
    with open(path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            acc = row['accession']
            check(acc and acc not in seen and row['taxid'].isdigit(), 'invalid accession/taxon')
            seen.add(acc)
            check(row['sequence'].isascii(), 'non-ASCII sequence')
            seq = ''.join(row['sequence'].split()).upper()
            stop = seq.endswith('*')
            seq = seq.removesuffix('*')
            bad = sorted(set(seq) - set(alphabet))
            if not seq or bad:
                excluded.append([acc, ''.join(bad) or 'empty'])
                continue
            h = sha(seq)
            record = groups.setdefault(h, (seq, []))
            check(record[0] == seq, 'hash collision')
            record[1].append((acc, row['taxid'], stop))
    check(groups, 'empty corpus')
    for _, aliases in groups.values():
        aliases.sort()
    return groups, sorted(excluded)


def fasta(path, rows):
    with path.open('w') as f:
        for identifier, seq in rows:
            f.write(f'>{identifier}\n{seq}\n')


def split(groups, pairs, historical, dev=5000, test=10000):
    by_cluster, seen = defaultdict(list), set()
    for rep, member in pairs:
        check(member in groups and member not in seen, 'unknown or duplicate member')
        by_cluster[rep].append(member)
        seen.add(member)
    check(seen == set(groups), 'incomplete clustering')
    counts = Counter()
    order = []
    for rep, members in by_cluster.items():
        check(rep in members, 'invalid representative')
        key = sha('seanome-ipr-v1|' + min(members))
        order.append((key, sorted(members)))
    for key, members in sorted(order):
        bucket = int(key[:8], 16) % 100
        forced = bool(historical.intersection(members))
        arm = 'development' if forced or 80 <= bucket < 90 else 'reference' if bucket < 80 else 'test'
        limit = {'development': dev, 'test': test}.get(arm)
        for i, h in enumerate(members):
            selected = limit is None or (i == 0 and counts[arm] < limit)
            counts[arm] += int(selected)
            yield h, key, arm, selected, forced


def decoys(groups, queries, shuffle):
    previous = set()
    for seed in (1, 2, 3):
        used = set()
        for h, cluster, arm in sorted(queries):
            seq = groups[h][0]
            rng_seed = int(sha(f'{h}|{seed}')[:16], 16)
            out = shuffle(seq, random.Random(rng_seed))
            d = sha(out)
            pairs = lambda x: Counter(zip(x, x[1:]))
            reason = ('invalid' if Counter(seq) != Counter(out) or pairs(seq) != pairs(out)
                      else 'unchanged' if seq == out else 'real_collision' if d in groups
                      else 'duplicate' if d in used else 'valid')
            yield dict(id=f'd{seed}_{h}', query_id=h, cluster_id=cluster, split=arm,
                       seed=seed, rng_seed=rng_seed, seq_sha256=d, status=reason,
                       cross_seed_repeat=d in previous), out
            if reason == 'valid':
                used.add(d)
        previous.update(used)


def freeze(a):
    groups, excluded = corpus(a.source, a.alphabet)
    dest = a.out
    dest.mkdir(parents=True)
    fasta(dest / 'all.fa', ((h, groups[h][0]) for h in sorted(groups)))
    dump(dest / 'exclusions.json', excluded)
    if a.action == 'corpus':
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
    import decoys as shared
    history = set(a.history.read_text().split())
    check(all(re.fullmatch('[0-9a-f]{64}', h) for h in history), 'bad history')
    rows, queries = [], []
    with a.clusters.open() as f, (dest / 'aliases.tsv').open('w') as aliases:
        writer = csv.writer(aliases, delimiter='\t')
        writer.writerow(['id', 'accession', 'taxid', 'terminal_stop'])
        for h, key, arm, keep, forced in split(groups, csv.reader(f, delimiter='\t'), history):
            seq, names = groups[h]
            writer.writerows((h, *x) for x in names)
            rows.append(dict(id=h, canonical_accession=names[0][0], seq_sha256=h,
                             length=len(seq), taxid=names[0][1], cluster_id=key, split=arm,
                             alias_count=len(names), source_release=a.snapshot, selected=keep,
                             historical_cluster=forced, inclusion_reason='selected' if keep else 'held_out'))
            if keep and arm != 'reference':
                queries.append((h, key, arm))
    with (dest / 'cohort.tsv').open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for arm in ('development', 'reference', 'test'):
        ids = sorted(r['id'] for r in rows if r['selected'] and r['split'] == arm)
        counts[arm] = len(ids)
        fasta(dest / (arm + '.fa'), ((h, groups[h][0]) for h in ids))
        if arm != 'test':
            fasta(dest / ('pilot-' + arm + '.fa'), ((h, groups[h][0]) for h in ids[:128]))
    with (dest / 'decoys.jsonl').open('w') as f, (dest / 'decoys.fa').open('w') as fa:
        for row, seq in decoys(groups, queries, shared.dipeptide_shuffle):
            f.write(json.dumps(row) + '\n')
            if row['status'] == 'valid':
                fa.write(f">{row['id']}\n{seq}\n")
    dump(dest / 'manifest.json', dict(counts=counts, alphabet=a.alphabet,
         historical_hashes_matched=len(history.intersection(groups)),
         historical_hashes_unmatched=len(history.difference(groups)),
         inputs={str(p): digest(p) for p in (a.source, a.clusters, a.history, __file__, shared.__file__)},
         outputs={p.name: digest(p) for p in sorted(dest.iterdir())}))


def interval(obj, length):
    start, end = obj['start'], obj['end']
    check(type(start) is type(end) is int and 1 <= start <= end <= length, 'bad coordinates')
    return start - 1, end


def fragments(loc, length):
    left, right = interval(loc, length)
    merged = []
    for start, end in sorted(interval(f, length) for f in loc['location-fragments']):
        check(left <= start and end <= right, 'fragment out of bounds')
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    check(merged and merged[0][0] == left and merged[-1][1] == right, 'fragment span mismatch')
    return merged


def normalize(doc, cfg, release, expected, seen):
    check(doc['interpro-version'] == release and doc['interproscan-version'] == cfg['output_version'],
          'unexpected output versions')
    result, = doc['results']
    seq = result['sequence']
    check(hashlib.md5(seq.encode('ascii')).hexdigest() == result['md5'].lower(), 'bad md5')
    apps = cfg['releases'][release]['members']
    lookup = {(m['library'], m['version']): name for name, m in apps.items()}
    check(len(lookup) == len(apps), 'ambiguous library')
    check(result['xref'] and isinstance(result['matches'], list), 'invalid result')
    for x in result['xref']:
        q = x['id']
        check(q not in seen and expected[q] == seq, 'invalid xref')
        seen.add(q)
        calls = {}
        for i, match in enumerate(result['matches']):
            sig = match['signature']
            db = sig['signatureLibraryRelease']
            app = lookup[db['library'], db['version']]
            check(match['locations'] and sig['accession'], 'missing location or accession')
            raw = {k:v for k,v in match.items() if k != 'locations'}
            for j, loc in enumerate(match['locations']):
                key = json.dumps([raw, loc], sort_keys=True)
                if key not in calls:
                    calls[key] = dict(release=release, query_id=q, member_db=app,
                                      signature_id=sig['accession'], intervals=fragments(loc, len(seq)),
                                      raw_match=raw, raw_location=loc, sources=[])
                calls[key]['sources'].append([i,j])
        yield q, list(calls.values())


def run_scan(a, cfg):
    if a.split != 'development' and a.release != T0:
        check(getattr(a, 'run_id', None) and a.split in ('test', 'reference'),
              'later arms sealed until downstream stages')
        check(a.split == 'test' or a.release == '110.0', 'later reference is 110.0 only')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ops'))
        import control
        stage = '05' if a.split == 'test' else '06'
        control.verify(control.ROOT, stage, a.run_id, True)
        proof = read(control.ROOT / control.RECEIPTS / '01.json')
        check(a.sha256 in proof['artifacts'].values(), 'runtime lock missing from stage 01')
        sequences = read(control.ROOT / control.RECEIPTS / '02.json')
        check(sequences['frozen_inputs'][a.split + '_fasta_sha256'] == digest(a.fasta),
              'sequence bytes differ from stage 02')
    arm = cfg['releases'][a.release]
    evidence = read(a.receipt)
    check(evidence['release'] == a.release and evidence['split'] == a.split and
          evidence['fasta_sha256'] == digest(a.fasta) and evidence['jsonl_sha256'] == digest(a.jsonl)
          and evidence['lock_sha256'] == a.sha256 and evidence['matches_api'] is False and
          evidence['applications'] == {name:'COMPLETED' for name in arm['members']},
          'incomplete or mismatched run receipt')
    expected, seen = {}, set()
    with a.fasta.open() as f:
        for line in f:
            if line.startswith('>'):
                q = line[1:].strip()
                check(q and q not in expected, 'invalid header')
                expected[q] = ''
            else:
                expected[q] += line.strip()
    check(expected and all(expected.values()), 'empty input')
    a.out.mkdir(parents=True)
    with a.jsonl.open() as f, (a.out / 'calls.jsonl').open('w') as out, (a.out / 'coverage.tsv').open('w') as qc:
        qc.write('query_id\tmember_db\tstatus\n')
        for line in f:
            for q, calls in normalize(json.loads(line), cfg, a.release, expected, seen):
                for call in calls:
                    out.write(json.dumps(call, sort_keys=True) + '\n')
                hits = {r['member_db'] for r in calls}
                for app in arm['members']:
                    status = 'hits' if app in hits else 'no_hits'
                    qc.write(f'{q}\t{app}\t{status}\n')
    check(seen == set(expected), 'missing proteins')
    dump(a.out / 'validated.json', evidence)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('verify', 'normalize'):
        p = commands.add_parser(action)
        p.add_argument('lock', type=Path)
        p.add_argument('sha256')
    p.add_argument('--run-id')
    p.add_argument('release')
    p.add_argument('split', choices=['reference', 'development', 'decoys', 'test'])
    for arg in ('fasta', 'jsonl', 'receipt', 'out'):
        p.add_argument(arg, type=Path)
    for action in ('corpus', 'freeze'):
        p = commands.add_parser(action)
        p.add_argument('source', type=Path)
        p.add_argument('out', type=Path)
        p.add_argument('--alphabet', default=AA)
    p.add_argument('snapshot')
    p.add_argument('clusters', type=Path)
    p.add_argument('history', type=Path)
    a = parser.parse_args()
    if a.action in ('corpus', 'freeze'):
        freeze(a)
    else:
        cfg = verify(a.lock, a.sha256)
        if a.action == 'normalize':
            run_scan(a, cfg)


if __name__ == '__main__':
    main()
