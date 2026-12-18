"""Score complete SCOPe hit lists. Input is a JSON manifest, see README."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUDGETS = (0, 100, 1000, 10000, 48314)
TOOLS = ('foldseek', 'foldseek_tm', '3di_sensitive', '3di_exact',
         'tea_sensitive', 'tea_exact', 'mmseqs2')
AA = 'ACDEFGHIKLMNPQRSTVWY'
PATTERN = re.compile(r'(?=([AG].{4}GK[ST]))')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    with open(path) as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def save(path, rows):
    with path.open('w') as stream:
        for i, row in enumerate(rows):
            if not i:
                writer = csv.DictWriter(stream, list(row), delimiter='\t', lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)


def settings():
    rows = list(read(HERE/'SCOPe-settings.tsv'))
    curves, exclusive = [[r['setting'] for r in rows if r[c] == '1']
                         for c in ('curve_23', 'exclusive_16')]
    require((len(curves), len(exclusive), len(set(curves + exclusive)), len(rows))
            == (23, 16, 31, 31), 'invalid settings')
    return curves, exclusive, [r['setting'] for r in rows]


def parse(name):
    a, k, mode = re.fullmatch(r'(.+?)\.k(\d+)\.(.+)', name).groups()
    return a, int(k), mode


def fasta(path):
    seq = {}
    for record in path.read_text().split('>')[1:]:
        header, *lines = record.splitlines()
        name = header.split()[0]
        require(name not in seq and lines, name)
        seq[name] = ''.join(lines).upper()
    return seq


def audit(real, shuffled):
    require(real.keys() == shuffled.keys(), 'shuffle IDs')
    for q, seq in real.items():
        s = shuffled[q]
        require(Counter(seq) == Counter(s) and
                Counter(zip(seq, seq[1:])) == Counter(zip(s, s[1:])), q)
    return dict(unchanged=sum(real[q] == shuffled[q] for q in real),
                duplicate_sequences=len(real)-len(set(shuffled.values())),
                matches_real=len(set(real.values()) & set(shuffled.values())))


def sites(seq, strict=False):
    return [m.start() for m in PATTERN.finditer(seq)
            if not strict or set(m[1]) <= set(AA)]


def overlap(q, t, names, alphabets, strict):
    """Candidate k-mers only. Check motif overlap independently on each side."""
    starts = [sites(s, strict) for s in (q, t)]
    if not all(starts):
        return 'missing'
    for name in names:
        a, k, _ = parse(name)
        code = {aa: chr(65+i) for i, group in enumerate(alphabets[a]) for aa in group}
        require(set(code) == set(AA), a)
        words = []
        for s, offsets in zip((q, t), starts):
            enc = ''.join(code.get(c, '?') for c in s)
            windows = {enc[i:i+k] for p in (offsets if strict else offsets[:1])
                       for i in range(max(0, p-k+1), min(len(s)-k+1, p+8))}
            words.append({w for w in windows if '?' not in w})
        if words[0] & words[1]:
            return 'both_overlap'
    return 'both_no_overlap'


def fix(s):
    return ('g'+s[1:7]) if s[5:6] == '.' else s[:7]


def batches(path, run, score, ids):
    if path.suffix == '.parquet':
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        cols = ['query_domain', 'target_domain', score]
        for batch in pq.ParquetFile(path).iter_batches(500000, columns=cols):
            def codes(col):
                arr = pc.dictionary_encode(pc.cast(batch.column(col), 'string'))
                require(not arr.null_count, 'null ID')
                return np.array([ids[x] for x in arr.dictionary.to_pylist()], dtype=int)[
                    arr.indices.to_numpy()]
            yield codes(0), codes(1), pc.cast(batch.column(2), 'float64').to_numpy(False)
    else:
        from itertools import islice
        identify = fix if run.get('fix_names') else str
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
            rows = csv.DictReader(f, delimiter='\t', fieldnames=run.get('columns'))
            while part := list(islice(rows, 100000)):
                yield (np.array([ids[identify(r['query'])] for r in part]),
                       np.array([ids[identify(r['target'])] for r in part]),
                       np.array([float(r[score]) if r[score] not in ('', 'NA', '.') else np.nan
                                 for r in part]))


def matrix(parts, n, higher):
    # NaN means absent. Positive infinity means a reported but unrankable pair.
    data = np.full((n, n), np.nan)
    for q, t, s in parts:
        np.fmin.at(data, (q, t), np.where(np.isfinite(s), -s if higher else s, np.inf))
    np.fill_diagonal(data, np.nan)
    return data


def pooled(tp, fp, budgets=BUDGETS):
    # Equivalent to a stable false-first sort, without sorting all true and false together.
    tp, fp = np.sort(tp), np.sort(fp)
    for b in budgets:
        for method in ('false_first', 'whole_block'):
            available = b <= len(fp)
            if b < len(fp):
                cut = fp[b]
                y = int(tp.searchsorted(cut))
                x = b if method == 'false_first' else int(fp.searchsorted(cut))
            else:
                x, y = len(fp), len(tp)
            yield dict(budget=b, method=method, available=available,
                       tp=y if available else None, fp=x if available else None,
                       unused=b-x if available else None,
                       precision=y/(x+y) if available and x+y else None,
                       recall=y/117992 if available else None,
                       terminal_tp=len(tp), terminal_fp=len(fp), end=b == len(fp))


def before(row, positive):
    negatives = row[~positive & ~np.isnan(row)]
    threshold = negatives.min() if negatives.size else None
    keep = positive & ~np.isnan(row)
    if threshold is not None:
        keep &= row < threshold
    return np.flatnonzero(keep), threshold


def validate_run(run, config, path, all_names):
    name, arm = run['name'], run['arm']
    require(name in all_names or name in TOOLS, name)
    require(arm in ('real', 'shuffled') and run['seed'] == int(arm == 'shuffled'), arm)
    if name in TOOLS:
        require(arm == 'real', name)
        score = 'qtmscore' if name == 'foldseek_tm' else 'bits'
    else:
        require(run['version'] == '0.6.0' and run['image'] == config['image']
                and re.search(r'sha256:[a-f0-9]{64}$', config['image']), 'version/image')
        score = 'jaccard' if name.endswith('.exact') else 'region_evalue'
    require(run['sha256'] == digest(path), str(path))
    return score


def union_rows(khits, chits, keys, labels, exclusive, arm, seqs, alphabets):
    real = seqs['real']
    for i, j in sorted(khits.keys() | chits.keys()):
        k, kv = khits.get((i,j), (0,0))
        c, cv = chits.get((i,j), (0,0))
        q, t = keys[i], keys[j]
        a, b = labels[q], labels[t]
        tier = ('family' if a == b else 'superfamily_only' if
                a.rsplit('.',1)[0] == b.rsplit('.',1)[0] else 'fold_only')
        group = 'shared' if k and c else 'exclusive' if k else 'comparator_only'
        names = [n for bit, n in enumerate(exclusive) if k & (1 << bit)]
        row = dict(arm=arm, seed=int(arm == 'shuffled'), qid=q, tid=t,
                   unordered=';'.join(sorted((q,t))), query_label=a, target_label=b,
                   tier=tier, group=group, setting_mask=k, comparator_mask=c,
                   finite_k=kv, finite_c=cv, settings=';'.join(names))
        for kind, source, strict in [('original', real, False), ('actual', seqs[arm], False),
                                     ('canonical', seqs[arm], True)]:
            row[kind] = (overlap(source[q], real[t], names, alphabets, strict)
                         if group == 'exclusive' and a.startswith('c.37.1.') else None)
        yield row


def analyze(manifest, out):
    cfg = json.loads(manifest.read_text())
    base = manifest.parent
    curves, exclusive, names = settings()
    inputs = {key: base/value for key,value in cfg['inputs'].items()}
    labels = {}
    for r in read(inputs['domains']):
        require(r['domain_id'] not in labels, 'duplicate domain')
        labels[r['domain_id']] = r['scop_id']
    keys = sorted(labels)
    ids = {k:i for i,k in enumerate(keys)}
    folds = np.array(['.'.join(labels[k].split('.')[:2]) for k in keys])
    pos = np.array([labels[k].startswith('c.37.1.') for k in keys])
    require(len(keys)==15177 and pos.sum()==344 and np.array_equal(pos, folds=='c.37'), 'cohort')
    seqs = {arm:fasta(inputs[arm]) for arm in ('real','shuffled') if arm in inputs}
    require(seqs['real'].keys()==labels.keys(), 'FASTA mismatch')
    summary = dict(status='partial', settings=exclusive, comparators=TOOLS,
                   hashes={k:digest(p) for k,p in inputs.items()}, availability={})
    if 'shuffled' in seqs:
        summary['shuffle'] = audit(**seqs)
    alph = json.loads(inputs['alphabets'].read_text())
    real = seqs['real']
    motif = np.array([bool(sites(real[k])) for k in keys])
    m, n = int(sum(pos & motif)), int(sum(~pos & motif))
    require((m,n)==(238,203), 'PS00017 baseline')
    summary['regex'] = dict(tp=m*(m-1), fp=m*n, matched=m, outside=n)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'motifs.tsv', (dict(arm=arm,qid=q,start=i,canonical=i in sites(s,True))
        for arm,seq in seqs.items() for q,s in seq.items() for i in sites(s)))
    groups = {a:defaultdict(lambda:[0,0]) for a in ('real','shuffled','comparator')}
    done, metrics, points = set(), [], []
    with gzip.open(out/'thresholds.tsv.gz','wt') as f:
        print('arm\tname\tqid\tfirst_fp_cost\thits\tunrankable\tbefore_fp\tfinite_before_fp',file=f)
        for run in cfg['runs']:
            name, arm = run['name'], run['arm']
            require((name,arm) not in done and arm in seqs, 'duplicate run or missing FASTA')
            path = base/run['path']
            score = validate_run(run, cfg, path, names)
            coverage = base/run['coverage']
            require(digest(coverage)==run['coverage_sha256'], 'coverage checksum')
            observed = {r['qid']:int(r['rows']) for r in read(coverage) if r['status']=='complete'}
            require(observed.keys()==labels.keys(), 'incomplete coverage')
            counts = np.zeros(len(keys), dtype=int)
            def checked():
                for q,t,s in batches(path, run, score, ids):
                    counts[:] += np.bincount(q,minlength=len(keys))
                    yield q,t,s
            data = matrix(checked(),len(keys),score!='region_evalue')
            require(counts.tolist()==[observed[q] for q in keys], 'truncated run')
            done.add((name,arm))
            for i,row in enumerate(data):
                keep, threshold = before(row, folds==folds[i])
                print(arm,name,keys[i],threshold,np.count_nonzero(~np.isnan(row)),
                      np.isinf(row).sum(),len(keep),np.isfinite(row[keep]).sum(),sep='\t',file=f)
                if name in TOOLS or name in exclusive:
                    bit = 1 << (TOOLS if name in TOOLS else exclusive).index(name)
                    dest = groups['comparator' if name in TOOLS else arm]
                    for j in keep:
                        item = dest[i,int(j)]
                        item[0] |= bit
                        if np.isfinite(row[j]):
                            item[1] |= bit
            p = data[pos]
            del data
            tp, fp = p[:,pos].ravel(), p[:,~pos].ravel()
            for mode, mask in [('historical',lambda x: ~np.isnan(x)),('finite',np.isfinite)]:
                a,b = tp[mask(tp)],fp[mask(fp)]
                for row in pooled(a,b):
                    metrics.append(dict(name=name,version=run['version'],arm=arm,seed=run['seed'],
                                        score=score,mode=mode,**row))
                if mode=='historical' and (name in curves or name in TOOLS):
                    grid = sorted(set(range(0,min(96628,len(b))+1,100))|set(BUDGETS)|{len(b),96628})
                    for r in pooled(a,b,grid):
                        if r['available'] and r['method']=='false_first':
                            points.append(dict(name=name,arm=arm,fp=r['fp'],tp=r['tp'],end=r['end']))
    controls = {(r['name'],r['mode'],r['method'],r['budget']):r['tp']
                for r in metrics if r['arm']=='shuffled'}
    for r in metrics:
        c = controls.get((r['name'],r['mode'],r['method'],r['budget']))
        ok = r['arm']=='real' and c is not None and r['available']
        r.update(delta=r['tp']-c if ok else None, ratio=r['tp']/c if ok and c else None)
    save(out/'metrics.tsv',metrics)
    save(out/'curves.tsv',points)
    for arm in ('real','shuffled'):
        kmask = sum(1<<i for i,n in enumerate(exclusive) if (n,arm) in done)
        cmask = sum(1<<i for i,n in enumerate(TOOLS) if (n,'real') in done)
        summary['availability'][arm] = dict(k=kmask,c=cmask)
        if (kmask,cmask)!=(65535,127):
            continue
        k,c = groups[arm],groups['comparator']
        rows = union_rows(k,c,keys,labels,exclusive,arm,seqs,alph)
        totals, tiers, motifs = Counter(),Counter(),Counter()
        def tally():
            for r in rows:
                totals[r['group']]+=1
                if r['group']=='exclusive':
                    tiers[r['tier']]+=1
                    if r['original']:
                        motifs[r['original']]+=1
                yield r
        save(out/f'{arm}.union.tsv',tally())
        require(len(k)==totals['exclusive']+totals['shared'] and
                len(c)==totals['comparator_only']+totals['shared'],'partitions')
        summary[arm]=dict(groups=totals,tiers=tiers,original_motif=motifs)
        if arm=='real':
            require(tiers==Counter(family=246,superfamily_only=1270,fold_only=778)
                    and motifs==Counter(both_overlap=705,both_no_overlap=77,missing=147),
                    f'baseline drift {tiers} {motifs}')
    if len(done)==69:
        summary['status']='scored_pending_review'
    summary['manifest_sha256']=digest(manifest)
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    analyze(args.manifest,args.out)
