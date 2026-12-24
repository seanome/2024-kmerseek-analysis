"""Offline stage checks and private scheduler accounting. No submission code."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
from datetime import datetime, timezone

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parents[1]
RECEIPTS = Path('docs/interpro-temporal/receipts')
PARENTS = dict(zip((f'{n:02}' for n in range(12)),
                   (None, '00', '01', '02', '03', '04', '05', '06', '06', '01', '06', '06')))
STATUS = {'PASS', 'PARTIAL', 'BLOCKED', 'NOT_APPLICABLE'}
DIGEST = r'[a-f0-9]{64}'


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_id(run):
    check(isinstance(run, str) and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}', run),
          'invalid run ID')


def verify_manifest(root, files):
    check(isinstance(files, dict), 'artifacts must be a path-to-SHA256 map')
    for name, sha in files.items():
        path = Path(name)
        check(not path.is_absolute() and '..' not in path.parts and
              (root / path).resolve() == root.resolve() / path and
              RECEIPTS not in path.parents and path.name != 'STATE.md',
              f'unsafe or mutable artifact: {name}')
        check(re.fullmatch(DIGEST, sha) and digest(root / path) == sha,
              f'hash mismatch: {name}')


def verify(root, stage, run=None, require=False):
    receipt = root / RECEIPTS / (stage + '.json')
    row = json.loads(receipt.read_text())
    check(isinstance(row, dict) and row['stage'] == stage, 'wrong stage')
    validate_id(row['run_id'])
    check(not run or row['run_id'] == run, 'wrong run ID')
    check(re.fullmatch(r'[a-f0-9]{40}', row['source_commit']), 'expected full source SHA')
    status = row['status']
    check(status in STATUS, 'unknown status')
    for key in ('commands', 'tests', 'jobs', 'exclusions', 'issues', 'required_arms'):
        check(isinstance(row[key], list) and all(isinstance(v, str) and v.strip()
                                                for v in row[key]), key)
    for key in ('versions', 'counts', 'costs', 'prerequisites', 'arms'):
        check(isinstance(row[key], dict), key)
    check(isinstance(row['resume'], str) and row['resume'].strip(), 'missing resume command')
    check(all(type(v) is int and v >= 0 for v in row['counts'].values()), 'invalid counts')
    check(row['arms'] and set(row['arms'].values()) <= STATUS, 'invalid arms')
    required = set(row['required_arms'])
    check(required <= row['arms'].keys(), 'missing required arm')
    passed = {k for k, v in row['arms'].items() if v == 'PASS'}
    if status == 'PASS':
        check(required and required <= passed, 'incomplete required arms')
    elif status == 'PARTIAL':
        check(passed and row['issues'], 'partial needs a verified subset and gaps')
    else:
        check(not passed and row['issues'], 'explain exclusion or blocker')
    if passed:
        check(row['evidence'] == 'real' and row['artifacts'] and row['versions'] and
              row['tests'] and row['commands'] and row['counts'], 'missing real evidence')
        for arm in passed:
            check(row['proof'][arm] in row['artifacts'], f'no evidence for {arm}')
    verify_manifest(root, row['artifacts'])
    parent = PARENTS[stage]
    if parent and (passed or row['prerequisites']):
        check(row['prerequisites'] == {parent: digest(root / RECEIPTS / (parent + '.json'))},
              'stale prerequisite')
        verify(root, parent, row['run_id'], True)
    else:
        check(not row['prerequisites'], 'unexpected prerequisite')
    check(not require or status == 'PASS', f'{stage} is {status}')
    return status


def guard(root, stage, run):
    validate_id(run)
    if PARENTS[stage]:
        verify(root, PARENTS[stage], run, True)
    if (root / RECEIPTS / (stage + '.json')).exists():
        state = verify(root, stage, run)
        check(state not in {'PASS', 'NOT_APPLICABLE'}, 'skip completed or excluded stage')


def atomic_write(path, data):
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temp).unlink(missing_ok=True)


def ledger(path, action, key, *, slots=1, limit=16, job=None, session=None,
           workdir=None, proof=None):
    """Key is a content digest for reserve/adopt. Other actions use a token."""
    check(path.is_absolute() and not path.resolve().is_relative_to(ROOT.resolve()),
          'use one absolute private ledger outside this repository')
    check(path.parent.stat().st_mode & 0o077 == 0, 'use a private directory (0700)')
    with Path(str(path) + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        active = {t: r for t, r in data.items() if r['state'] in ('intent', 'running')}
        if action in ('reserve', 'adopt'):
            check(re.fullmatch(DIGEST, key), 'invalid unit digest')
            check(not any(r['unit'] == key and r['state'] != 'failed'
                          for r in data.values()), 'attach, reconcile or reuse existing unit')
            check(1 <= slots <= 16 and 1 <= limit <= 16, 'invalid slots or site limit')
            if action == 'reserve':
                check(proof, 'record scheduler and reuse audit first')
                check(sum(r['slots'] for r in active.values()) + slots <= limit, 'capacity')
            token = 'ks-' + secrets.token_hex(12)
            data[token] = dict(unit=key, slots=slots, state='intent', audit=proof, events=[])
        else:
            token = key
        row = data[token]
        if action in ('adopt', 'bind'):
            check(row['state'] == 'intent' and job and re.fullmatch(r'[0-9]+', job)
                  and session and workdir and proof, 'need intent, job, session, workdir, proof')
            check(all(r.get('job') != job for r in active.values()), 'job already tracked')
            row.update(state='running', job=job, session=session, workdir=workdir)
        elif action in ('failed', 'verified'):
            check(token in active and proof, 'need active token and reconciliation proof')
            check(action == 'failed' or row['state'] == 'running', 'bind before verification')
            row.update(state=action)
        elif action == 'show':
            return row
        else:
            check(action == 'reserve', 'unknown action')
        row['events'].append([datetime.now(timezone.utc).isoformat(), action, proof])
        atomic_write(path, data)
        return token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='cmd', required=True)
    subs.add_parser('doctor')
    for name in ('verify-stage', 'verify-all', 'plan', 'guard'):
        sub = subs.add_parser(name)
        if name != 'verify-all':
            sub.add_argument('stage', choices=PARENTS)
        sub.add_argument('--run-id', required=name in ('plan', 'guard'))
        sub.add_argument('--require-pass', action='store_true')
    sub = subs.add_parser('ledger')
    sub.add_argument('path', type=Path)
    sub.add_argument('action', choices=['reserve','bind','adopt','failed','verified','show'])
    sub.add_argument('key')
    sub.add_argument('--slots', type=int, default=1)
    sub.add_argument('--limit', type=int, default=16)
    for name in ('job','session','workdir','proof'):
        sub.add_argument('--' + name)
    args = parser.parse_args()
    if args.cmd == 'doctor':
        print('Local Python', sys.version.split()[0], '(study target 3.12)')
        for exe in ('git','make','ssh','nextflow','java','apptainer','mmseqs','diamond',
                    'hmmsearch','squeue','sacct'):
            print(exe, 'available' if shutil.which(exe) else 'unchecked remotely')
    elif args.cmd == 'ledger':
        options = vars(args).copy()
        del options['cmd']
        print(json.dumps(ledger(**options)))
    elif args.cmd == 'plan':
        validate_id(args.run_id)
        parent = PARENTS[args.stage]
        print('Prerequisite:', parent or 'inventory from scratch')
        print('Skip if valid PASS. Audit live jobs and reuse before any launch.')
        print(f'python3 ops/control.py verify-stage {args.stage} --run-id {args.run_id} --require-pass')
        print(f'make stage-{args.stage} RUN_ID={args.run_id} MODE=guard')
    elif args.cmd == 'guard':
        guard(ROOT, args.stage, args.run_id)
    else:
        failed = False
        for stage in PARENTS if args.cmd == 'verify-all' else [args.stage]:
            if not (ROOT / RECEIPTS / (stage + '.json')).exists():
                print(stage, 'MISSING')
                failed |= args.require_pass or args.cmd == 'verify-stage'
                continue
            try:
                print(stage, verify(ROOT, stage, args.run_id, args.require_pass))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(stage, 'INVALID', exc)
                failed = True
        return int(failed)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f'Blocked: {exc}')
