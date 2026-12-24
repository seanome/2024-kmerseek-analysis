import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import control as c
else:
    import control as c


class ControlTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.book = self.root / 'ledger.json'
        self.files = self.root / c.RECEIPTS
        self.files.mkdir(parents=True)
        self.row = json.loads(Path(__file__).with_name('example.json').read_text())
        self.artifact = self.root / 'inventory.tsv'
        self.artifact.write_text('fixture')
        self.row.update(status='PASS', arms={'inventory':'PASS'}, evidence='real',
                        tests=['fixture'], commands=['fixture'], versions={'test':'1'},
                        counts={'jobs':0}, issues=[], proof={'inventory':'inventory.tsv'},
                        artifacts={'inventory.tsv':c.digest(self.artifact)})
        self.save()

    def save(self):
        (self.files / (self.row['stage'] + '.json')).write_text(json.dumps(self.row))

    def test_hash(self):
        c.guard(self.root, '01', 'example')
        self.artifact.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            c.guard(self.root, '01', 'example')

    def test_stale_parent(self):
        self.row.update(stage='01', prerequisites={'00':c.digest(self.files / '00.json')})
        self.save()
        c.verify(self.root, '01')
        with (self.files / '00.json').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'stale'):
            c.verify(self.root, '01')

    def test_fake_pass(self):
        self.row['evidence'] = 'synthetic'
        self.save()
        with self.assertRaises(ValueError):
            c.verify(self.root, '00')

    def test_unsafe(self):
        for name in ['../secret','/tmp/example','docs/interpro-temporal/STATE.md']:
            with self.assertRaises(ValueError):
                c.verify_manifest(self.root, {name:'0'*64})

    def test_lost_receipt(self):
        opts = dict(job='1234', session='session', workdir='scratch', proof='squeue')
        token = c.ledger(self.book, 'adopt', 'a'*64, **opts)
        with self.assertRaises(ValueError):
            c.ledger(self.book, 'reserve', 'a'*64, proof='audit')
        self.assertEqual(c.ledger(self.book, 'show', token)['job'], '1234')

    def test_intent_capacity_and_retry(self):
        token = c.ledger(self.book, 'reserve', 'a'*64, slots=16, proof='audit')
        with self.assertRaisesRegex(ValueError, 'capacity'):
            c.ledger(self.book, 'reserve', 'b'*64, proof='audit')
        c.ledger(self.book, 'failed', token, proof='confirmed no job')
        retry = c.ledger(self.book, 'reserve', 'a'*64, proof='audit')
        self.assertNotEqual(token, retry)
        c.ledger(self.book, 'bind', retry, job='42', session='a', workdir='w', proof='sbatch')
        c.ledger(self.book, 'verified', retry, proof='exit, outputs, coverage')
        with self.assertRaises(ValueError):
            c.ledger(self.book, 'reserve', 'a'*64, proof='audit')
