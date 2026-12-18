from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare as p


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        member = dict.fromkeys('image binary command_template masking postprocess models thresholds clans mapping'.split(), 'a'*64)
        member.update(version='38.1', library='Pfam')
        p.dump(self.root/'index', dict(interpro=['108.0','110.0']))
        (self.root/'manifest').write_text('fixture')
        self.lock = self.root/'lock'
        self.cfg = dict(output_version='6.0.3', tag='6.0.3.0', commit='c'*40,
                        files={k:p.digest(self.root/k) for k in ('index','manifest')},
                        index='index', applications=['Pfam'], matches_api=False, version_check=True,
                        releases={r:dict(release=r, manifest='manifest', members={'Pfam':member})
                                  for r in ['108.0','110.0']})

    def verify(self):
        p.dump(self.lock, self.cfg)
        p.verify(self.lock, p.digest(self.lock))

    def test_lock(self):
        self.verify()
        for field, bad in [('matches_api',True),('version_check',False),('applications',['Pfam','other'])]:
            old = self.cfg[field]
            self.cfg[field] = bad
            with self.assertRaises(ValueError):
                self.verify()
            self.cfg[field] = old
        (self.root/'manifest').write_text('changed')
        with self.assertRaises(ValueError):
            self.verify()

    def test_split(self):
        src = self.root/'src'
        src.write_text('accession\ttaxid\tsequence\nz\t1\tac *\na\t2\tAC\nb\t2\tMX\nc\t2\tCA\n')
        g, bad = p.corpus(src)
        x,y = p.sha('AC'),p.sha('CA')
        self.assertEqual(g[x][1], [('a','2',False),('z','1',True)])
        self.assertEqual(bad, [['b','X']])
        pairs = [(x,x),(x,y)]
        rows = list(p.split(g,pairs,{y}))
        self.assertEqual(rows,list(p.split(g,reversed(pairs),{y})))
        self.assertEqual(sum(r[3] for r in rows),1)
        self.assertTrue(all(r[2]=='development' for r in rows))
        for invalid in [pairs[:1], pairs+pairs]:
            with self.assertRaises(ValueError):
                list(p.split(g,invalid,set()))

    def test_decoys(self):
        h = p.sha('ACADA')
        rows = list(p.decoys({h:('ACADA',[])},[(h,'c','test')],lambda s,r:'ADACA'))
        self.assertEqual([x['cross_seed_repeat'] for x,_ in rows],[False,True,True])
        self.assertEqual(rows[0][0]['status'],'valid')
        for bad in ['ACADA','AACDA']:
            self.assertNotEqual(next(p.decoys({h:('ACADA',[])},[(h,'c','test')],lambda s,r:bad))[0]['status'],'valid')

    def test_normalize(self):
        loc = {'start':1,'end':5,'location-fragments':[dict(start=1,end=2),dict(start=4,end=5)]}
        sig = dict(accession='A.2',entry=None,signatureLibraryRelease=dict(library='Pfam',version='38.1'))
        seq = 'ACADA'
        result = dict(sequence=seq,md5=p.hashlib.md5(seq.encode()).hexdigest(),xref=[dict(id='a'),dict(id='b')],
                      matches=[dict(signature=sig,locations=[loc,loc])])
        doc = {'results':[result],'interpro-version':'108.0','interproscan-version':'6.0.3'}
        def run():
            return list(p.normalize(doc,self.cfg,'108.0',{'a':seq,'b':seq},set()))
        self.assertEqual(len(run()),2)
        call, = run()[0][1]
        self.assertEqual(call['intervals'],[[0,2],[3,5]])
        self.assertEqual(len(call['sources']),2)
        loc['end'] = 6
        with self.assertRaises(ValueError):
            run()
        result['matches'] = []
        self.assertEqual(run()[0][1],[])

    def test_seal(self):
        for r in ('109.0','110.0'):
            with self.assertRaisesRegex(ValueError,'sealed'):
                p.run_scan(p.argparse.Namespace(split='test',release=r), self.cfg)
