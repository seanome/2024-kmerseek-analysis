import tempfile
import unittest
from pathlib import Path
import numpy as np
import walker as w


class TestWalker(unittest.TestCase):
    def test_budget(self):
        rows = list(w.pooled([0,1,1,2], [1,1,3], [0,1,2,3,4]))
        self.assertEqual([(r['fp'],r['tp']) for r in rows],
                         [(0,1)]*2+[(1,1),(0,1)]+[(2,4)]*2+[(3,4)]*2+[(None,None)]*2)
        self.assertTrue(rows[6]['end'])
        self.assertEqual(next(w.pooled([1],[]))['tp'],1)
        self.assertEqual(next(w.pooled([1],[1]))['tp'],0)
        self.assertIsNone(next(w.pooled([],[]))['precision'])

    def test_matrix(self):
        m=w.matrix([(np.array([0,0,0,0]),np.array([0,1,1,2]),
                     np.array([1,.1,.9,np.nan]))],3,True)
        self.assertTrue(np.isnan(m[0,0]))
        self.assertEqual(m[0,1],-.9)
        self.assertTrue(np.isinf(m[0,2]))
        self.assertEqual(w.before(m[0],np.array([True,True,False]))[0].tolist(),[1])
        self.assertEqual(w.before(m[1],np.array([True,True,False]))[0].tolist(),[])

    def test_motif(self):
        self.assertEqual(w.sites('AXXXXGKTAFFFFGKS'),[0,8])
        self.assertEqual(w.sites('AXXXXGKTAFFFFGKS',True),[8])
        self.assertEqual(w.sites('AAAAAGKSGKTA'),[0,3])
        self.assertEqual(w.overlap('AAAAAGKS','AAAAAGKS',['protein20.k4.c_max'],
                                   {'protein20':list(w.AA)},True),'both_overlap')

    def test_shuffle(self):
        self.assertEqual(w.audit({'q':'ABACA'},{'q':'ACABA'})['unchanged'],0)
        with self.assertRaises(ValueError):
            w.audit({'q':'ABACA'},{'q':'AABCA'})

    def test_manifest(self):
        name='massspec18.k4.exact'
        names=w.settings()[2]
        self.assertEqual(w.parse(names[0])[-1],'c_min_x1.1')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'raw'
            p.write_text('query\ttarget\tjaccard\na\tb\t0.5\n')
            r=dict(name=name,arm='real',seed=0,image='sha256:'+'a'*64,
                   version='0.6.0',sha256=w.digest(p))
            self.assertEqual(w.validate_run(r,r,p,names),'jaccard')
            with self.assertRaises(KeyError):
                list(w.batches(p,r,'jaccard',{'a':0}))
            for key in ('version','sha256','image'):
                with self.assertRaises(ValueError):
                    w.validate_run(dict(r,**{key:'bad'}),r,p,names)

    def test_partitions(self):
        rows=list(w.union_rows({(0,1):(1,1),(1,0):(1,1)},
                               {(1,0):(1,1),(2,0):(2,2)},list('abc'),
                               dict.fromkeys('abc','a.1.1.1'),['protein20.k4.c_max'],
                               'real',{'real':{}},{}))
        self.assertEqual([r['group'] for r in rows],['exclusive','shared','comparator_only'])

    def test_plot(self):
        import plot
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'audit.json').write_text('{"status":"scored_pending_review"}')
            w.save(p/'curves.tsv',(dict(name=n,arm=a,fp=x,tp=x+3,end=x==200)
                for n in list(w.TOOLS)+w.settings()[0]
                for a in (['real'] if n in w.TOOLS else ['real','shuffled'])
                for x in (0,200)))
            w.save(p/'old.tsv',[dict(search='kmerseek.mmseqs12.k5.c_max',
                                    different_fold_hits=0,true_pairs=1)])
            plot.draw(p)
            plot.draw(p,p/'old.tsv')
            for stem in ['walker','walker-comparison']:
                for ext in ['svg','png','pdf']:
                    self.assertGreater((p/f'{stem}.{ext}').stat().st_size,1000)
