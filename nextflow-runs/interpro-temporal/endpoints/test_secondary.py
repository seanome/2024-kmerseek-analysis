import unittest
from secondary import chance, retrieval, go


class Tests(unittest.TestCase):
    def test_reference(self):
        self.assertAlmostEqual(chance(5,2,2),.7)
        self.assertEqual(chance(2,2,1),1)
        with self.assertRaises(ValueError):
            retrieval(["x"],{}, {}, {}, [])

    def test_empty_and_novel(self):
        data = retrieval(["x","y"],{"x":[],"y":["B"]},{"a":["A","B"],"b":["B"]},
                         {"a":[],"b":["x","y"]},["A","B"],{"x":["K",99],"y":["K",100]},3)
        self.assertEqual(data["metrics"]["hit10"]["micro"],.5)
        self.assertEqual(data["no_reference"],[["a","A"]])
        self.assertEqual(data["null_hit10"],[.5]*3)
        self.assertEqual(data["metrics"]["rr100"]["macro"],.25)

    def test_go(self):
        blank = dict.fromkeys("abcde",[])
        exp = [["A","IDA",""]]
        old = dict(blank,a=[["retired","EXP",""]])
        later = dict(a=exp,b=exp,c=exp,d=[["A","IEA",""]],e=exp+[["A","IDA","NOT"]])
        method = dict(blank,b=["B"],d=["B"])
        result = go(list(blank),old,later,dict(ips=blank,kmerseek=method,mmseqs2=blank),
                    {"root":[],"A":["root"],"B":["A"]},"root")
        self.assertEqual(result["eligible"],2)
        self.assertEqual(result["metrics"]["kmerseek"]["recall"],.5)
        self.assertEqual(result["metrics"]["kmerseek"]["precision"],.5)
        self.assertEqual(result["no_ips"]["neither"],1)
        self.assertEqual(result["no_ips"]["kmerseek"],1)
