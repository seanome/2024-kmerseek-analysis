import unittest
import core as c


def call(i=0, j=10, acc="A"):
    return dict(acc=acc, fragments=[[i, j]], id=f"{acc}.{i}")


class TestCore(unittest.TestCase):
    def test_rank(self):
        rows = [dict(target=t, identical=False, coordinates=[i], region_evalue=s,
                     bits=s, evalue=1, id=str(i)) for i,(t,s) in
                enumerate([("b",2), ("a",1), ("a",3), ("z","NaN")])]
        rank = c.rank(rows[::-1], "region_evalue")
        self.assertEqual(rank["distinct"], 2)
        self.assertEqual(rank["rejected"], {"nonfinite": 1})
        self.assertEqual(c.transfer(rank, {"a": {"calls":[]}}, "MQ")["calls"], [])
        self.assertEqual(c.rank(rows, "bits")["hits"][0]["id"], "2")

    def test_projection(self):
        result = c.project([call(),call(11,15)], {0:4,1:5,2:8,4:9,5:10}, 15)
        self.assertEqual([r["fragments"] for r in result], [[[4,6],[8,11]]])

    def test_assignment(self):
        self.assertEqual(c.match([call(2,12),call(4,14)], [call(2,12),call()]),
                         [(0,1),(1,0)])
        self.assertFalse(c.match([call()], [call(0,7)]))

    def test_delta(self):
        x = [call(), call(20,30)]
        self.assertFalse(any(r["eligible"] for r in c.delta(x,x,["A"])))
        new = [call(0,5),call(5,10),call(17,21,"B"),call(40,50)]
        ledger = c.delta(x,new,["A","B"])
        self.assertEqual([r["id"] for r in ledger if r["eligible"]], ["A.40"])
        self.assertEqual(len(c.additions(x,new+new,["A","B"])), 1)

    def test_cutoff(self):
        rows = [dict(split="dev",seed=1,query=i,complete=True,
                     strength=3 if i == 0 else 2 if i<3 else None,
                     calls=[call()] if i<3 else []) for i in range(100)]
        self.assertEqual(c.tune(rows)["cutoff"],3)
        self.assertFalse(c.apply(rows[1],3))
        with self.assertRaises(ValueError):
            c.tune([])

    def test_score(self):
        rows = [dict(query=i,cluster=i,gains=[call()] if i<2 else [],
                     calls=[call()] if i%2 else []) for i in range(4)]
        s = c.score(rows)
        self.assertEqual((s["tp"],s["proposed"],s["eligible"],s["queries"]), (1,2,2,4))
        self.assertIsNone(c.score([])["recall"])
        d = c.contrast([dict(r,left=r["calls"],right=[]) for r in rows])
        self.assertEqual(d["cluster"]["ci"], [0,1])
        self.assertIsNone(d["acc"]["ci"])
