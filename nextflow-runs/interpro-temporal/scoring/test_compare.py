import unittest
from compare import collapse, compare


def call(i):
    return dict(id=str(i),acc="A",member="Pfam",fragments=[[i,i+10]])


class TestCompare(unittest.TestCase):
    def test_nontransitive(self):
        self.assertEqual([x["support"] for x in collapse([call(4),call(2),call(0)])],
                         [["0","2"],["4"]])

    def test_abstentions_and_unconfirmed(self):
        blank = dict.fromkeys("abc",[])
        test = dict(blank,a=[call(0)],b=[call(0)])
        left = dict(blank,a=[call(0)],c=[call(0),call(15)])
        result = compare(dict(zip("abc","123")),blank,test,left,blank,["A"],["A"])
        self.assertEqual(result["left"]["confirmed_fraction"],1/3)
        self.assertEqual(result["left"]["recall"],.5)
        self.assertEqual(result["paired"]["cluster"]["difference"],.5)
        self.assertIsNone(result["paired"]["acc"]["ci"])
        with self.assertRaises(ValueError):
            compare(dict(zip("abc","123")),blank,test,left,{},["A"],["A"])
