import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import train_recall as r


class RecallTest(unittest.TestCase):
    def test_full_design(self):
        for seed in (1,2,3):
            d = r.corpus(seed)
            self.assertEqual(d['seen'].shape, (104000,6))
            self.assertEqual(len(d['order']),368000)
            self.assertEqual(len(set(map(tuple,d['seen']))),104000)
            self.assertEqual(len(set(map(tuple,d['reworded']))),104000)
            self.assertFalse(set(d['seen'][:,0]) & set(d['reworded'][:,0]))
            np.testing.assert_array_equal(d['seen'][:,3:5],d['reworded'][:,1:3])
            np.testing.assert_array_equal(d['seen'][:,1],d['reworded'][:,4])
            np.testing.assert_array_equal(np.bincount(d['order'],minlength=len(d['k'])),d['k'])
            self.assertEqual(len(set(d['choices'])),100)
            keys = d['seen'][:,3:5]
            self.assertFalse(set(map(tuple,keys[d['k']==0])) & set(map(tuple,keys[d['k']>0])))
            for idx in np.split(np.arange(len(keys)),4):
                for k,n in r.COUNTS.items():
                    labels = d['y'][idx][d['k'][idx]==k]
                    ids, ct = np.unique(labels,return_counts=True)
                    np.testing.assert_array_equal(ids,np.sort(d['choices']))
                    self.assertTrue(np.all(ct==n//100))
            if seed==1:
                np.testing.assert_array_equal(d['order'],r.corpus(seed)['order'])

    def test_each_architecture(self):
        spec = dict(vocab=128,context=128,width=32,heads=4,layers=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = torch.randint(128,(3,4,129))
            data = dict(seen=torch.randint(128,(16,6)),reworded=torch.randint(128,(16,6)),
                        y=torch.arange(16),choices=torch.arange(100),order=torch.repeat_interleave(torch.arange(4,16),torch.tensor([1]*8+[2,5,10,50])),
                        k=torch.tensor([0]*4+[1]*8+[2,5,10,50]))
            for arm in r.ARMS:
                with self.subTest(arm=arm):
                    file = root/(arm+'.pt')
                    torch.save(r.build(arm,spec).state_dict(),file)
                    initial = file.read_bytes()
                    m = r.load_model(arm,file,'cpu',spec)
                    before = m.token.weight.detach().clone()
                    r.adapt(m,data,8)
                    self.assertFalse(torch.equal(m.token.weight,before))
                    self.assertEqual(file.read_bytes(),initial)
                    scores,raw = r.measure(m,data,val)
                    self.assertEqual(scores['reworded']['1']['n'],8)
                    self.assertEqual(len(scores['validation_ppl']),3)
                    if arm.startswith('q'):
                        self.assertEqual(raw['seen_route'].shape,(16,))
                        self.assertLess(raw['seen_route'].max(),int(arm[1:]))
            real_load = r.load_model
            with patch.object(r,'OUT',root),patch.object(r,'DEST',None),patch.object(r,'source',return_value=file),patch.object(r,'load_model',side_effect=lambda arm,path,device:real_load(arm,path,device,spec)):
                r.run_one(arm,1,data,val,'test')
                r.report()
                self.assertTrue((root/'summary.csv').exists())
                self.assertIn('after_reworded',np.load(root/f'{arm}-1.npz').files)


if __name__ == '__main__':
    unittest.main()
