import unittest

import torch
from twin.src.audit_lane_heads import components, diagnostics, prevalence, summary
from twin.src.models.twindrive_v2 import TwinDriveV2LaneFix


class LaneAuditTests(unittest.TestCase):
    def test_focal_and_tversky(self):
        y = torch.tensor([[[1.,0.,0.]]])
        v = components(torch.zeros_like(y),y)
        self.assertAlmostEqual(v["focal"].item(),.25*v["bce"].item())
        self.assertAlmostEqual(v["tv90"].item(),1-1.5/(.5+.9+.05+1),delta=1e-6)
        self.assertGreater(v["tv90"].item(),v["tv70"].item())

    def test_empty_is_included(self):
        stats = prevalence([0,360*640])
        self.assertEqual(stats["empty"],1)
        self.assertEqual(stats["fraction"],.5)

    def test_frozen_decoder_and_aggregation(self):
        net = TwinDriveV2LaneFix().eval().requires_grad_(False)
        before = {k:v.clone() for k,v in net.state_dict().items()}
        x = torch.randn(2,3,32,64)
        y = torch.zeros((2,32,64),dtype=torch.long)
        y[0,:,12:14] = 1
        with torch.no_grad():
            rows = diagnostics(net,x,y,y,y)
            ref = net(x)[1][:,0].sigmoid()>.5
        stats = summary(rows)
        self.assertEqual(stats["empty"],1)
        for data in stats["modes"].values():
            self.assertEqual(data["tp"]+data["fn"],64)
        self.assertEqual(stats["modes"]["normal"]["tp"],int((ref & y.bool()).sum()))
        for row in rows:
            self.assertAlmostEqual(row["current"],row["focal"]+row["tv90"],places=5)
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in net.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
