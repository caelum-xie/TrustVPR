import unittest
from hashlib import sha256
from importlib import util
from unittest.mock import patch
from types import SimpleNamespace

import torch
from torch.nn.functional import normalize

from trustvpr import salad
from trustvpr.shared_backbone import finish, backbone
from trustvpr.shared_t4 import SharedRetrieval


class SharingTests(unittest.TestCase):
    def setUp(self):
        source = salad.MODEL_DIR/"salad_aggregation.py"
        if not source.exists():
            self.skipTest("SALAD assets unavailable")
        self.assertEqual(sha256(source.read_bytes()).hexdigest(),salad.AGGREGATION_SHA256)
        spec = util.spec_from_file_location("salad_test_module",source)
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.head = mod.SALAD(num_channels=768,num_clusters=4,cluster_dim=8,token_dim=256).eval()

    def test_split_descriptor(self):
        patches = torch.randn(2,768,4,4)
        token = torch.randn(2,768)
        short = normalize(self.head.token_features(token),dim=1)
        full = self.head((patches,token))
        with patch.object(self.head.token_features,"forward",side_effect=AssertionError("duplicate projection")):
            result = finish(self.head,patches,short)
        torch.testing.assert_close(full,result)
        torch.testing.assert_close(normalize(full[:,:256],dim=1),short)

    def test_extraction_once(self):
        model = SimpleNamespace()
        enc = SimpleNamespace(model={"backbone":model,"aggregator":self.head})
        with patch.object(model,"forward_features",create=True,return_value={
                "x_norm_patchtokens":torch.randn(1,16,768),"x_norm_clstoken":torch.randn(1,768)}) as f:
            patches,token,short = backbone(enc,torch.empty(1,3,56,56))
            finish(self.head,patches,short)
            f.assert_called_once()
