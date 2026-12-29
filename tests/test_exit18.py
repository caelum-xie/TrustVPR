import unittest
import torch
from trustvpr import deploy_gpu as gpu


class Count(torch.nn.Module):
    def __init__(self,i):
        super().__init__()
        self.i = i

    def forward(self,x):
        return x+[self.i]


class Net:
    blocks = [Count(i) for i in range(12)]
    norm = staticmethod(lambda x:x)
    prepare_tokens_with_masks = staticmethod(lambda x:x)


class TestDepth(unittest.TestCase):
    def test_reuse(self):
        for k in (6,8,10):
            x = gpu.prefix(Net,[],k)
            self.assertEqual(x,list(range(k)))
            self.assertEqual(gpu.finish(Net,x,k),list(range(12)))
        self.assertEqual(gpu.prefix(Net,[]),list(range(10)))
