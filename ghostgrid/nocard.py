"""Import this first and the code written for a graphics card runs on the processor: the same answers, some thirty times slower. For what is left over when the card is
needed elsewhere. ``GHOSTGRID_JOBS`` = threads."""
import os

import torch

torch.set_num_threads(int(os.environ.get("GHOSTGRID_JOBS", 8)))


def _same(x, *a, **k):
    return x


def _float(x, *a, **k):
    return x.float()


torch.Tensor.cuda = torch.nn.Module.cuda = _same
torch.Tensor.half = torch.nn.Module.half = _float
for _name in ("arange", "tensor", "eye", "ones", "zeros"):
    def _wrap(f):
        def g(*a, **k):
            if k.get("device") == "cuda":
                k.pop("device")
            return f(*a, **k)
        return g
    setattr(torch, _name, _wrap(getattr(torch, _name)))
