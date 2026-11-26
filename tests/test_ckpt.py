"""hybrid_attn.ckpt: a nested checkpoint survives the safetensors round trip exactly, and torch pickles still load."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hybrid_attn import ckpt  # noqa: E402


def _example():
    g = torch.Generator().manual_seed(0)
    return {"args": {"out": "runs/x", "k_raw": 64, "lr": 1e-4, "resume": None, "flag": True},
            "qsa": [3, 7, 11], "step": 384,
            "student": {3: {"q.weight": torch.randn(4, 5, generator=g), "bias": torch.randn(5, generator=g).to(torch.bfloat16)},
                        7: {"q.weight": torch.randint(0, 255, (2, 3), generator=g, dtype=torch.uint8)}},
            "params": {"model.layers.0.A_log": torch.randn(6, generator=g, dtype=torch.float64)}}


def test_round_trip(tmp_path):
    ck = _example()
    p = str(tmp_path / "ckpt.safetensors")
    ckpt.save(ck, p)
    back = ckpt.load(p)
    assert ckpt.same(ck, back) == []
    assert list(back["student"]) == [3, 7] and isinstance(back["args"]["k_raw"], int) and back["args"]["resume"] is None


def test_pickle_still_loads(tmp_path):
    ck = _example()
    p = str(tmp_path / "ckpt.pt")
    torch.save(ck, p)
    assert ckpt.same(ck, ckpt.load(p)) == []


def test_same_reports_differences():
    a, b = _example(), _example()
    b["student"][3]["q.weight"][0, 0] += 1
    assert ckpt.same(a, b) and ckpt.same(a, a) == []
