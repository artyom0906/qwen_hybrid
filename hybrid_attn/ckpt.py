"""Checkpoints of this project as safetensors files (and the older torch pickles).

A checkpoint is a nested dict: plain values (training arguments, layer lists, step), and tensors under string or
integer keys, e.g. {"args": {...}, "qsa": [3, 7, ...], "student": {3: {"q_proj.weight": tensor, ...}, ...}}.
safetensors holds a flat name -> tensor table and string metadata, so `save` stores every tensor under a running
name and the dict itself, with the tensors replaced by references, as JSON in the metadata.  `load` reads either
format and returns the same nested dict, so callers do not care which one they were given.

    python -m hybrid_attn.ckpt in.pt out.safetensors      # convert, then verify the round trip
"""
from __future__ import annotations

import json
import sys

import torch

_T, _I = "__tensor__", "__int__:"


def _pack(x, tensors: dict):
    if isinstance(x, torch.Tensor):
        name = f"t{len(tensors):06d}"
        tensors[name] = x.detach().contiguous()
        return {_T: name}
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if isinstance(k, bool) or not isinstance(k, (str, int)):
                raise TypeError(f"checkpoint key {k!r}: only str and int keys are supported")
            out[(_I + str(k)) if isinstance(k, int) else k] = _pack(v, tensors)
        return out
    if isinstance(x, (list, tuple)):
        return [_pack(v, tensors) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError(f"checkpoint value of type {type(x).__name__} is not supported")


def _unpack(x, tensors: dict):
    if isinstance(x, dict):
        if set(x) == {_T}:
            return tensors[x[_T]]
        return {(int(k[len(_I):]) if k.startswith(_I) else k): _unpack(v, tensors) for k, v in x.items()}
    if isinstance(x, list):
        return [_unpack(v, tensors) for v in x]
    return x


def save(obj: dict, path: str) -> None:
    from safetensors.torch import save_file

    if not isinstance(obj.get("args", {}), dict):
        obj = dict(obj, args=vars(obj["args"]))
    tensors: dict = {}
    tree = _pack(obj, tensors)
    save_file(tensors, path, metadata={"format": "pt", "hybrid_fa_tree": json.dumps(tree)})


def load(path: str, map_location="cpu") -> dict:
    """The checkpoint at `path`: a .safetensors file written by `save`, or a torch pickle (anything else)."""
    if not str(path).endswith(".safetensors"):
        return torch.load(path, map_location=map_location, weights_only=False)
    from safetensors import safe_open

    dev = str(map_location) if map_location is not None else "cpu"
    with safe_open(path, framework="pt", device=dev) as f:
        meta = f.metadata() or {}
        if "hybrid_fa_tree" not in meta:
            raise ValueError(f"{path}: not a checkpoint written by hybrid_attn.ckpt.save")
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return _unpack(json.loads(meta["hybrid_fa_tree"]), tensors)


def same(a, b, path: str = "") -> list[str]:
    """Differences between two checkpoints (key types, values, tensor dtype / shape / bits); [] when identical."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return [f"{path}: tensor vs {type(b).__name__}"]
        if a.dtype != b.dtype or a.shape != b.shape:
            return [f"{path}: {a.dtype} {tuple(a.shape)} vs {b.dtype} {tuple(b.shape)}"]
        av, bv = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
        return [] if av.view(torch.uint8).equal(bv.view(torch.uint8)) else [f"{path}: values differ"]
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return [f"{path}: keys differ"]
        return [d for k in a for d in same(a[k], b[k], f"{path}/{k!r}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    return [] if (type(a) is type(b) and a == b) else [f"{path}: {a!r} vs {b!r}"]


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(ck.get("args", {}), dict):
        ck["args"] = vars(ck["args"])
    save(ck, dst)
    diff = same(ck, load(dst))
    print(f"{src} -> {dst}: {'identical' if not diff else diff[:5]}")
    sys.exit(1 if diff else 0)
