"""Snapshots on disk: the disk tier of the context cache.

One snapshot = one directory:

  meta.json           format version, model / attention fingerprint, number of tokens, sha256 of the token ids, and
                      the snapshot tree with every tensor replaced by a reference into state.safetensors
  tokens.npy          the token ids of the context, int32
  state.safetensors   all tensors, standard safetensors layout (8-byte header length, JSON header, raw data)

The tensor file is written and read in pieces of PIECE bytes, so neither direction needs a second copy of the
state in host memory (at 1M tokens the raw K/V of the 12 QSA layers alone are ~25 GB).  Writes go to a temporary
directory that is renamed when complete.

`DiskIndex` answers the one question the cache asks: which stored context is the longest one that is a prefix of
this prompt.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

FORMAT = 1
PIECE = 256 << 20
_ST = {torch.float32: "F32", torch.float64: "F64", torch.float16: "F16", torch.bfloat16: "BF16", torch.int64: "I64",
       torch.int32: "I32", torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL"}
_TS = {v: k for k, v in _ST.items()}


def token_hash(tokens) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int32).tobytes()).hexdigest()


def _split(tree, tensors: dict):
    """Tree -> JSON-able tree; tensors are moved into `tensors` and replaced by {"__t__": name, "dev": device}."""
    if torch.is_tensor(tree):
        name = f"t{len(tensors)}"
        tensors[name] = tree
        return {"__t__": name, "dev": str(tree.device)}
    if isinstance(tree, dict):
        return {"__d__": [[k, _split(v, tensors)] for k, v in tree.items()]}
    if isinstance(tree, (tuple, list)):
        return {"__l__": [_split(v, tensors) for v in tree]}
    return tree


def _join(tree, tensors: dict):
    if isinstance(tree, dict):
        if "__t__" in tree:
            return tensors[tree["__t__"]]
        if "__d__" in tree:
            return {k: _join(v, tensors) for k, v in tree["__d__"]}
        if "__l__" in tree:
            return tuple(_join(v, tensors) for v in tree["__l__"])
    return tree


def _devices(tree, out: dict) -> dict:
    if isinstance(tree, dict):
        if "__t__" in tree:
            out[tree["__t__"]] = tree.get("dev", "cpu")
        for v in (tree.get("__l__") or [x[1] for x in tree.get("__d__", [])]):
            _devices(v, out)
    return out


def same_device(recorded: str) -> torch.device:
    """Default placement on load: the device the tensor was saved from if this process has it, else cuda:0 / cpu."""
    dev = torch.device(recorded)
    if dev.type != "cuda":
        return dev
    if not torch.cuda.is_available():
        return torch.device("cpu")
    return dev if (dev.index or 0) < torch.cuda.device_count() else torch.device("cuda:0")


def _pieces(t: torch.Tensor):
    """Row-major bytes of t in pieces, without materialising a contiguous copy of a large strided view."""
    if t.numel() == 0:
        return
    if not t.is_contiguous() and t.dim() > 1:
        for x in t.unbind(0):
            yield from _pieces(x)
        return
    flat = t.reshape(-1)
    step = max(1, PIECE // t.element_size())
    for a in range(0, flat.numel(), step):
        piece = flat[a:a + step].cpu().contiguous()
        yield (piece.to(torch.uint8) if piece.dtype == torch.bool else piece.view(torch.uint8)).numpy()


def write_tensors(path: str, tensors: dict) -> int:
    header, off = {}, 0
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        header[name] = {"dtype": _ST[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as fh:
        fh.write(len(raw).to_bytes(8, "little"))
        fh.write(raw)
        for t in tensors.values():
            for piece in _pieces(t.detach()):
                fh.write(piece.tobytes())
    return 8 + len(raw) + off


def read_tensors(path: str, devices=None) -> dict:
    """devices: None (cpu), one device, or {tensor name: device}."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r") if os.path.getsize(path) > base else None
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt = _TS[meta["dtype"]]
        a, b = meta["data_offsets"]
        dev = devices.get(name) if isinstance(devices, dict) else devices
        t = torch.empty(meta["shape"], dtype=dt, device=dev)
        if b > a:
            flat, size = t.reshape(-1), t.element_size()
            step = max(1, PIECE // size)
            for i in range(0, flat.numel(), step):
                j = min(i + step, flat.numel())
                piece = torch.from_numpy(np.array(mm[base + a + i * size: base + a + j * size]))
                piece = piece.to(torch.bool) if dt == torch.bool else piece.view(dt)
                flat[i:j].copy_(piece)
        out[name] = t
    return out


def save_snapshot(path: str, tokens, snap, meta: dict) -> dict:
    """Write a bulk snapshot (state.capture(cache, bulk=True)) of the context `tokens`."""
    tokens = np.asarray(tokens, dtype=np.int32)
    tmp = f"{path}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    tensors: dict = {}
    tree = _split(snap, tensors)
    t0 = time.time()
    size = write_tensors(os.path.join(tmp, "state.safetensors"), tensors)
    np.save(os.path.join(tmp, "tokens.npy"), tokens)
    info = {"format": FORMAT, "n_tokens": int(tokens.size), "token_sha256": token_hash(tokens), "bytes": size,
            "created": time.time(), "write_s": time.time() - t0, **meta, "tree": tree}
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
    return {k: v for k, v in info.items() if k != "tree"}


def read_meta(path: str) -> dict:
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as fh:
        return json.load(fh)


def load_snapshot(path: str, device=same_device):
    """-> (tokens int32 array, snapshot tree, meta without the tree).  `device`: a device for everything, or a
    function from the device a tensor was saved from to the device it is loaded on."""
    meta = read_meta(path)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: snapshot format {meta.get('format')}, this code reads {FORMAT}")
    tokens = np.load(os.path.join(path, "tokens.npy"))
    if token_hash(tokens) != meta["token_sha256"]:
        raise ValueError(f"{path}: token ids do not match their checksum")
    tree = meta.pop("tree")
    devs = {k: (device(v) if callable(device) else device) for k, v in _devices(tree, {}).items()}
    tensors = read_tensors(os.path.join(path, "state.safetensors"), devs)
    snap = list(_join(tree, tensors))
    return tokens, snap, meta


class DiskIndex:
    """The snapshots under one directory that belong to one model fingerprint."""

    def __init__(self, root: str, fingerprint: str):
        self.root, self.fingerprint = root, fingerprint
        os.makedirs(root, exist_ok=True)
        self.entries: dict[str, dict] = {}       # name -> {"tokens": array, "meta": dict}
        self.rescan()

    def rescan(self) -> None:
        self.entries.clear()
        for name in sorted(os.listdir(self.root)):
            p = os.path.join(self.root, name)
            if ".tmp" in name or not os.path.isfile(os.path.join(p, "meta.json")):
                continue
            try:
                meta = read_meta(p)
                meta.pop("tree", None)
                if meta.get("format") != FORMAT or meta.get("fingerprint") != self.fingerprint:
                    continue
                self.entries[name] = {"tokens": np.load(os.path.join(p, "tokens.npy"), mmap_mode="r"), "meta": meta}
            except (OSError, ValueError, KeyError):
                continue

    def path(self, name: str) -> str:
        if not name or os.sep in name or name.startswith("."):
            raise ValueError(f"bad snapshot name {name!r}")
        return os.path.join(self.root, name)

    def add(self, name: str, tokens, meta: dict) -> None:
        self.entries[name] = {"tokens": np.asarray(tokens, dtype=np.int32), "meta": meta}

    def remove(self, name: str) -> None:
        self.entries.pop(name, None)
        shutil.rmtree(self.path(name), ignore_errors=True)

    def longest_prefix(self, prompt, more_than: int = 0) -> tuple[str | None, int]:
        """The stored context that is a prefix of `prompt` and longer than `more_than` tokens: (name, length)."""
        prompt = np.asarray(prompt, dtype=np.int32)
        best, best_n = None, more_than
        for name, e in self.entries.items():
            n = int(e["meta"]["n_tokens"])
            if best_n < n <= prompt.size and np.array_equal(e["tokens"][:n], prompt[:n]):
                best, best_n = name, n
        return best, (best_n if best else 0)

    def list(self) -> list[dict]:
        return [{"name": k, **{x: e["meta"].get(x) for x in ("n_tokens", "bytes", "created")}}
                for k, e in self.entries.items()]
