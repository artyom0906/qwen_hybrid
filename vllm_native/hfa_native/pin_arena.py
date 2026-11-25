"""Pinned host memory for vLLM's expert offload without the allocator's rounding.

vLLM's UVA offloader (`--cpu-offload-gb`) pins every offloaded parameter by itself with `Tensor.pin_memory()`, and
torch's pinned allocator rounds each allocation up to a power of two.  The model's routed experts are stacked
into tensors of 0.78 and 0.39 GiB per layer, which take 1 and 0.5 GiB: 54 GiB of offloaded experts occupy 69 GiB of
host memory (measured on the workstation).
`install()` makes `Tensor.pin_memory()` place CPU tensors in shared pinned arenas of ARENA bytes (itself a power of
two, so nothing is lost), first fit, 64-byte aligned.  The returned tensor is a view into an arena: an arena lives as long as
any tensor in it, which suits model weights (never freed) and nothing else, hence the size limit.

  HFA_PIN_ARENA   1: install when hfa_native is imported (bench/run_engine.py installs it for the stock model too)
"""
import torch

ARENA = 2 << 30                       # the stacked expert tensors are 0.78 and 0.39 GiB: 2 + 1 of them fill 1.95 GiB
MAX_ITEM = ARENA
stats = {"arenas": 0, "tensors": 0, "bytes": 0}
_orig = None
_open: list = []                      # [arena, offset] with room left, first fit


def _pin(self, *args, **kwargs):
    n = self.numel() * self.element_size()
    if args or kwargs or self.device.type != "cpu" or n == 0 or n > MAX_ITEM or not self.is_contiguous() \
            or self.is_pinned():
        return _orig(self, *args, **kwargs)
    slot = next((a for a in _open if a[1] + n <= ARENA), None)
    if slot is None:
        slot = [torch.empty(ARENA, dtype=torch.uint8, device="cpu", pin_memory=True), 0]   # a default device may be set
        _open.append(slot)
        stats["arenas"] += 1
    arena, off = slot
    out = arena[off:off + n].view(self.dtype).view(self.shape)
    out.copy_(self)
    slot[1] = (off + n + 63) // 64 * 64
    if ARENA - slot[1] < (1 << 20):
        _open.remove(slot)
    stats["tensors"] += 1
    stats["bytes"] += n
    return out


def install() -> None:
    global _orig
    if _orig is None:
        _orig = torch.Tensor.pin_memory
        torch.Tensor.pin_memory = _pin
        import atexit, sys
        atexit.register(lambda: print(f"pin_arena: {stats} ", file=sys.stderr, flush=True))
