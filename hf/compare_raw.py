"""Bit-exact comparison of two raw DbyD/AQLM checkpoint dirs (original vs. round trip).
Checks, per layer: module tree (types), every parameter and buffer (name, dtype, shape, values, requires_grad),
module attributes; then not_quantized_weights.pt and args.pt. Exit code 1 on any difference.
Usage (from the repository root): python -m hf.compare_raw <orig_dir> <roundtrip_dir>
"""
import os
import sys

import torch

import src.aq  # noqa: F401  (unpickling)
from greedy.modules import load_block  # also reads greedy blocks from earlier versions

A, B = sys.argv[1], sys.argv[2]
bad = []
n = len([f for f in os.listdir(A) if f.endswith(".pth") and f[:-4].isdigit()])
for i in range(n):
    x = load_block(f"{A}/{i}.pth")
    y = load_block(f"{B}/{i}.pth")
    mx, my = dict(x.named_modules()), dict(y.named_modules())
    if list(mx) != list(my) or any(type(mx[k]) is not type(my[k]) for k in mx):
        bad.append(f"layer {i}: module tree differs")
    for k in mx:
        if k not in my:
            continue
        va = {a: v for a, v in vars(mx[k]).items() if not a.startswith("_") and a != "config"}
        vb = {a: v for a, v in vars(my[k]).items() if not a.startswith("_") and a != "config"}
        if va.keys() != vb.keys() or any(not (torch.is_tensor(va[a]) or va[a] == vb[a]) for a in va):
            bad.append(f"layer {i} {k}: attributes differ {va} vs {vb}")
    for kind, ga, gb in (("param", x.named_parameters(), y.named_parameters()),
                         ("buffer", x.named_buffers(), y.named_buffers())):
        da, db = dict(ga), dict(gb)
        if list(da) != list(db):
            bad.append(f"layer {i}: {kind} names differ: {set(da) ^ set(db)}")
        for k in da:
            if k not in db:
                continue
            a, b = da[k], db[k]
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b) or a.requires_grad != b.requires_grad:
                bad.append(f"layer {i} {kind} {k}: {a.dtype}{tuple(a.shape)} rg={a.requires_grad} vs "
                           f"{b.dtype}{tuple(b.shape)} rg={b.requires_grad} equal={a.shape == b.shape and torch.equal(a.to(b.dtype), b)}")
    if x.training != y.training:
        bad.append(f"layer {i}: training flag differs")
na = torch.load(f"{A}/not_quantized_weights.pt", map_location="cpu")
nb = torch.load(f"{B}/not_quantized_weights.pt", map_location="cpu")
if list(na) != list(nb) or any(na[k].dtype != nb[k].dtype or not torch.equal(na[k], nb[k]) for k in na):
    bad.append("not_quantized_weights.pt differs")
if os.path.exists(f"{A}/args.pt") or os.path.exists(f"{B}/args.pt"):  # both or neither (else the file lists differ)
    if os.path.exists(f"{A}/args.pt") and os.path.exists(f"{B}/args.pt"):
        aa = torch.load(f"{A}/args.pt", map_location="cpu", weights_only=False)
        ab = torch.load(f"{B}/args.pt", map_location="cpu", weights_only=False)
        if repr(aa) != repr(ab):
            bad.append(f"args.pt differs:\n{aa}\n{ab}")
extra_a = sorted(f for f in os.listdir(A) if not (f.endswith('.pth') and f[:-4].isdigit()))
extra_b = sorted(f for f in os.listdir(B) if not (f.endswith('.pth') and f[:-4].isdigit()))
if extra_a != extra_b:
    bad.append(f"file lists differ: {extra_a} vs {extra_b}")
print(f"compared {n} layers")
if bad:
    print("MISMATCH:")
    print("\n".join(bad[:50]))
    sys.exit(1)
print("ROUND TRIP EXACT: all parameters, buffers, attributes, not-quantized weights and args identical")
