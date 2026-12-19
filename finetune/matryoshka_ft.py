"""Matryoshka fine-tuning (M-FT): end-to-end, prefix-weighted fine-tuning of a nested quantized model, i.e. a DbyD / AQLM
checkpoint written by main.py --save, or a greedy-stacking checkpoint written by greedy/stack.py.

Per step: sample one prefix k ~ alpha for the whole model, make every layer use its first k codebooks, and minimise
KL(p_FP16 || p_student,k) on a calibration sequence. The expected gradient is the gradient of sum_k alpha_k KL_k.
Trainable: codebook values and scales of every quantized weight, plus the norms and biases inside the blocks.
Frozen: the discrete codes (same storage and bits per weight), embeddings, final norm and LM head.
Data: WikiText-2 train split (src.datautils.get_loaders, as for quantization); the last --val_size sequences are held out
to monitor the weighted KL and keep the best weights. Test sets are never used.
The output dir has the input checkpoint's format, so main.py --load / --eval_num_codebooks and hf/to_hf.py work on it.

Usage (from the repository root):
  python -m finetune.matryoshka_ft --model_path <hf> --ckpt <dir> --out <dir> --prefixes 2,3,4 --alpha 0.5,0,0.5 \
      [--lr 1e-5] [--epochs 1] [--nsamples 1024] [--val_size 32] [--seqlen 4096] [--accum 8] [--grad_ckpt]
      [--student_devices cuda:0[,cuda:1...]] [--teacher_devices cuda:0[,...]] [--state FILE]
Large models: put the FP16 teacher on its own GPU(s) (--teacher_devices) and split the student's blocks over several
(--student_devices); --state FILE saves the full training state every --state_every steps and resumes from it.
"""
import argparse
import json
import os
import random
import shutil
import time

# TorchScript (src.utils.maybe_script) re-optimizes _dequantize_weight after a few calls and can reorder the tensors it
# saves for backward, which breaks gradient-checkpoint recomputation. Use the plain Python version (identical math).
os.environ.setdefault("AQ_USE_JIT", "0")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from greedy.modules import GreedyLinear  # noqa: E402
from src.aq import QuantizedLinear, QuantizedWeight, set_num_codebooks  # noqa: E402
from src.datautils import get_loaders  # noqa: E402
from src.modelutils import get_layers, get_model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model_path", required=True)
p.add_argument("--ckpt", required=True, help="quantized checkpoint dir (main.py --save or greedy/stack.py)")
p.add_argument("--out", default=None)
p.add_argument("--prefixes", required=True, help="numbers of codebooks k to validate / sample, e.g. 2,3,4")
p.add_argument("--alpha", required=True, help="sampling weight of each prefix (sums to 1), e.g. 0.5,0,0.5 (24W)")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--nsamples", type=int, default=1024)
p.add_argument("--val_size", type=int, default=32)
p.add_argument("--seqlen", type=int, default=4096)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--chunk", type=int, default=1024, help="positions per lm_head/KL chunk")
p.add_argument("--eval_every", type=int, default=32, help="optimizer steps between validation passes")
p.add_argument("--max_steps", type=int, default=None, help="stop after this many optimizer steps (quick test)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--grad_ckpt", action="store_true", help="HF gradient checkpointing (saves memory on 3B and larger)")
p.add_argument("--student_devices", default="cuda:0", help="e.g. cuda:0,cuda:1")
p.add_argument("--teacher_devices", default="cuda:0", help="e.g. cuda:2,cuda:3")
p.add_argument("--state", default=None, help="training-state file for resuming")
p.add_argument("--state_every", type=int, default=8, help="optimizer steps between state saves")
a = p.parse_args()

PREF = [int(x) for x in a.prefixes.split(",")]
ALPHA = [float(x) for x in a.alpha.split(",")]
assert len(PREF) == len(ALPHA) and abs(sum(ALPHA) - 1) < 1e-6, (PREF, ALPHA)
random.seed(a.seed)
torch.manual_seed(a.seed)
SDEV = [torch.device(d) for d in a.student_devices.split(",")]
TDEV = [torch.device(d) for d in a.teacher_devices.split(",")]
dev, tdev = SDEV[0], TDEV[0]


def _to(o, d):
    if isinstance(o, torch.Tensor):
        return o.to(d, non_blocking=True)
    if isinstance(o, (tuple, list)):
        return type(o)(_to(x, d) for x in o)
    if isinstance(o, dict):
        return {k: _to(v, d) for k, v in o.items()}
    return o


def _nbytes(m):
    return sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()))


def place(model, devices):
    """Split the blocks over devices in order, balanced by bytes; everything else goes to devices[0].
    Returns the forward-hook handles that move each block's inputs to its device."""
    blocks = get_layers(model)
    if len(devices) == 1:
        model.to(devices[0])
        return []
    sizes = [_nbytes(b) for b in blocks]
    rest = _nbytes(model) - sum(sizes)
    target = (sum(sizes) + rest) / len(devices)
    used, d, where = rest, 0, []
    for sz in sizes:
        if used + sz / 2 > target and d < len(devices) - 1:
            d, used = d + 1, 0
        where.append(d)
        used += sz
    handles = []

    def hook(device):
        return lambda mod, args, kwargs: (_to(args, device), _to(kwargs, device))

    parent = model.model
    for name, child in parent.named_children():
        if child is not blocks:
            child.to(devices[0])
    model.lm_head.to(devices[0])
    for b, w in zip(blocks, where):
        b.to(devices[w])
        handles.append(b.register_forward_pre_hook(hook(devices[w]), with_kwargs=True))
    handles.append(parent.norm.register_forward_pre_hook(hook(devices[0]), with_kwargs=True))
    left = {str(t.device) for t in list(model.parameters()) + list(model.buffers())} - {str(x) for x in devices}
    assert not left, f"tensors left on {left}"
    print(f"[m-ft] blocks per device {[where.count(i) for i in range(len(devices))]} on {[str(x) for x in devices]}",
          flush=True)
    return handles


def mem():
    return " ".join(f"cuda:{i}={torch.cuda.max_memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count()))


def set_prefix(model, k):
    """First k codebooks everywhere. DbyD / AQLM layers: QuantizedWeight uses min(k, its codebooks). Greedy layers: the
    base keeps all its codebooks, and k - base codebooks residuals are switched on (each residual has one codebook)."""
    set_num_codebooks(model, k)
    for m in model.modules():
        if isinstance(m, GreedyLinear):
            m.num_active = None if k is None else k - m.base_num_codebooks
            assert m.num_active is None or 0 <= m.num_active <= len(m.residuals), (k, len(m.residuals))


# ---------------- models ----------------
_blk0 = torch.load(os.path.join(a.ckpt, "0.pth"), map_location="cpu", weights_only=False)
SAVE_DTYPE = next(p_.dtype for p_ in _blk0.parameters() if torch.is_floating_point(p_))
del _blk0
student = get_model(a.model_path, a.ckpt, "float32").float()
layers = get_layers(student)
CODE_DTYPE = {}
for _n, _m in student.named_modules():
    if isinstance(_m, QuantizedWeight):  # codes as uint8 on the GPU (cast to int32 per call); saved in their own dtype
        assert _m.codes is not None and _m.codes.min() >= 0 and _m.codes.max() < 256, _n
        CODE_DTYPE[_n] = _m.codes.dtype
        _m.codes = torch.nn.Parameter(_m.codes.data.to(torch.uint8), requires_grad=False)
student_hooks = place(student, SDEV)
nq = sum(isinstance(m, (QuantizedLinear, GreedyLinear)) for m in student.modules())
print(f"[m-ft] ckpt={a.ckpt} blocks={len(layers)} quantized linears={nq} prefixes={PREF} alpha={ALPHA} "
      f"save dtype={SAVE_DTYPE}", flush=True)

# ---------------- trainable parameters ----------------
for prm in student.parameters():
    prm.requires_grad = False
train_params = []
for blk in layers:
    for name, prm in blk.named_parameters():
        if not torch.is_floating_point(prm):
            continue
        last = name.split(".")[-1]
        if last in ("codebooks", "scales") or "norm" in name or last == "bias":
            prm.requires_grad = True
            train_params.append(prm)
print(f"[m-ft] trainable tensors {len(train_params)}, values {sum(p.numel() for p in train_params):,}", flush=True)

teacher = get_model(a.model_path, None, "float16").eval()
place(teacher, TDEV)
print(f"[m-ft] student on {a.student_devices}, teacher on {a.teacher_devices}; loaded, GiB: {mem()}", flush=True)
for prm in teacher.parameters():
    prm.requires_grad = False
student.config.use_cache = False
if a.grad_ckpt:
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

data = get_loaders("wikitext2", nsamples=a.nsamples + a.val_size, seed=a.seed, seqlen=a.seqlen, model_path=a.model_path)
data = [d[0] if isinstance(d, (tuple, list)) else d for d in data]
train, val = data[: a.nsamples], data[a.nsamples :]
print(f"[m-ft] calibration: {len(train)} train + {len(val)} val sequences of {a.seqlen} (WikiText-2 train split)",
      flush=True)


def kl_loss(x, k):
    """Mean per-token KL(teacher || student at prefix k) on one sequence x [1, T]; chunked over positions."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ht = teacher.model(x.to(tdev)).last_hidden_state
    set_prefix(student, k)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hs = student.model(x).last_hidden_state
    tot = 0.0
    T = x.shape[1]
    for s in range(0, T, a.chunk):
        e = min(s + a.chunk, T)
        with torch.no_grad():
            lt = F.log_softmax(teacher.lm_head(ht[:, s:e]).float(), -1).to(dev)
        ls = F.log_softmax(student.lm_head(hs[:, s:e].float()), -1)
        tot = tot + F.kl_div(ls, lt, log_target=True, reduction="sum")
    return tot / T


@torch.no_grad()
def val_losses():
    student.eval()
    out = {}
    for k in PREF:
        out[k] = sum(kl_loss(v.to(dev), k).item() for v in val) / len(val)
    student.train()
    return out


opt = torch.optim.Adam(train_params, lr=a.lr, betas=(0.9, 0.95))
resume = torch.load(a.state, map_location="cpu", weights_only=False) if a.state and os.path.exists(a.state) else None
KEY = {k: getattr(a, k) for k in ("ckpt", "alpha", "prefixes", "lr", "epochs", "nsamples", "val_size", "seqlen", "accum",
                                  "seed")}
if resume is None:
    v0 = val_losses()
    w0 = sum(al * v0[k] for k, al in zip(PREF, ALPHA))
    print(f"[m-ft] step 0 val KL {json.dumps({k: round(v, 4) for k, v in v0.items()})} weighted {w0:.4f}", flush=True)
    best = (w0, 0)
    best_state = {id(p_): p_.detach().clone() for p_ in train_params}
else:
    assert resume["key"] == KEY, (resume["key"], KEY)
    w0, best = resume["w0"], resume["best"]
    with torch.no_grad():
        for p_, t_ in zip(train_params, resume["params"], strict=True):
            p_.copy_(t_)
    best_state = {id(p_): t_.to(p_.device) for p_, t_ in zip(train_params, resume["best_params"], strict=True)}
    opt.load_state_dict(resume["opt"])
    print(f"[m-ft] RESUMED from {a.state} at step {resume['step']}", flush=True)


def save_state(ep, order, next_j):
    tmp = a.state + ".tmp"
    torch.save({"key": KEY, "step": step, "ep": ep, "order": order, "next_j": next_j, "random": random.getstate(),
                "w0": w0, "best": best, "params": [p_.detach().cpu() for p_ in train_params],
                "best_params": [best_state[id(p_)].cpu() for p_ in train_params], "opt": opt.state_dict()}, tmp)
    os.replace(tmp, a.state)


student.train()
step, t0 = 0, time.time()
if resume is not None:
    step = resume["step"]
for ep in range(a.epochs):
    if resume is not None and ep < resume["ep"]:
        continue
    start_j = 0
    if resume is not None and ep == resume["ep"]:
        order, start_j = resume["order"], resume["next_j"]
        random.setstate(resume["random"])
    else:
        order = list(range(len(train)))
        random.shuffle(order)
    for j in range(start_j, len(order) - a.accum + 1, a.accum):
        if a.max_steps and step >= a.max_steps:
            break
        opt.zero_grad(set_to_none=True)
        for b in order[j : j + a.accum]:
            k = random.choices(PREF, weights=ALPHA)[0]
            (kl_loss(train[b].to(dev), k) / a.accum).backward()
        opt.step()
        step += 1
        if step % a.eval_every == 0:
            v = val_losses()
            w = sum(al * v[k] for k, al in zip(PREF, ALPHA))
            print(f"[m-ft] ep {ep} step {step} ({time.time() - t0:.0f}s) val KL "
                  f"{json.dumps({k: round(x, 4) for k, x in v.items()})} weighted {w:.4f}", flush=True)
            if w < best[0]:
                best = (w, step)
                best_state = {id(p_): p_.detach().clone() for p_ in train_params}
        if step <= 2 or step % a.eval_every == 0:
            print(f"[m-ft] step {step} ({time.time() - t0:.0f}s) peak GiB: {mem()}", flush=True)
        if a.state and step % a.state_every == 0:
            save_state(ep, order, j + a.accum)
        if a.max_steps and step >= a.max_steps:
            break
    if a.max_steps and step >= a.max_steps:
        break
v = val_losses()
w = sum(al * v[k] for k, al in zip(PREF, ALPHA))
print(f"[m-ft] final step {step} val KL {json.dumps({k: round(x, 4) for k, x in v.items()})} weighted {w:.4f}",
      flush=True)
if w < best[0]:
    best = (w, step)
    best_state = {id(p_): p_.detach().clone() for p_ in train_params}
with torch.no_grad():
    for p_ in train_params:
        p_.copy_(best_state[id(p_)])
print(f"[m-ft] keeping best weighted val KL {best[0]:.4f} at step {best[1]} (step 0 = {w0:.4f})", flush=True)

if a.out:
    os.makedirs(a.out, exist_ok=True)
    set_prefix(student, None)
    for m in student.modules():  # leave no run-time prefix setting in the saved checkpoint
        if isinstance(m, QuantizedWeight) and hasattr(m, "active_num_codebooks"):
            del m.active_num_codebooks
    if a.grad_ckpt:
        student.gradient_checkpointing_disable()
    for h_ in student_hooks:
        h_.remove()  # hooks are closures: not picklable, and must not end up in the checkpoint
    for n_, m_ in student.named_modules():
        if isinstance(m_, QuantizedWeight):
            m_.codes = torch.nn.Parameter(m_.codes.data.cpu().to(CODE_DTYPE[n_]), requires_grad=False)
    for i, blk in enumerate(layers):
        torch.save(blk.to(SAVE_DTYPE).cpu(), os.path.join(a.out, f"{i}.pth"))
    for f in os.listdir(a.ckpt):  # not_quantized_weights.pt, args.pt, ... unchanged
        if not f.endswith(".pth") or f == "not_quantized_weights.pt":
            src = os.path.join(a.ckpt, f)
            if os.path.isfile(src):
                shutil.copy(src, a.out)
    json.dump(dict(vars(a), best_step=best[1], best_val=best[0], step0_val=w0),
              open(os.path.join(a.out, "matryoshka_ft.json"), "w"), indent=1)
    print(f"[m-ft] saved to {a.out}", flush=True)
