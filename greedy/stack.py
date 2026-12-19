"""Greedy stacking: freeze an AQLM (Ind.) k-codebook model and add ONE residual 8-bit codebook per linear layer.
Run it once per extra codebook (pass 1: --prev = the base checkpoint; pass 2: --prev = pass 1's output; ...).

Per transformer block i (inputs = outputs of the already-greedy blocks 0..i-1, as in AQLM's main.py):
  1. the original FP block runs on those inputs: its outputs are the targets, and each linear's X^T X is collected
  2. the previous checkpoint's block is loaded; every linear's current weight W_prev is frozen
  3. per linear: residual = W_fp - W_prev (in the base layer's block-Hadamard space if the base is rotated) and ONE new
     8-bit codebook (+ codes and per-row scales) is fitted to it with AQLM's own optimizer (k-means init, Adam on
     codebook/scales, beam search on codes, same hyperparameters, same X^T X objective)
  4. block fine-tuning (src.finetune.finetune_groupwise) with ONLY the new codebook and its scales trainable, so the
     earlier prefix stays exactly the previous model
  5. the block is saved to <out>/<i>.pth and its outputs become the next block's inputs
Hyperparameters, calibration data, seed and dtype are read from the base checkpoint's args.pt.

Usage (from the repository root):
  python -m greedy.stack --model_path <hf> --base <base ckpt dir> --prev <dir> --out <dir>
"""
import argparse
import os
import random
import shutil
import time

import torch
import torch.nn as nn

from aq_engine import AQEngine
from greedy.modules import GreedyLinear, rotate_weight, rotate_xtx
from main import get_inps, init_aq_engines, init_aq_engines_parallel, update_outs, update_outs_parallel
from src.aq import QuantizedLinear, QuantizedWeight
from src.datautils import get_loaders
from src.finetune import finetune_groupwise
from src.modelutils import find_sublayers, get_layers, get_model
from src.utils import using_tf32


class ResidualAQEngine(AQEngine):
    """AQEngine on a given residual weight and X^T X (both already in the base layer's space): quantize() is
    AQEngine.quantize without the rotation step and with one codebook."""

    def __init__(self, residual: torch.Tensor, XTX: torch.Tensor):
        lin = nn.Linear(residual.shape[1], residual.shape[0], bias=False, device=residual.device, dtype=torch.float32)
        lin.weight.data = residual.float().contiguous()
        super().__init__(lin)
        self.XTX = XTX.to(device=self.device, dtype=self.XTX.dtype)

    @torch.enable_grad()
    def quantize(self, *, args, verbose: bool = True) -> QuantizedWeight:
        self.quantized_weight = QuantizedWeight(
            reference_weight=self.layer.weight.detach().to(device=self.device, dtype=torch.float32),
            out_group_size=args.out_group_size,
            in_group_size=args.in_group_size,
            num_codebooks=1,
            nbits_per_codebook=args.nbits_per_codebook,
            codebook_value_nbits=args.codebook_value_nbits,
            codebook_value_num_groups=args.codebook_value_num_groups,
            scale_nbits=args.scale_nbits,
            max_iter=args.init_max_iter,
            max_points_per_centroid=args.init_max_points_per_centroid,
            devices=args.devices,
            verbose=True,
        )
        differentiable_parameters = nn.ParameterDict(
            {name: param for name, param in self.quantized_weight.named_parameters() if param.requires_grad}
        )
        opt = torch.optim.Adam(differentiable_parameters.values(), lr=args.lr, betas=(0.0, 0.95), amsgrad=True)
        replicas = None
        if len(args.devices) > 1:
            replicas = torch.nn.parallel.replicate(self, args.devices)
            replicas[0] = self
        previous_best_loss = float("inf")
        for epoch in range(args.max_epochs):
            for step in range(args.steps_per_epoch):
                if len(args.devices) == 1:
                    loss = self._compute_mse()
                else:
                    loss = self._compute_mse_parallel(args.devices, replicas, differentiable_parameters)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"Quantization loss is {loss}")
                if step == 0 and args.relative_mse_tolerance is not None:
                    if loss.item() / previous_best_loss > (1.0 - args.relative_mse_tolerance):
                        return self.quantized_weight
                    previous_best_loss = min(previous_best_loss, loss.item())
                opt.zero_grad()
                loss.backward()
                opt.step()
                if verbose and (epoch * args.steps_per_epoch + step) % args.print_frequency == 0:
                    print(f"epoch={epoch}\tstep={step}\tloss={loss.item():.10f}\t")
            seed = random.getrandbits(256)
            self.beam_search_update_codes_(
                args.devices, replicas, differentiable_parameters, seed=seed, beam_size=args.beam_size, verbose=True
            )
        return self.quantized_weight


def get_module(root: nn.Module, name: str) -> nn.Module:
    for part in name.split("."):
        root = getattr(root, part)
    return root


def set_module(root: nn.Module, name: str, new: nn.Module):
    *parents, last = name.split(".")
    for part in parents:
        root = getattr(root, part)
    setattr(root, last, new)


def load_prev_block(prev_dir: str, i: int, device) -> nn.Module:
    """First pass: the base block (QuantizedLinear) -> wrap each in GreedyLinear; later passes: already wrapped."""
    block = torch.load(os.path.join(prev_dir, f"{i}.pth"), map_location=device, weights_only=False)
    if not any(isinstance(m, GreedyLinear) for m in block.modules()):
        for name, mod in list(block.named_modules()):
            if isinstance(mod, QuantizedLinear):
                set_module(block, name, GreedyLinear(mod))
    for mod in block.modules():
        if isinstance(mod, GreedyLinear):
            mod.num_active = None
    return block


@torch.no_grad()
def act_mse(W: torch.Tensor, ref: torch.Tensor, XTX: torch.Tensor) -> float:
    d = (W - ref).to(XTX.dtype)
    return ((d @ XTX).flatten() @ d.flatten() / W.shape[0]).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--base", required=True, help="base AQLM checkpoint dir (hyperparameters from its args.pt)")
    p.add_argument("--prev", required=True, help="checkpoint whose codebooks are frozen (base dir, or previous pass)")
    p.add_argument("--out", required=True)
    p.add_argument("--nsamples", type=int, default=None, help="override, for a quick test only")
    p.add_argument("--max_layers", type=int, default=None, help="stop after this many blocks (quick test only)")
    cli = p.parse_args()

    torch.set_num_threads(min(16, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    args = argparse.Namespace(**torch.load(os.path.join(cli.base, "args.pt"), weights_only=False))
    args.model_path = cli.model_path
    args.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    if cli.nsamples:
        args.nsamples = cli.nsamples
        args.val_size = min(args.val_size, max(1, cli.nsamples // 8))
        args.finetune_batch_size = len(args.devices) * args.local_batch_size
    print("hyperparameters (from base args.pt):", {k: v for k, v in vars(args).items() if k != "devices"})
    os.makedirs(cli.out, exist_ok=True)

    model = get_model(args.model_path, None, args.dtype).train(False)
    data = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model_path=args.model_path, seqlen=args.model_seqlen
    )
    torch.manual_seed(args.seed)
    if args.val_size > 0:  # same split procedure as main.quantize_model
        all_ids = torch.randperm(len(data))
        train_data = [data[i] for i in all_ids[args.val_size :]]
        val_data = [data[i] for i in all_ids[: args.val_size]]
    else:
        train_data, val_data = data, None

    tick = time.time()
    inps, forward_args = get_inps(model, train_data, args.model_seqlen, args.devices, args.offload_activations)
    outs = [torch.zeros_like(t, pin_memory=t.is_pinned()) for t in inps]
    run_validation = bool(val_data)
    if run_validation:
        val_inps, _ = get_inps(model, val_data, args.model_seqlen, args.devices, args.offload_activations)
        val_outs = [torch.zeros_like(t, pin_memory=t.is_pinned()) for t in val_inps]
    model.config.use_cache = False
    layers = get_layers(model)
    dev0 = args.devices[0]
    multi = len(args.devices) > 1
    n_layers = len(layers) if cli.max_layers is None else min(cli.max_layers, len(layers))

    for i in range(n_layers):
        print(f"\n---------------- Layer {i} of {len(layers)} ----------------", flush=True)
        t0 = time.time()
        fp_layer = layers[i].to(dev0)
        dtype_orig = next(fp_layer.parameters()).dtype
        for k, v in forward_args.items():
            forward_args[k] = v.to(dev0) if isinstance(v, torch.Tensor) else v
        save_path = os.path.join(cli.out, f"{i}.pth")

        if os.path.exists(save_path):  # resume
            print(f"Loading layer {i} from {save_path}")
            block = torch.load(save_path, map_location=dev0, weights_only=False)
        else:
            # 1. targets (FP block outputs on the greedy model's inputs) + per-linear X^T X
            names = list(find_sublayers(fp_layer).keys())
            if run_validation:
                (
                    update_outs_parallel(args.devices, fp_layer, val_inps, val_outs, compute_mse=False, **forward_args)
                    if multi
                    else update_outs(fp_layer, val_inps[0], val_outs[0], compute_mse=False, **forward_args)
                )
            handlers = (
                init_aq_engines_parallel(args.devices, fp_layer, names, inps, outs, **forward_args)
                if multi
                else init_aq_engines(fp_layer, names, inps[0], outs[0], **forward_args)
            )
            # 2.-3. frozen previous codebooks + one new residual codebook per linear
            block = load_prev_block(cli.prev, i, dev0)
            for name in names:
                gl = get_module(block, name)
                assert isinstance(gl, GreedyLinear), name
                h = handlers[name]
                if gl.rotated:
                    signs, bs = gl.base.rotation_signs.to(dev0), gl.base.rotation_block_size
                    W_ref = rotate_weight(h.layer.weight.data.float(), signs, bs)
                    XTX = rotate_xtx(h.XTX, signs, bs).to(torch.float64)
                else:
                    W_ref = h.layer.weight.data.float()
                    XTX = h.XTX.to(torch.float64)
                with torch.no_grad():
                    W_prev = gl.dequantized_weight().float()
                print(
                    f"Quantizing residual of {name} (layer {i}); prefix has "
                    f"{gl.base_num_codebooks + len(gl.residuals)} codebooks"
                )
                qw = ResidualAQEngine(W_ref - W_prev, XTX).quantize(args=args, verbose=True)
                with torch.no_grad():
                    W_new = W_prev + qw().float()
                print(f"  activation MSE {act_mse(W_prev, W_ref, XTX):.4e} -> {act_mse(W_new, W_ref, XTX):.4e}")
                gl.residuals.append(qw)
            del handlers
            # 4. block fine-tuning: only the new codebook and its scales
            for prm in block.parameters():
                prm.requires_grad = False
            for name in names:
                new = get_module(block, name).residuals[-1]
                new.codebooks.requires_grad = True
                new.scales.requires_grad = True
            block = block.to(dtype=torch.float32)
            with using_tf32(enabled=True):
                block = finetune_groupwise(
                    layer=block,
                    train_inps=inps,
                    train_outs=outs,
                    args=args,
                    valid_inps=val_inps if run_validation else None,
                    valid_outs=val_outs if run_validation else None,
                    **forward_args,
                )
            block = block.to(dtype=dtype_orig)
            for prm in block.parameters():
                prm.requires_grad = False
            torch.save(block, save_path)
            print(f"Saved {save_path}")

        # 5. greedy block outputs -> next block's inputs
        losses = (
            update_outs_parallel(args.devices, block, inps, outs, compute_mse=True, **forward_args)
            if multi
            else update_outs(block, inps[0], outs[0], compute_mse=True, **forward_args)
        )
        stats = {"out_loss": sum(losses) / max(1, len(losses))}
        if run_validation:
            vl = (
                update_outs_parallel(args.devices, block, val_inps, val_outs, compute_mse=True, **forward_args)
                if multi
                else update_outs(block, val_inps[0], val_outs[0], compute_mse=True, **forward_args)
            )
            stats["out_val_loss"] = sum(vl) / max(1, len(vl))
            val_inps, val_outs = val_outs, val_inps
        layers[i] = fp_layer.cpu()
        del block, fp_layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
        stats["layer_time"] = time.time() - t0
        print(i, stats, flush=True)

    if n_layers == len(layers):
        torch.save({k: v for k, v in vars(args).items() if k != "devices"}, os.path.join(cli.out, "args.pt"))
        # embeddings, final norm and LM head are never quantized: same file as the base checkpoint
        shutil.copyfile(os.path.join(cli.base, "not_quantized_weights.pt"),
                        os.path.join(cli.out, "not_quantized_weights.pt"))
    print(f"greedy pass done in {time.time() - tick:.1f}s -> {cli.out}")


if __name__ == "__main__":
    main()
