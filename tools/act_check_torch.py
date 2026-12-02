"""Checks temper's ACT (Phase 13) against the same network written in PyTorch from ACT's /
DETR's definitions (DETR's post-norm layers, PositionEmbeddingSine, ACT's
get_sinusoid_encoding_table and CVAE, torchvision's ResNet-18 with frozen batch norm),
in float64.

  forward check: the file act_train_app --check writes (the model, 4 held-out frames,
  temper's answers for them):
      ./apps/act_train_app --demos demos/openarm_handover.bin --backbone runs/resnet18_imagenet.ckpt --check runs/act_check.ckpt
      python ../tools/act_check_torch.py runs/act_check.ckpt
  gradient check: the file the GPU test Act.DumpGradientsForTorch writes (a tiny model,
  its inputs, and temper's gradient of every tensor for L = sum(chunk R) + w KL), against
  torch's autograd, tensor by tensor:
      CRUCIBLE_ACT_DUMP=act_grads.ckpt ./tests/tests_gpu --gtest_filter=Act.DumpGradientsForTorch
      python ../tools/act_check_torch.py --grads act_grads.ckpt

temper runs in float32 (cuDNN, cuBLAS: other summation orders), so expect differences
of about 1e-5 to 1e-4 relative; a wrong layout or formula gives O(0.01) or more.
"""
import argparse
import math
import struct
import sys

import numpy as np


def read_checkpoint(path):
    """temper/common/checkpoint.h's CRUCKPT1 (version 1)."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 0

    def take(n):
        nonlocal pos
        b = data[pos:pos + n]
        if len(b) != n:
            raise SystemExit(f"{path}: cut short")
        pos += n
        return b

    def u32():
        return struct.unpack("<I", take(4))[0]

    def s():
        return take(u32()).decode()

    if take(8) != b"CRUCKPT1" or u32() != 1:
        raise SystemExit(f"{path}: not a CRUCKPT1 file")
    algo, task = s(), s()
    take(8)  # obs_dim, act_dim
    sizes = {}
    for _ in range(u32()):
        name = s()
        n = u32()
        sizes[name] = list(struct.unpack(f"<{n}i", take(4 * n)))
    take(24)  # iteration, seed, optimizer steps
    arrays = {}
    for _ in range(u32()):
        name = s()
        n = struct.unpack("<Q", take(8))[0]
        arrays[name] = np.frombuffer(take(4 * n), dtype="<f4").copy()
    return algo, task, sizes, arrays


class Act:
    """ACT's forward in torch, functional, on the weights W (name -> tensor, 'act.' names
    without the prefix; the backbone's 'backbone.<torchvision name>')."""

    def __init__(self, sizes, W):
        import torch
        (self.cams, self.size, self.chunk, self.act, self.sdim, self.d, self.heads, self.ff, self.n_enc, self.n_dec,
         self.n_cvae, self.latent) = sizes
        self.W = W
        self.torch = torch

    def lin(self, x, name):
        b = self.W[name + ".bias"]
        return x @ self.W[name + ".weight"].view(b.numel(), -1).T + b

    def ln(self, x, name):
        import torch.nn.functional as F
        return F.layer_norm(x, (self.d,), self.W[name + ".weight"], self.W[name + ".bias"], 1e-5)

    def mha(self, q, k, v, name):  # torch.nn.MultiheadAttention's math (batch_first, no masks)
        torch = self.torch
        Q, K, V = self.lin(q, name + ".q"), self.lin(k, name + ".k"), self.lin(v, name + ".v")
        B, Tq, Tk, H = Q.shape[0], Q.shape[1], K.shape[1], self.heads
        dh = self.d // H
        Q = Q.view(B, Tq, H, dh).transpose(1, 2)
        K = K.view(B, Tk, H, dh).transpose(1, 2)
        V = V.view(B, Tk, H, dh).transpose(1, 2)
        P = torch.softmax(Q @ K.transpose(-1, -2) / math.sqrt(dh), dim=-1)
        O = (P @ V).transpose(1, 2).reshape(B, Tq, self.d)
        return self.lin(O, name + ".o")

    def encoder_layer(self, x, pos, name):  # DETR TransformerEncoderLayer.forward_post (no dropout)
        import torch.nn.functional as F
        q = x + pos
        x = self.ln(x + self.mha(q, q, x, name + ".attn"), name + ".n1")
        return self.ln(x + self.lin(F.relu(self.lin(x, name + ".l1")), name + ".l2"), name + ".n2")

    def decoder_layer(self, t, mem, pos, qpos, name):  # DETR TransformerDecoderLayer.forward_post
        import torch.nn.functional as F
        q = t + qpos
        t = self.ln(t + self.mha(q, q, t, name + ".self"), name + ".n1")
        t = self.ln(t + self.mha(t + qpos, mem + pos, mem, name + ".cross"), name + ".n2")
        return self.ln(t + self.lin(F.relu(self.lin(t, name + ".l1")), name + ".l2"), name + ".n3")

    def cbn(self, x, conv, bn, stride, pad, relu):  # conv (no bias) + frozen batch norm
        import torch.nn.functional as F
        sc, sh = self.W[f"backbone.{bn}.scale"], self.W[f"backbone.{bn}.shift"]
        out_c, in_c = sc.numel(), x.shape[1]
        w = self.W[f"backbone.{conv}.weight"]
        k = int(round(math.sqrt(w.numel() / (out_c * in_c))))
        y = F.conv2d(x, w.view(out_c, in_c, k, k), stride=stride, padding=pad)
        y = y * sc.view(1, -1, 1, 1) + sh.view(1, -1, 1, 1)
        return F.relu(y) if relu else y

    def resnet(self, x):  # torchvision resnet18 up to layer4
        import torch.nn.functional as F
        x = self.cbn(x, "conv1", "bn1", 2, 3, True)
        x = F.max_pool2d(x, 3, 2, 1)
        for L in range(1, 5):
            for b in range(2):
                nm = f"layer{L}.{b}"
                stride = 2 if (L > 1 and b == 0) else 1
                y = self.cbn(x, nm + ".conv1", nm + ".bn1", stride, 1, True)
                y = self.cbn(y, nm + ".conv2", nm + ".bn2", 1, 1, False)
                idn = (self.cbn(x, nm + ".downsample.0", nm + ".downsample.1", stride, 0, False)
                       if f"backbone.{nm}.downsample.0.weight" in self.W else x)
                x = F.relu(y + idn)
        return x

    def sine_pos(self, h, w):  # DETR PositionEmbeddingSine(d // 2, 10000, normalize=True), its code
        torch = self.torch
        npf, temperature, scale, eps = self.d // 2, 10000, 2 * math.pi, 1e-6
        not_mask = torch.ones(1, h, w, dtype=torch.float64)
        y_embed = not_mask.cumsum(1)
        x_embed = not_mask.cumsum(2)
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale
        dim_t = torch.arange(npf, dtype=torch.float64)
        dim_t = temperature ** (2 * (dim_t // 2) / npf)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).view(h * w, self.d)

    def sinusoid_table(self, n_position, d_hid):  # ACT's get_sinusoid_encoding_table
        t = np.array([[p / np.power(10000, 2 * (j // 2) / d_hid) for j in range(d_hid)] for p in range(n_position)])
        t[:, 0::2] = np.sin(t[:, 0::2])
        t[:, 1::2] = np.cos(t[:, 1::2])
        return self.torch.from_numpy(t)

    def forward(self, images, state, actions=None, eps=None):
        """images [n][cams][S][S][3] (0-255), state raw [n][sdim]; with actions and eps:
        training (the CVAE's z), else z = 0. Returns (chunk [n][chunk act], KL or None)."""
        torch, W, d, n = self.torch, self.W, self.d, images.shape[0]
        qpos = (state - W["mean"]) / W["std"]
        mean_im = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float64).view(1, 3, 1, 1)
        std_im = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float64).view(1, 3, 1, 1)
        toks, pos_img = [], []
        for c in range(self.cams):  # one backbone shared by the cameras
            x = images[:, c].permute(0, 3, 1, 2) / 255.0
            f = self.resnet((x - mean_im) / std_im)
            h, w = f.shape[2], f.shape[3]
            toks.append(self.lin(f.flatten(2).transpose(1, 2), "input_proj"))
            pos_img.append(self.sine_pos(h, w) + W["cam_embed"].view(self.cams, d)[c])
        img_tok = torch.cat(toks, dim=1)
        pos = torch.cat([W["extra_pos"].view(2, d)] + pos_img, dim=0)[None]
        kl = None
        if actions is not None:  # the CVAE encoder
            cls = W["cvae.cls"].view(1, 1, d).expand(n, 1, d)
            x = torch.cat([cls, self.lin(qpos, "cvae.joint")[:, None], self.lin(actions, "cvae.action")], dim=1)
            p = self.sinusoid_table(2 + self.chunk, d)[None]
            for li in range(self.n_cvae):
                x = self.encoder_layer(x, p, f"cvae.enc.{li}")
            info = self.lin(x[:, 0], "cvae.latent_proj")
            mu, logvar = info[:, :self.latent], info[:, self.latent:]
            z = mu + (logvar / 2).exp() * eps
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean(0)
        else:
            z = torch.zeros(n, self.latent, dtype=torch.float64)
        x = torch.cat([self.lin(z, "latent_out")[:, None], self.lin(qpos, "state_proj")[:, None], img_tok], dim=1)
        for li in range(self.n_enc):
            x = self.encoder_layer(x, pos, f"enc.{li}")
        t = torch.zeros(n, self.chunk, d, dtype=torch.float64)
        qp = W["query_embed"].view(self.chunk, d)[None]
        for li in range(self.n_dec):
            t = self.decoder_layer(t, x, pos, qp, f"dec.{li}")
        return self.lin(self.ln(t, "dec_norm"), "head").reshape(n, -1), kl


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="act_train_app --check's file, or (--grads) Act.DumpGradientsForTorch's")
    ap.add_argument("--grads", action="store_true", help="compare the gradients too (the GPU test's dump)")
    args = ap.parse_args()
    algo, task, sizes, A = read_checkpoint(args.file)
    if "act" not in sizes or "check" not in sizes:
        raise SystemExit("not an act_train_app --check / Act.DumpGradientsForTorch file")
    cfg = sizes["act"]
    n = sizes["check"][0]
    cams, S, chunk, act, sdim, latent = cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[11]
    W = {k[4:]: torch.from_numpy(v.astype(np.float64)).requires_grad_(args.grads)
         for k, v in A.items() if k.startswith("act.")}
    net = Act(cfg, W)
    t = lambda name: torch.from_numpy(A[name].astype(np.float64))  # noqa: E731
    images = t("check.images").view(n, cams, S, S, 3)
    state = t("check.state").view(n, sdim)
    worst = 0.0
    if "check.predict" in A:
        with torch.no_grad():
            pred, _ = net.forward(images, state)
        dp = (pred - t("check.predict").view(n, -1)).abs().max().item()
        print(f"running (z = 0):  largest difference {dp:.2e}  (chunk values up to {pred.abs().max().item():.2f})")
        worst = max(worst, dp)
    if "act.cvae.cls" in A and "check.train" in A:
        actions = t("check.actions").view(n, chunk, act)
        eps = t("check.eps").view(n, latent)
        with torch.set_grad_enabled(args.grads):
            tr, kl = net.forward(images, state, actions, eps)
        dt = (tr - t("check.train").view(n, -1)).abs().max().item()
        dkl = abs(kl.item() - float(A["check.kl"][0]))
        print(f"training (CVAE):  largest difference {dt:.2e};  KL torch {kl.item():.6f}, temper {float(A['check.kl'][0]):.6f}")
        worst = max(worst, dt, dkl / max(1.0, abs(kl.item())))
        if args.grads:
            if "check.R" not in A:
                raise SystemExit("no gradients in this file (it is not Act.DumpGradientsForTorch's)")
            w = float(A["check.kl_weight"][0])
            loss = (tr * t("check.R").view(n, -1)).sum() + w * kl
            names = [k for k in W if "grad." + k in A]
            grads = torch.autograd.grad(loss, [W[k] for k in names], allow_unused=True)
            rows = []
            for k, g in zip(names, grads):
                g = torch.zeros_like(W[k]) if g is None else g
                ours = t("grad." + k)
                gn = g.norm().item()
                err = (ours - g).norm().item()
                rows.append((err / max(gn, 1e-8) if gn > 1e-6 else err, k, gn, ours.norm().item()))
            missing = [k for k in W if "grad." + k not in A and k not in ("mean", "std")]
            rows.sort(reverse=True)
            print(f"gradients: {len(rows)} tensors compared (relative error |temper - torch| / |torch|), worst first:")
            for r, k, gn, on in rows[:25]:
                print(f"  {r:9.2e}  {k:40s} |torch| {gn:10.4g}  |temper| {on:10.4g}")
            if missing:
                print(f"  (no temper gradient for: {', '.join(missing[:10])})")
            bad = [r for r in rows if r[0] > 1e-3]
            print(f"{len(bad)} tensors off by more than 0.1%")
            worst = max(worst, rows[0][0] if rows else 0.0)
    ok = worst < 1e-3
    print("MATCH" if ok else "MISMATCH: temper's ACT and torch's differ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
