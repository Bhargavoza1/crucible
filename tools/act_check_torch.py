"""Checks temper's ACT (Phase 13) against the same network built from torch's own layers:
torch.nn.MultiheadAttention, F.conv2d, F.max_pool2d, F.layer_norm, and the code of ACT /
DETR for the positions (PositionEmbeddingSine, get_sinusoid_encoding_table) and the
CVAE. Input: the file act_train_app --check writes (the model, 4 held-out frames, and
temper's answers for them):

    ./apps/act_train_app --demos demos/openarm_handover.bin --backbone runs/resnet18_imagenet.ckpt --check runs/act_check.ckpt
    conda activate crucible-tools
    python ../tools/act_check_torch.py runs/act_check.ckpt

Prints the largest differences: running (z = 0), training (the CVAE with temper's eps)
and the KL. Float32 on both sides: expect about 1e-5 to 1e-4 (cuDNN, cuBLAS and torch
sum in other orders); a wrong layout or formula gives O(0.1) or more.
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


def main():
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", help="act_train_app --check's file")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    algo, task, sizes, A = read_checkpoint(args.check)
    if "act" not in sizes or "check" not in sizes:
        raise SystemExit("not an act_train_app --check file")
    cams, size, chunk, act, sdim, d, heads, ff, n_enc, n_dec, n_cvae, latent = sizes["act"]
    n = sizes["check"][0]
    T = lambda name: torch.from_numpy(A["act." + name])  # noqa: E731

    def lin(x, name):
        W, b = T(name + ".weight"), T(name + ".bias")
        return F.linear(x, W.view(b.numel(), -1), b)

    def ln(x, name):
        return F.layer_norm(x, (d,), T(name + ".weight"), T(name + ".bias"), 1e-5)

    def mha(name):
        m = torch.nn.MultiheadAttention(d, heads, batch_first=True)
        m.in_proj_weight.copy_(torch.cat([T(f"{name}.{p}.weight").view(d, d) for p in "qkv"]))
        m.in_proj_bias.copy_(torch.cat([T(f"{name}.{p}.bias") for p in "qkv"]))
        m.out_proj.weight.copy_(T(name + ".o.weight").view(d, d))
        m.out_proj.bias.copy_(T(name + ".o.bias"))
        return m

    def encoder_layer(x, pos, name):  # DETR TransformerEncoderLayer.forward_post (no dropout)
        q = x + pos
        a = mha(name + ".attn")(q, q, x, need_weights=False)[0]
        x = ln(x + a, name + ".n1")
        f = lin(F.relu(lin(x, name + ".l1")), name + ".l2")
        return ln(x + f, name + ".n2")

    def decoder_layer(t, mem, pos, qpos, name):  # DETR TransformerDecoderLayer.forward_post
        q = t + qpos
        a = mha(name + ".self")(q, q, t, need_weights=False)[0]
        t = ln(t + a, name + ".n1")
        c = mha(name + ".cross")(t + qpos, mem + pos, mem, need_weights=False)[0]
        t = ln(t + c, name + ".n2")
        f = lin(F.relu(lin(t, name + ".l1")), name + ".l2")
        return ln(t + f, name + ".n3")

    # ResNet-18 (torchvision's, frozen batch norm folded into scale / shift)
    def cbn(x, conv, bn, stride, pad, relu):
        w = torch.from_numpy(A[f"act.backbone.{conv}.weight"])
        out_c = A[f"act.backbone.{bn}.scale"].size
        k = int(round(math.sqrt(w.numel() / (out_c * x.shape[1]))))
        y = F.conv2d(x, w.view(out_c, x.shape[1], k, k), stride=stride, padding=pad)
        sc = torch.from_numpy(A[f"act.backbone.{bn}.scale"]).view(1, -1, 1, 1)
        sh = torch.from_numpy(A[f"act.backbone.{bn}.shift"]).view(1, -1, 1, 1)
        y = y * sc + sh
        return F.relu(y) if relu else y

    def resnet(x):
        x = cbn(x, "conv1", "bn1", 2, 3, True)
        x = F.max_pool2d(x, 3, 2, 1)
        for L in range(1, 5):
            for b in range(2):
                nm = f"layer{L}.{b}"
                stride = 2 if (L > 1 and b == 0) else 1
                y = cbn(x, nm + ".conv1", nm + ".bn1", stride, 1, True)
                y = cbn(y, nm + ".conv2", nm + ".bn2", 1, 1, False)
                idn = (cbn(x, nm + ".downsample.0", nm + ".downsample.1", stride, 0, False)
                       if f"act.backbone.{nm}.downsample.0.weight" in A else x)
                x = F.relu(y + idn)
        return x

    def sine_pos(h, w):  # DETR PositionEmbeddingSine(d // 2, 10000, normalize=True), its code
        npf, temperature, scale, eps = d // 2, 10000, 2 * math.pi, 1e-6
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
        return torch.cat((pos_y, pos_x), dim=3).view(h * w, d).float()  # [h w][d]

    def sinusoid_table(n_position, d_hid):  # ACT's get_sinusoid_encoding_table
        t = np.array([[p / np.power(10000, 2 * (j // 2) / d_hid) for j in range(d_hid)] for p in range(n_position)])
        t[:, 0::2] = np.sin(t[:, 0::2])
        t[:, 1::2] = np.cos(t[:, 1::2])
        return torch.from_numpy(t).float()

    images = torch.from_numpy(A["check.images"]).view(n, cams, size, size, 3)
    state = torch.from_numpy(A["check.state"]).view(n, sdim)
    actions = torch.from_numpy(A["check.actions"]).view(n, chunk, act)
    eps = torch.from_numpy(A["check.eps"]).view(n, latent)
    mean, std = T("mean"), T("std")
    qpos = (state - mean) / std

    # image tokens: the shared backbone per camera, 1x1 projection, one token per pixel
    mean_im = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_im = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    toks, pos_img = [], []
    for c in range(cams):
        x = images[:, c].permute(0, 3, 1, 2) / 255.0
        f = resnet((x - mean_im) / std_im)  # [n, 512, h, w]
        h, w = f.shape[2], f.shape[3]
        t = f.flatten(2).transpose(1, 2)  # [n, h w, 512]
        toks.append(lin(t, "input_proj"))
        pos_img.append(sine_pos(h, w) + T("cam_embed").view(cams, d)[c])
    img_tok = torch.cat(toks, dim=1)
    pos = torch.cat([T("extra_pos").view(2, d)] + pos_img, dim=0)[None]  # [1, T, d]
    proprio = lin(qpos, "state_proj")

    def run(z):
        src = torch.cat([lin(z, "latent_out")[:, None], proprio[:, None], img_tok], dim=1)
        x = src
        for li in range(n_enc):
            x = encoder_layer(x, pos, f"enc.{li}")
        tq = torch.zeros(n, chunk, d)
        qp = T("query_embed").view(chunk, d)[None]
        for li in range(n_dec):
            tq = decoder_layer(tq, x, pos, qp, f"dec.{li}")
        tq = ln(tq, "dec_norm")
        return lin(tq, "head").reshape(n, chunk * act)

    def cvae():
        cls = T("cvae.cls").view(1, 1, d).repeat(n, 1, 1)
        enc_in = torch.cat([cls, lin(qpos, "cvae.joint")[:, None], lin(actions, "cvae.action")], dim=1)
        x = enc_in
        p = sinusoid_table(2 + chunk, d)[None]
        for li in range(n_cvae):
            x = encoder_layer(x, p, f"cvae.enc.{li}")
        info = lin(x[:, 0], "cvae.latent_proj")
        mu, logvar = info[:, :latent], info[:, latent:]
        z = mu + (logvar / 2).exp() * eps
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean(0)
        return z, kl

    pred = run(torch.zeros(n, latent))
    d_pred = (pred - torch.from_numpy(A["check.predict"]).view(n, -1)).abs().max().item()
    print(f"running (z = 0):   largest difference {d_pred:.2e}  (chunk values up to {pred.abs().max().item():.2f})")
    if "act.cvae.cls" in A:
        z, kl = cvae()
        tr = run(z)
        d_tr = (tr - torch.from_numpy(A["check.train"]).view(n, -1)).abs().max().item()
        d_kl = abs(kl.item() - float(A["check.kl"][0]))
        print(f"training (CVAE):   largest difference {d_tr:.2e}")
        print(f"KL:                torch {kl.item():.6f}, temper {float(A['check.kl'][0]):.6f}")
        worst = max(d_pred, d_tr, d_kl / max(1.0, abs(kl.item())))
    else:
        worst = d_pred
    ok = worst < 1e-3
    print("MATCH" if ok else "MISMATCH: temper's ACT and torch's differ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
