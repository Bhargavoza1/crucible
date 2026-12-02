"""ResNet-18's ImageNet weights (torchvision's, IMAGENET1K_V1, as ACT uses) as a crucible
checkpoint for act_train_app --backbone (Phase 13). Needs only torch (the weights are
downloaded with torch.hub; torchvision is not needed). Run once:

    conda activate crucible-tools
    python tools/act_export_resnet18.py runs/resnet18_imagenet.ckpt

Batch norm is folded into a fixed scale and shift per channel (ACT / DETR freeze it):
    scale = weight / sqrt(running_var + 1e-5),  shift = bias - running_mean * scale
Arrays: "resnet.conv1.weight", "resnet.bn1.scale", "resnet.bn1.shift",
"resnet.layer1.0.conv1.weight", ..., "resnet.layer2.0.downsample.0.weight",
"resnet.layer2.0.downsample.1.scale", ... (torchvision's names; the fc layer is left out).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vla_export_temper import write_checkpoint  # noqa: E402

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"  # torchvision IMAGENET1K_V1


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="checkpoint to write, e.g. runs/resnet18_imagenet.ckpt")
    args = ap.parse_args()

    sd = {k: v.detach() for k, v in torch.hub.load_state_dict_from_url(URL, map_location="cpu", progress=True).items()}
    arrays = {}
    for name, v in sd.items():
        if name.startswith("fc."):
            continue
        if name.endswith(".weight") and v.dim() == 4:  # a conv
            arrays["resnet." + name] = v.double().numpy().astype(np.float32)
    bns = sorted({n[: -len(".running_mean")] for n in sd if n.endswith(".running_mean")})
    for bn in bns:
        w, b = sd[bn + ".weight"].double(), sd[bn + ".bias"].double()
        rm, rv = sd[bn + ".running_mean"].double(), sd[bn + ".running_var"].double()
        scale = w / torch.sqrt(rv + 1e-5)
        arrays["resnet." + bn + ".scale"] = scale.numpy().astype(np.float32)
        arrays["resnet." + bn + ".shift"] = (b - rm * scale).numpy().astype(np.float32)
    convs = sum(1 for n in arrays if n.endswith(".weight"))
    if convs != 20 or len(bns) != 20:
        raise SystemExit(f"expected ResNet-18's 20 convs and 20 batch norms, got {convs} and {len(bns)}")
    write_checkpoint(args.out, "resnet18", "", 0, 0, {"resnet18": [512]}, arrays)
    n = sum(a.size for a in arrays.values())
    print(f"wrote {args.out}: {convs} convs, {len(bns)} batch norms folded, {n / 1e6:.1f} M numbers")


if __name__ == "__main__":
    main()
