"""Export an OpenArm VLA (.pt from tools/vla_openarm.py) for temper (Phase 12: RL
fine-tuning of the VLA in the engine, temper::VlaPolicy).

Writes a crucible checkpoint (CRUCKPT1, temper/common/checkpoint.h):
    algo "vla", task, obs_dim = the state size, act_dim = one step's actions
    layer_sizes  vla          {cams, size, text_dim, chunk, act, state_dim, flow_steps}
                 vla.cameras  the cell's camera ids, in the model's input order
                 vla.test     {B, steps_a, steps_b}
    arrays       vla.<PyTorch name>  every weight (enc.0.c1.weight, ..., vel.6.bias)
                 vla.mean, vla.std   the state normalization
                 vla.text            the instruction's text vector (fixed per task)
                 vla.test.images     B test inputs: images (uint8 values as floats),
                 vla.test.state      raw state, noise,
                 vla.test.noise
                 vla.test.chunk_a    and PyTorch's chunks for them with steps_a (the
                 vla.test.chunk_b    model's flow_steps) and steps_b (4) Euler steps
tests_gpu (VlaGpu.MatchesPyTorch) loads it and checks temper's chunks against these.

    python tools/vla_export_temper.py runs/ho_vla_st_e20.pt runs/ho_vla_st_e20.vla
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def write_checkpoint(path, algo, task, obs_dim, act_dim, layer_sizes, arrays):
    """The CRUCKPT1 format of temper/common/checkpoint.h (version 1). numpy only."""
    def s(b):
        b = b.encode()
        return struct.pack("<I", len(b)) + b

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"CRUCKPT1" + struct.pack("<I", 1) + s(algo) + s(task) + struct.pack("<ii", obs_dim, act_dim))
        f.write(struct.pack("<I", len(layer_sizes)))
        for name, dims in sorted(layer_sizes.items()):
            f.write(s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}i", *dims))
        f.write(struct.pack("<qQq", 0, 0, 0))  # iteration, seed, optimizer steps
        f.write(struct.pack("<I", len(arrays)))
        for name, v in sorted(arrays.items()):
            v = np.ascontiguousarray(np.asarray(v, dtype="<f4").ravel())
            f.write(s(name) + struct.pack("<Q", v.size) + v.tobytes())
    os.replace(tmp, path)


def main():
    import torch

    from vla_openarm import TASKS
    from vla_train import Exported, Vla

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pt", help="the VLA checkpoint (.pt) from tools/vla_openarm.py")
    ap.add_argument("out", help="the temper checkpoint to write (e.g. runs/ho_vla_st_e20.vla)")
    ap.add_argument("--test_batch", type=int, default=4)
    ap.add_argument("--steps_b", type=int, default=4, help="a second Euler step count to check (RL uses few)")
    a = ap.parse_args()

    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    task = ck.get("task", "openarm_pick_place")
    if task not in TASKS:
        raise SystemExit(f"{a.pt}: unknown task {task}")
    T = TASKS[task]
    cams, size, chunk, steps = list(ck["cameras"]), int(ck["size"]), int(ck["chunk"]), int(ck["flow_steps"])
    model = Vla(len(cams), size, ck["text_dim"], chunk, T["state"], T["act"])
    model.load_state_dict(ck["model"])
    model.eval()
    mean, std = np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32)
    text = np.asarray(ck["text_vector"], np.float32)

    arrays = {"vla." + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    arrays["vla.mean"], arrays["vla.std"], arrays["vla.text"] = mean, std, text

    # a test: random images and state, fixed noise; PyTorch's chunks with steps and steps_b
    B = a.test_batch
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(B, len(cams), size, size, 3), dtype=np.uint8)
    state = (mean + rng.normal(size=(B, T["state"])) * np.where(std < 1e20, std, 1.0)).astype(np.float32)
    noise = rng.normal(size=(B, chunk * T["act"])).astype(np.float32)
    chunks = []
    with torch.no_grad():
        for n in (steps, a.steps_b):
            ex = Exported(model, mean, std, n).eval()
            out = ex(torch.from_numpy(images), torch.from_numpy(state), torch.from_numpy(np.stack([text] * B)),
                     torch.from_numpy(noise))
            chunks.append(out.numpy().reshape(B, -1))
    arrays["vla.test.images"] = images.astype(np.float32)
    arrays["vla.test.state"], arrays["vla.test.noise"] = state, noise
    arrays["vla.test.chunk_a"], arrays["vla.test.chunk_b"] = chunks

    layer_sizes = {"vla": [len(cams), size, int(ck["text_dim"]), chunk, T["act"], T["state"], steps],
                   "vla.cameras": [int(c) for c in cams], "vla.test": [B, steps, a.steps_b]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_checkpoint(a.out, "vla", task, T["state"], T["act"], layer_sizes, arrays)
    n = sum(v.size for k, v in arrays.items() if not k.startswith("vla.test"))
    print(f"wrote {a.out}: {task} VLA, cameras {cams} at {size}x{size}, chunk {chunk} x {T['act']}, "
          f"{steps} flow steps, {n / 1e6:.2f} M numbers; test: {B} inputs, chunks for {steps} and {a.steps_b} steps")


if __name__ == "__main__":
    main()
