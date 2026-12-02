#!/usr/bin/env python3
"""Convert the EcoSort v3 weights (.pth) into .onnx files for the website.

Run this once on a computer that has torch, torchvision and timm installed:

    pip install torch torchvision timm onnx onnxruntime
    python convert_to_onnx.py --pth-dir path/to/modelDataset

It looks for files named like  <prefix>_s22_EcoSort_<acc>.pth  (the notebook's naming) and writes
models/<prefix>.onnx. Models whose .pth is missing are skipped; the website greys them out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models as tvm

IMG_SIZE = 160          # v3 training resolution (must match IMG_SIZE in app.js)
NUM_CLASSES = 8         # Berbahaya, Kaca, Kardus, Kertas, Logam, Medical, Organik, Plastik


def tv_head(m, attr, idx=None):
    layer = getattr(m, attr)
    if idx is None:
        setattr(m, attr, nn.Linear(layer.in_features, NUM_CLASSES))
    else:
        layer[idx] = nn.Linear(layer[idx].in_features, NUM_CLASSES)
    return m


def build_tv(fn, attr, idx=None):
    return lambda: tv_head(fn(weights=None), attr, idx)


def build_timm(timm_name):
    def f():
        import timm
        return timm.create_model(timm_name, pretrained=False, num_classes=NUM_CLASSES)
    return f


# notebook file prefix -> architecture (mirrors build_model() in the v3 notebook)
ARCH = {
    "MobileNetV2":            build_tv(tvm.mobilenet_v2, "classifier", 1),
    "MobileNetV3-Small":      build_tv(tvm.mobilenet_v3_small, "classifier", 3),
    "MobileNetV3-Large":      build_tv(tvm.mobilenet_v3_large, "classifier", 3),
    "ShuffleNetV2":           build_tv(tvm.shufflenet_v2_x1_0, "fc"),
    "RegNetY_400MF":          build_tv(tvm.regnet_y_400mf, "fc"),
    "EfficientNet_Lite0":     build_timm("efficientnet_lite0"),
    "MobileNetV4_Conv_Small": build_timm("mobilenetv4_conv_small"),
    "GhostNet_100":           build_timm("ghostnet_100"),
}


def find_pth(folder: Path, prefix: str, seed: int):
    hits = sorted(folder.rglob(f"{prefix}_s{seed}_EcoSort_*.pth"), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth-dir", default="modelDataset", help="folder with the .pth files (searched recursively)")
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--out", default="models")
    ap.add_argument("--opset", type=int, default=13)
    a = ap.parse_args()

    pth_dir, out = Path(a.pth_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import timm
        timm.layers.set_exportable(True)
    except Exception:
        pass
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
        print("onnxruntime not installed: skipping the numerical check")

    done, skipped = [], []
    for prefix, builder in ARCH.items():
        pth = find_pth(pth_dir, prefix, a.seed)
        if pth is None:
            print(f"[skip] {prefix}: no {prefix}_s{a.seed}_EcoSort_*.pth under {pth_dir}")
            skipped.append(prefix)
            continue
        model = builder()
        state = torch.load(pth, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()

        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        target = out / f"{prefix}.onnx"
        kw = dict(input_names=["input"], output_names=["logits"], opset_version=a.opset)
        try:
            torch.onnx.export(model, dummy, str(target), dynamo=False, **kw)   # torch >= 2.5: classic exporter, single file
        except TypeError:
            torch.onnx.export(model, dummy, str(target), **kw)

        msg = f"[ok]   {prefix}: {pth.name} -> {target} ({target.stat().st_size / 1e6:.1f} MB)"
        if ort is not None:
            sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
            with torch.no_grad():
                ref = model(dummy).numpy()
            got = sess.run(None, {"input": dummy.numpy()})[0]
            diff = float(np.abs(ref - got).max())
            msg += f", max logit diff {diff:.2e}"
            if diff > 1e-2:
                msg += "  <-- check this one"
        print(msg)
        done.append(prefix)

    print(f"\nExported {len(done)} model(s); skipped {len(skipped)}.")
    if not done:
        sys.exit(1)


if __name__ == "__main__":
    main()
