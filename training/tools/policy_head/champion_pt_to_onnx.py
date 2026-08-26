#!/usr/bin/env python3
"""Convert the PyTorch champion (.pt) to a dynamic-batch ONNX model.

The existing `claustro_nn_batch_worker` expects:
  input:  "features" float32 [B, 16, 9, 9]
  outputs: "value_stm" float32 [B, 1]
           "policy"    float32 [B, 209]
           "aux"       float32 [B, 2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    model = torch.jit.load(args.champion, map_location="cpu")
    model.eval()

    dummy = torch.zeros(1, 16, 9, 9)
    # Run once to get output names/shapes.
    with torch.no_grad():
        outs = model(dummy)
    print("output tuple length:", len(outs))
    for i, t in enumerate(outs):
        print(i, t.shape)

    input_names = ["features"]
    # PyTorch forward returns (policy[B,209], value[B,1], aux[B,2]) in this order.
    output_names = ["policy", "value_stm", "aux"]
    dynamic_axes = {"features": {0: "batch"}, "policy": {0: "batch"}, "value_stm": {0: "batch"}, "aux": {0: "batch"}}

    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=11,
        verbose=False,
        dynamo=False,
    )
    print(f"exported {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
