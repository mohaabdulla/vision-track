from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.utils.prune as prune


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs" / "ultralytics"))


def prune_yolo_weights(weights_path: Path, output_path: Path, amount: float = 0.10) -> dict:
    from ultralytics import YOLO

    yolo = YOLO(str(weights_path))
    pruned_layers = 0
    for module in yolo.model.modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
            prune.remove(module, "weight")
            pruned_layers += 1
    yolo.save(str(output_path))
    return {
        "method": "torch.nn.utils.prune.ln_structured",
        "amount": amount,
        "pruned_conv_layers": pruned_layers,
        "output": str(output_path.relative_to(ROOT)),
    }


def quantize_onnx(input_path: Path, output_path: Path) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,
    )
    return {
        "method": "onnxruntime.quantization.quantize_dynamic",
        "weight_type": "QInt8",
        "source_size_bytes": input_path.stat().st_size,
        "output_size_bytes": output_path.stat().st_size,
        "output": str(output_path.relative_to(ROOT)),
    }


def main() -> None:
    checkpoints = ROOT / "models" / "checkpoints"
    best = checkpoints / "best.pt"
    best_onnx = checkpoints / "best.onnx"
    quantized = checkpoints / "best_quantized.onnx"
    pruned = checkpoints / "best_pruned.pt"

    if not best_onnx.exists():
        from ultralytics import YOLO

        YOLO(str(best)).export(format="onnx", imgsz=320, dynamic=True, simplify=False)

    summary = {
        "pruning": prune_yolo_weights(best, pruned),
        "quantization": quantize_onnx(best_onnx, quantized),
    }
    summary_path = ROOT / "reports" / "optimization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
