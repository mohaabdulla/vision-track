from __future__ import annotations

import os
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs" / "ultralytics"))


def main() -> None:
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description="Run a small VisionTrack YOLO transfer-learning job.")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy transfer_learning/weights/best.pt to models/checkpoints/best.pt after training.",
    )
    args = parser.parse_args()

    runtime_data = ROOT / "logs" / "visiontrack_data.yaml"
    runtime_data.parent.mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "data" / "coco_dataset"
    runtime_data.write_text(
        "\n".join(
            [
                f"path: {dataset.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: person",
                "",
            ]
        ),
        encoding="utf-8",
    )

    model = YOLO(str(ROOT / "models" / "checkpoints" / "best.pt"))
    result = model.train(
        data=str(runtime_data),
        epochs=1,
        imgsz=320,
        batch=1,
        workers=0,
        device="cpu",
        project=str(ROOT / "models" / "checkpoints"),
        name="transfer_learning",
        exist_ok=True,
        pretrained=True,
        verbose=False,
    )
    trained_best = ROOT / "models" / "checkpoints" / "transfer_learning" / "weights" / "best.pt"
    final_best = ROOT / "models" / "checkpoints" / "best.pt"
    if args.promote and trained_best.exists():
        final_best.write_bytes(trained_best.read_bytes())
    print(f"training_complete={trained_best.exists()}")
    print(f"best_weights={final_best}")
    print(f"promoted_to_best={args.promote and trained_best.exists()}")
    print(f"results_dir={getattr(result, 'save_dir', ROOT / 'models' / 'checkpoints' / 'transfer_learning')}")


if __name__ == "__main__":
    main()
