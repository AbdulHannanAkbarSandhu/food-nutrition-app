"""Reproducible YOLO training entry point with a mandatory dataset audit."""

import argparse
from pathlib import Path

from audit_yolo_dataset import audit_dataset


def validate_dataset(root: Path) -> dict:
    """Run the integrity audit and fail before training on invalid labels."""
    report = audit_dataset(root)
    problems = {
        key: values
        for key in ("missing_labels", "orphan_labels", "malformed_labels")
        if (values := report[key])
    }
    if report["total_images"] == 0:
        problems["empty_dataset"] = ["no images found"]
    if problems:
        summary = ", ".join(f"{key}={len(values)}" for key, values in problems.items())
        raise ValueError(f"Dataset audit failed ({summary}); fix labels before training")
    return report


def train(args: argparse.Namespace) -> dict:
    report = validate_dataset(args.data_root)
    if args.audit_only:
        return report

    from ultralytics import YOLO

    model = YOLO(args.model)
    return model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, seed=args.seed, project=str(args.project),
        name=args.name, pretrained=args.pretrained,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("foodie"))
    parser.add_argument("--data", type=Path, default=Path("foodie/data.yaml"))
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("foodie/yolo_results"))
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    report = train(args)
    if args.audit_only:
        print(f"audit_ok total_images={report['total_images']} classes={len(report['class_counts'])}")


if __name__ == "__main__":
    main()
