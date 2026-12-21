"""Audit a YOLO detection dataset for label and split integrity."""

import argparse
import json
from collections import Counter
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def audit_dataset(root: Path) -> dict:
    report = {
        "root": str(root),
        "splits": {},
        "missing_labels": [],
        "orphan_labels": [],
        "malformed_labels": [],
        "class_counts": {},
    }
    class_counts = Counter()

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        images = {
            path.stem: path for path in image_dir.iterdir()
            if image_dir.is_dir() and path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        } if image_dir.is_dir() else {}
        labels = {path.stem: path for path in label_dir.glob("*.txt")} if label_dir.is_dir() else {}
        missing = sorted(set(images) - set(labels))
        orphan = sorted(set(labels) - set(images))
        report["missing_labels"].extend(f"{split}/{name}" for name in missing)
        report["orphan_labels"].extend(f"{split}/{name}" for name in orphan)

        malformed = []
        for stem, label_path in labels.items():
            for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
                fields = line.split()
                valid = len(fields) >= 5
                if valid:
                    try:
                        class_id = int(fields[0])
                        coords = [float(value) for value in fields[1:]]
                        # YOLO detection labels have four coordinates; segmentation
                        # labels have an even number of polygon coordinates (at least
                        # three points). Both formats use normalized values.
                        shape_valid = len(coords) == 4 or (len(coords) >= 6 and len(coords) % 2 == 0)
                        valid = class_id >= 0 and shape_valid and all(0 <= value <= 1 for value in coords)
                    except ValueError:
                        valid = False
                if not valid:
                    malformed.append(f"{split}/{label_path.name}:{line_number}")
                else:
                    class_counts[str(class_id)] += 1
        report["malformed_labels"].extend(malformed)
        report["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "objects": sum(1 for stem in labels if stem in images),
        }

    report["class_counts"] = dict(sorted(class_counts.items(), key=lambda item: int(item[0])))
    report["total_images"] = sum(item["images"] for item in report["splits"].values())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("foodie"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = audit_dataset(args.root)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
    if args.strict and any(report[key] for key in ("missing_labels", "orphan_labels", "malformed_labels")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
