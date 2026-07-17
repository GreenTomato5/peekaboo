from pathlib import Path
import json
import shutil
import yaml
from tqdm import tqdm

ROOT = Path(__file__).parent
OUTPUT = ROOT / "yolo_dataset"

SPLITS = [
    "train",
    "validation",
    "test"
]


def convert_bbox(data):
    width = data["image_width"]
    height = data["image_height"]

    box = data["bbox"]

    x = box["x"]
    y = box["y"]
    w = box["width"]
    h = box["height"]

    cx = (x + w / 2) / width
    cy = (y + h / 2) / height

    w /= width
    h /= height

    return cx, cy, w, h


def prepare_split(split):
    src_images = ROOT / split / "images"
    src_labels = ROOT / split / "labels"

    dst_images = OUTPUT / split / "images"
    dst_labels = OUTPUT / split / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    json_files = sorted(src_labels.glob("*.json"))

    print(f"{split}: {len(json_files)} annotations")

    converted = 0

    for json_file in tqdm(json_files):
        image = src_images / f"{json_file.stem}.jpg"

        if not image.exists():
            print(f"Missing image: {image.name}")
            continue

        with open(json_file, "r") as f:
            data = json.load(f)

        cx, cy, w, h = convert_bbox(data)

        shutil.copy2(
            image,
            dst_images / image.name
        )

        with open(dst_labels / f"{json_file.stem}.txt", "w") as f:
            f.write(
                f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
            )

        converted += 1

    print(f"Converted {converted} samples.\n")


def create_yaml():
    config = {
        "path": str(OUTPUT.resolve()),
        "train": "train/images",
        "val": "validation/images",
        "test": "test/images",
        "names": {
            0: "apriltag"
        }
    }

    with open(OUTPUT / "data.yaml", "w") as f:
        yaml.dump(config, f, sort_keys=False)


def main():
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    for split in SPLITS:
        prepare_split(split)

    create_yaml()

    print("\nYOLO dataset created successfully.")
    print(f"Location: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()