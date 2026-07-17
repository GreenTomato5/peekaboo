from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).parent

DATA = ROOT / "yolo_dataset" / "data.yaml"

MODEL = "yolov8n.pt"

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 16
WORKERS = 4


def train():
    model = YOLO(MODEL)

    model.train(
        data=str(DATA),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        pretrained=True,
        patience=20,
        device="cpu",
        project="runs",
        name="apriltag_yolov8n"
    )


def validate():
    model = YOLO(
        "runs/apriltag_yolov8n/weights/best.pt"
    )

    results = model.val(
        data=str(DATA)
    )

    print(results)


def test():
    model = YOLO(
        "runs/apriltag_yolov8n/weights/best.pt"
    )

    results = model.val(
        data=str(DATA),
        split="test"
    )

    print(results)


def export():
    model = YOLO(
        "runs/apriltag_yolov8n/weights/best.pt"
    )

    model.export(
        format="onnx",
        imgsz=IMAGE_SIZE,
        simplify=True
    )


if __name__ == "__main__":

    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing dataset config: {DATA}"
        )

    print("Starting training...")
    train()

    print("Running validation...")
    validate()

    print("Running test...")
    test()

    print("Exporting ONNX...")
    export()

    print("Done.")