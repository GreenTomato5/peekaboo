import cv2
import json
import random
import numpy as np

from pathlib import Path
from tqdm import tqdm


# Config
TAG_FOLDER = Path("cnn-training/tag36h11")
OUTPUT_FOLDER = Path("cnn-training/train")

NUM_IMAGES = 80000

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 512

TAG_RESOLUTION = 1024

JPEG_QUALITY = 92

MIN_TAG_SCALE = 0.15
MAX_TAG_SCALE = 0.70


IMAGE_DIR = OUTPUT_FOLDER / "images"
LABEL_DIR = OUTPUT_FOLDER / "labels"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)


def load_tags():
    tags = []

    for file in TAG_FOLDER.glob("*.png"):
        tag = cv2.imread(
            str(file),
            cv2.IMREAD_GRAYSCALE
        )

        if tag is None:
            continue

        tag = cv2.resize(
            tag,
            (TAG_RESOLUTION, TAG_RESOLUTION),
            interpolation=cv2.INTER_NEAREST
        )

        tags.append(
            (file.stem, tag)
        )

    return tags


def transform_points(points, matrix):
    pts = np.hstack(
        [
            points,
            np.ones((4, 1))
        ]
    )

    out = (matrix @ pts.T).T

    if out.shape[1] == 3:
        out /= out[:, 2:3]

    return out[:, :2]


def rotate(img, mask, corners):
    h, w = img.shape

    angle = random.uniform(-180, 180)

    diagonal = int(np.ceil(np.sqrt(h * h + w * w)))

    pad_x = (diagonal - w) // 2
    pad_y = (diagonal - h) // 2

    img = cv2.copyMakeBorder(
        img,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        cv2.BORDER_CONSTANT,
        value=255
    )

    mask = cv2.copyMakeBorder(
        mask,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        cv2.BORDER_CONSTANT,
        value=0
    )

    corners = corners.copy()
    corners[:, 0] += pad_x
    corners[:, 1] += pad_y

    h2, w2 = img.shape

    matrix = cv2.getRotationMatrix2D(
        (w2 / 2, h2 / 2),
        angle,
        1.0
    )

    img = cv2.warpAffine(
        img,
        matrix,
        (w2, h2),
        flags=cv2.INTER_LINEAR,
        borderValue=255
    )

    mask = cv2.warpAffine(
        mask,
        matrix,
        (w2, h2),
        flags=cv2.INTER_NEAREST,
        borderValue=0
    )

    corners = transform_points(
        corners,
        matrix
    )

    return img, mask, corners


def perspective(img, mask, corners):
    h, w = img.shape

    src = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ])

    strength = random.uniform(
        0.05,
        0.30
    )

    dx = int(w * strength)
    dy = int(h * strength)

    dst = np.float32([
        [
            random.randint(0, dx),
            random.randint(0, dy)
        ],
        [
            w - random.randint(0, dx),
            random.randint(0, dy)
        ],
        [
            w - random.randint(0, dx),
            h - random.randint(0, dy)
        ],
        [
            random.randint(0, dx),
            h - random.randint(0, dy)
        ]
    ])

    matrix = cv2.getPerspectiveTransform(
        src,
        dst
    )

    out_size = (
        int(w * 1.5),
        int(h * 1.5)
    )

    img = cv2.warpPerspective(
        img,
        matrix,
        out_size,
        flags=cv2.INTER_LINEAR,
        borderValue=255
    )

    mask = cv2.warpPerspective(
        mask,
        matrix,
        out_size,
        flags=cv2.INTER_NEAREST,
        borderValue=0
    )

    corners = transform_points(
        corners,
        matrix
    )

    return img, mask, corners


def create_background():
    base = random.randint(
        50,
        210
    )

    img = np.random.normal(
        base,
        25,
        (
            IMAGE_HEIGHT,
            IMAGE_WIDTH
        )
    )

    return np.clip(
        img,
        0,
        255
    ).astype(np.uint8)


def place_tag(tag, mask, corners, background):
    scale = random.uniform(
        MIN_TAG_SCALE,
        MAX_TAG_SCALE
    )

    size = int(IMAGE_WIDTH * scale)

    old_size = tag.shape[0]

    tag = cv2.resize(
        tag,
        (size, size),
        interpolation=cv2.INTER_LINEAR
    )

    mask = cv2.resize(
        mask,
        (size, size),
        interpolation=cv2.INTER_NEAREST
    )

    corners *= size / old_size

    h, w = tag.shape

    x = random.randint(
        0,
        IMAGE_WIDTH - w
    )

    y = random.randint(
        0,
        IMAGE_HEIGHT - h
    )

    # Convert grayscale background region into RGB for blending
    roi = background[
        y:y+h,
        x:x+w
    ]

    roi = cv2.cvtColor(
        roi,
        cv2.COLOR_GRAY2BGR
    ).astype(np.float32)

    fg = np.repeat(
        tag[:, :, None],
        3,
        axis=2
    ).astype(np.float32)

    alpha = (
        mask.astype(np.float32)
        / 255.0
    )

    alpha = alpha[:, :, None]

    roi = (
        fg * alpha
        +
        roi * (1.0 - alpha)
    )

    roi = cv2.cvtColor(
        roi.astype(np.uint8),
        cv2.COLOR_BGR2GRAY
    )

    background[
        y:y+h,
        x:x+w
    ] = roi

    corners[:, 0] += x
    corners[:, 1] += y

    return background, corners


def camera_effects(img):
    img = img.astype(np.float32)

    img *= random.uniform(
        0.7,
        1.2
    )

    img += random.uniform(
        -25,
        25
    )

    noise = np.random.normal(
        0,
        random.uniform(2, 8),
        img.shape
    )

    img += noise

    img = np.clip(
        img,
        0,
        255
    ).astype(np.uint8)

    if random.random() < 0.5:
        k = random.choice(
            [3, 5]
        )

        img = cv2.GaussianBlur(
            img,
            (k, k),
            0
        )

    if random.random() < 0.25:
        k = random.choice(
            [3, 5, 7]
        )

        kernel = np.zeros(
            (k, k)
        )

        kernel[k // 2, :] = 1 / k

        img = cv2.filter2D(
            img,
            -1,
            kernel
        )

    _, encoded = cv2.imencode(
        ".jpg",
        img,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY
        ]
    )

    return cv2.imdecode(
        encoded,
        cv2.IMREAD_GRAYSCALE
    )


def generate():
    tags = load_tags()

    if not tags:
        raise RuntimeError(
            "No tags found."
        )

    base_corners = np.float32([
        [0, 0],
        [TAG_RESOLUTION, 0],
        [TAG_RESOLUTION, TAG_RESOLUTION],
        [0, TAG_RESOLUTION]
    ])

    for i in tqdm(range(NUM_IMAGES)):
        tag_id, tag = random.choice(tags)

        mask = np.ones_like(
            tag,
            dtype=np.uint8
        ) * 255

        corners = base_corners.copy()

        tag, mask, corners = rotate(
            tag,
            mask,
            corners
        )

        tag, mask, corners = perspective(
            tag,
            mask,
            corners
        )

        img = create_background()

        img, corners = place_tag(
            tag,
            mask,
            corners,
            img
        )

        img = camera_effects(
            img
        )

        name = f"{i:06d}"

        cv2.imwrite(
            str(IMAGE_DIR / f"{name}.jpg"),
            img
        )

        xs = corners[:, 0]
        ys = corners[:, 1]

        label = {
            "tag_family": "tag36h11",
            "tag_id": tag_id,
            "image_width": IMAGE_WIDTH,
            "image_height": IMAGE_HEIGHT,
            "corners": corners.tolist(),
            "bbox": {
                "x": float(xs.min()),
                "y": float(ys.min()),
                "width": float(xs.max() - xs.min()),
                "height": float(ys.max() - ys.min())
            }
        }

        with open(
            LABEL_DIR / f"{name}.json",
            "w"
        ) as f:
            json.dump(
                label,
                f
            )


if __name__ == "__main__":
    generate()