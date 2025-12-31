"""
PROJECT PLASTIC AI
G17 University Ambassadors Consortium
University of Moratuwa
SDG Goal 14 - Life below water
P M Ranasinghe
11/10/2021
"""

# Exploring and improving the dataset preprocessing flow
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

DATASET_ROOT = Path("Data_Set")
TRAIN_DIR = DATASET_ROOT / "train"
IMAGE_SIZE = 416
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# --- Dataset loading helpers -------------------------------------------------
def list_yolo_files(split_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Return sorted lists of image and txt annotation files for a YOLO split."""
    image_paths = sorted(split_dir.glob("*.jpg"))
    label_paths = sorted(split_dir.glob("*.txt"))
    print(f"Found {len(image_paths)} images and {len(label_paths)} label files in {split_dir}.")
    return image_paths, label_paths


def find_missing_pairs(image_paths: Iterable[Path], label_paths: Iterable[Path]) -> Tuple[List[Path], List[Path]]:
    """Identify images without labels and labels without images to catch dataset drift early."""
    images_without_labels = [p for p in image_paths if not p.with_suffix(".txt").exists()]
    labels_without_images = [p for p in label_paths if not p.with_suffix(".jpg").exists()]
    return images_without_labels, labels_without_images


def load_yolo_annotations(image_paths: Iterable[Path]) -> pd.DataFrame:
    """Read YOLO annotations into a tidy dataframe while skipping empty lines."""
    records = []
    for img_path in tqdm(list(image_paths), desc="Reading label files"):
        label_path = img_path.with_suffix(".txt")
        if not label_path.exists():
            continue

        with open(label_path, "r") as label_file:
            for row in [line.strip() for line in label_file.readlines() if line.strip()]:
                parts = row.split()
                if len(parts) != 5:
                    continue
                records.append(
                    {
                        "image_name": img_path.name,
                        "object": int(parts[0]),
                        "x_cen": float(parts[1]),
                        "y_cen": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    }
                )

    df = pd.DataFrame(records, columns=["image_name", "object", "x_cen", "y_cen", "w", "h"])
    print(f"Loaded {len(df)} bounding boxes from {len(records)} rows.")
    return df


def yolo_to_pascal(df: pd.DataFrame, image_size: int = IMAGE_SIZE) -> pd.DataFrame:
    """Convert normalized YOLO labels into Pascal VOC bounding boxes."""
    columns = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]
    pascal = pd.DataFrame(columns=columns)

    for i in tqdm(range(len(df)), desc="Converting to Pascal VOC"):
        pascal.loc[i, "filename"] = df.loc[i, "image_name"]
        pascal.loc[i, "width"] = image_size
        pascal.loc[i, "height"] = image_size
        pascal.loc[i, "class"] = "Plastic" if df.loc[i, "object"] == 0 else "Not a Plastic"
        pascal.loc[i, "xmin"] = int((df.loc[i, "x_cen"] - df.loc[i, "w"] / 2) * image_size)
        pascal.loc[i, "ymin"] = int((df.loc[i, "y_cen"] - df.loc[i, "h"] / 2) * image_size)
        pascal.loc[i, "xmax"] = int((df.loc[i, "x_cen"] + df.loc[i, "w"] / 2) * image_size)
        pascal.loc[i, "ymax"] = int((df.loc[i, "y_cen"] + df.loc[i, "h"] / 2) * image_size)

    pascal["box_area"] = (pascal["xmax"] - pascal["xmin"]) * (pascal["ymax"] - pascal["ymin"])
    pascal["aspect_ratio"] = (pascal["xmax"] - pascal["xmin"]) / (pascal["ymax"] - pascal["ymin"]).replace(0, np.nan)
    print(pascal.head())
    return pascal


# --- Visualization helpers ---------------------------------------------------
def draw_boxes(image_path: Path, boxes_df: pd.DataFrame) -> np.ndarray:
    """Overlay bounding boxes on an image and return an RGB array."""
    img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    for _, row in boxes_df.iterrows():
        cv2.rectangle(img, (row["xmin"], row["ymin"]), (row["xmax"], row["ymax"]), (12, 204, 204), 2)
        img[row["ymin"] - 23 : row["ymin"], row["xmin"] - 1 : row["xmin"] + 85] = (12, 204, 204)
        cv2.putText(
            img,
            row["class"],
            (row["xmin"], row["ymin"] - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
    return img


def show_random_sample(pascal_voc: pd.DataFrame, split_dir: Path = TRAIN_DIR) -> None:
    """Plot a single random training image with its bounding boxes."""
    if pascal_voc.empty:
        print("No annotations available to visualize.")
        return
    choice = random.randint(0, len(pascal_voc) - 1)
    filename = pascal_voc.loc[choice, "filename"]
    test_df = pascal_voc[pascal_voc["filename"] == filename].reset_index(drop=True)
    img = draw_boxes(split_dir / filename, test_df)
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis("off")
    plt.show()


def show_grid(pascal_voc: pd.DataFrame, split_dir: Path = TRAIN_DIR, grid_size: int = 16) -> None:
    """Plot a grid of images with bounding boxes to spot annotation issues quickly."""
    if pascal_voc.empty:
        print("No annotations available to visualize.")
        return
    sample_indices = random.sample(range(0, len(pascal_voc)), min(grid_size, len(pascal_voc)))
    plt.figure(figsize=(15, 15))
    for idx, value in enumerate(sample_indices):
        filename = pascal_voc.loc[value, "filename"]
        test_df = pascal_voc[pascal_voc["filename"] == filename].reset_index(drop=True)
        img_subplot = draw_boxes(split_dir / filename, test_df)
        plt.subplot(4, 4, idx + 1)
        plt.imshow(img_subplot)
        plt.axis("off")
    plt.tight_layout()
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.show()


# --- Additional preprocessing utilities -------------------------------------
def report_dataset_health(image_paths: List[Path], label_paths: List[Path]) -> None:
    missing_labels, orphan_labels = find_missing_pairs(image_paths, label_paths)
    if missing_labels:
        print(f"{len(missing_labels)} images are missing label files. Example: {missing_labels[0]}")
    else:
        print("All images have matching label files.")

    if orphan_labels:
        print(f"{len(orphan_labels)} label files are missing images. Example: {orphan_labels[0]}")
    else:
        print("All label files map to images.")


def describe_annotations(pascal_voc: pd.DataFrame) -> None:
    """Print quick stats on class distribution and bounding box sizes."""
    if pascal_voc.empty:
        print("No annotations to describe.")
        return
    print("Class distribution:\n", pascal_voc["class"].value_counts())
    print("\nBounding box area (px^2):")
    print(pascal_voc["box_area"].describe())
    print("\nBounding box aspect ratio (w/h):")
    print(pascal_voc["aspect_ratio"].describe())

    plt.figure(figsize=(8, 8))
    plt.hist(pascal_voc["box_area"], bins=30)
    plt.title("Bounding Box Area Distribution")
    plt.xlabel("Area (px^2)")
    plt.ylabel("Count")
    plt.show()


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Apply simple denoising and contrast enhancement to an image."""
    denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    enhanced = cv2.merge([h, s, v])
    return cv2.cvtColor(enhanced, cv2.COLOR_HSV2BGR)


def save_preprocessed_samples(
    image_paths: List[Path], pascal_voc: pd.DataFrame, out_dir: Path = Path("Processed_Examples"), count: int = 4
) -> None:
    """Generate a few preprocessed samples (denoise + contrast) and save with boxes for inspection."""
    if pascal_voc.empty:
        print("No annotations available to create preprocessed samples.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    picks = random.sample(image_paths, min(count, len(image_paths)))
    for image_path in picks:
        img = cv2.imread(str(image_path))
        processed = preprocess_image(img)
        boxes = pascal_voc[pascal_voc["filename"] == image_path.name].reset_index(drop=True)
        boxed = draw_boxes(image_path, boxes)
        # Save original and processed overlays
        cv2.imwrite(str(out_dir / f"{image_path.stem}_original_boxes.jpg"), cv2.cvtColor(boxed, cv2.COLOR_RGB2BGR))
        processed_with_boxes = draw_boxes_on_array(processed, boxes)
        cv2.imwrite(
            str(out_dir / f"{image_path.stem}_processed_boxes.jpg"), cv2.cvtColor(processed_with_boxes, cv2.COLOR_RGB2BGR)
        )
    print(f"Saved {len(picks)} preprocessed inspection images to {out_dir}.")


def draw_boxes_on_array(img_bgr: np.ndarray, boxes_df: pd.DataFrame) -> np.ndarray:
    """Overlay bounding boxes on a BGR image array (used after preprocessing)."""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    for _, row in boxes_df.iterrows():
        cv2.rectangle(img, (row["xmin"], row["ymin"]), (row["xmax"], row["ymax"]), (12, 204, 204), 2)
        img[row["ymin"] - 23 : row["ymin"], row["xmin"] - 1 : row["xmin"] + 85] = (12, 204, 204)
        cv2.putText(
            img,
            row["class"],
            (row["xmin"], row["ymin"] - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
    return img


if __name__ == "__main__":
    # 1) Load dataset metadata
    images, labels = list_yolo_files(TRAIN_DIR)
    report_dataset_health(images, labels)

    # 2) Build YOLO dataframe (existing feature)
    df = load_yolo_annotations(images)

    # 3) Convert to Pascal VOC (existing feature)
    pascal_voc = yolo_to_pascal(df, image_size=IMAGE_SIZE)

    # 4) Visualize random samples (existing feature)
    show_random_sample(pascal_voc, split_dir=TRAIN_DIR)
    show_grid(pascal_voc, split_dir=TRAIN_DIR, grid_size=16)

    # 5) Inspect bounding box counts per image (existing feature)
    box_count = pascal_voc["filename"].value_counts()
    plt.figure(figsize=(8, 8))
    plt.hist(box_count)
    plt.title("Bounding Box Count Distribution")
    plt.xlabel("No of Boxes")
    plt.ylabel("Count")
    plt.show()
    print(box_count.value_counts())

    # 6) New: richer stats and sanity checks
    describe_annotations(pascal_voc)

    # 7) New: save sample preprocessed (denoised + contrast) images with boxes
    save_preprocessed_samples(images, pascal_voc)
