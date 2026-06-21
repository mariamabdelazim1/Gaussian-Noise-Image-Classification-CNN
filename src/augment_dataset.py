from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from config import AUGMENTATIONS_PER_IMAGE, AUGMENTED_DATASET_DIR, CLEAN_DATASET_DIR, RANDOM_SEED, VALID_EXTENSIONS


def augment_image(image: Image.Image, rng: random.Random, output_size: tuple[int, int]) -> Image.Image:
    image = image.convert("L")
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    angle = rng.uniform(-28, 28)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)
    scale = rng.uniform(0.78, 1.18)
    width, height = image.size
    resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BICUBIC)
    image = ImageOps.fit(
        resized,
        output_size,
        method=Image.Resampling.BICUBIC,
        centering=(rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65)),
    )
    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.8)))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.72, 1.35))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.75, 1.28))
    if rng.random() < 0.45:
        arr = np.asarray(image, dtype=np.float32)
        arr += rng.gauss(0, rng.uniform(2.0, 8.0))
        image = Image.fromarray(np.uint8(np.clip(arr, 0, 255)), mode="L")
    return image


def build_augmented_dataset(
    clean_dir: Path = CLEAN_DATASET_DIR,
    output_dir: Path = AUGMENTED_DATASET_DIR,
    augmentations_per_image: int = AUGMENTATIONS_PER_IMAGE,
) -> int:
    rng = random.Random(RANDOM_SEED)
    total = 0
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_counts: dict[str, int] = {}
    for class_dir in sorted(path for path in clean_dir.iterdir() if path.is_dir()):
        train_dir = class_dir / "train"
        train_counts[class_dir.name] = len([p for p in train_dir.glob("*") if p.suffix.lower() in VALID_EXTENSIONS])
    max_train_count = max(train_counts.values()) if train_counts else 0

    for path in sorted(clean_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        relative = path.relative_to(clean_dir)
        output_path = output_dir / relative
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            image.convert("L").save(output_path)
            total += 1
            if "train" not in relative.parts:
                continue
            class_name = relative.parts[0]
            class_boost = max(1, round(max_train_count / max(train_counts.get(class_name, 1), 1)))
            class_aug_count = augmentations_per_image * class_boost
            output_size = image.size
            for index in range(class_aug_count):
                augmented = augment_image(image, rng, output_size)
                aug_name = f"{path.stem}_aug{index + 1}.png"
                augmented.save(output_path.with_name(aug_name))
                total += 1
    return total


if __name__ == "__main__":
    total = build_augmented_dataset()
    print(f"Saved {total} original + augmented images to {AUGMENTED_DATASET_DIR}")
