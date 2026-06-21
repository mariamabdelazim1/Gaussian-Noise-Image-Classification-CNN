from pathlib import Path
import shutil

from config import CLEAN_DATASET_DIR, DATASET_DIR, EXTRA_IMAGES_DIR, REPORTS_DIR
from image_processing import clean_image, estimate_quality, is_image, save_grayscale, to_grayscale_array


CLASSES = ("animals", "people")


def quality_tier(noise: float) -> str:
    if noise < 0.04:
        return "good"
    if noise < 0.06:
        return "medium_noise"
    return "high_noise"


def iter_original_images(input_dir: Path):
    for path in sorted(input_dir.rglob("*")):
        if not is_image(path):
            continue
        relative = path.relative_to(input_dir)
        if len(relative.parts) < 3 or relative.parts[0] not in CLASSES or relative.parts[1] not in {"train", "test"}:
            continue
        yield path, relative, "original"


def iter_extra_images(extra_dir: Path):
    if not extra_dir.exists():
        return
    for class_name in CLASSES:
        class_dir = extra_dir / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.rglob("*")):
            if not is_image(path):
                continue
            local = path.relative_to(class_dir)
            parts = local.parts
            if parts and parts[0] in {"train", "test"}:
                split = parts[0]
                filename = Path(*parts[1:]).with_suffix(".png") if len(parts) > 1 else Path(path.name).with_suffix(".png")
            else:
                split = "train"
                filename = local.with_suffix(".png")
            relative = Path(class_name) / split / "extra" / filename
            yield path, relative, "extra"


def clean_dataset(input_dir: Path = DATASET_DIR, output_dir: Path = CLEAN_DATASET_DIR) -> int:
    count = 0
    rows = ["path,source,split,class,noise,contrast,sharpness,tier"]
    image_items = list(iter_original_images(input_dir)) + list(iter_extra_images(EXTRA_IMAGES_DIR))
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset folder used: {input_dir.resolve()}")
    print(f"Output folder: {output_dir.resolve()}")
    print(f"Images found: {len(image_items)}")
    print("Cleaning images with OpenCV non-local means pipeline...")

    for index, (path, relative, source) in enumerate(image_items, start=1):
        output_path = output_dir / relative.with_suffix(".png")
        quality = estimate_quality(to_grayscale_array(path))
        cleaned = clean_image(path)
        save_grayscale(cleaned, output_path)
        class_name = relative.parts[0] if len(relative.parts) > 0 else ""
        split = relative.parts[1] if len(relative.parts) > 1 else ""
        rows.append(
            f"{relative},{source},{split},{class_name},{quality['noise']:.6f},{quality['contrast']:.6f},"
            f"{quality['sharpness']:.6f},{quality_tier(quality['noise'])}"
        )
        count += 1
        if index % 25 == 0 or index == len(image_items):
            print(f"  {index}/{len(image_items)} processed")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "cleaning_quality_report.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return count


if __name__ == "__main__":
    total = clean_dataset()
    print(f"Saved {total} cleaned grayscale images to {CLEAN_DATASET_DIR}")
