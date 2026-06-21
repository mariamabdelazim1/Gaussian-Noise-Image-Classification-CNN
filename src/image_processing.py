from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import IMAGE_SIZE, MIN_CLEAN_LONG_EDGE, VALID_EXTENSIONS


MACOS_METADATA_NAMES = {".DS_Store"}

# Filenames in this dataset include values like Noise10, Noise13, Noise16, Noise20.
# Lower h keeps more detail; higher h removes more noise but can blur.
NOISE_LEVEL_TO_H = {
    10: 5,
    13: 6,
    16: 7,
    20: 8,
}

DEFAULT_H = 6
SHARPEN_AMOUNT = 0.8
CLAHE_CLIP = 1.4
MODEL_VISUAL_SCALE = 1.0


def is_image(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name in MACOS_METADATA_NAMES or path.name.startswith("._"):
        return False
    if "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in VALID_EXTENSIONS


def infer_h_from_filename(path: Path, default_h: int = DEFAULT_H) -> int:
    match = re.search(r"Noise(\d+)", path.stem, flags=re.IGNORECASE)
    if not match:
        return default_h
    return NOISE_LEVEL_TO_H.get(int(match.group(1)), default_h)


def read_image_cv2(path: Path) -> np.ndarray:
    """Read image with OpenCV while supporting paths that contain spaces."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def to_grayscale_uint8(path: Path) -> np.ndarray:
    image = read_image_cv2(path)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def to_grayscale_array(path: Path) -> np.ndarray:
    """Accept RGB or grayscale input and return a normalized grayscale array."""
    return to_grayscale_uint8(path).astype(np.float32) / 255.0


def apply_clahe_gray(image: np.ndarray, clip_limit: float = CLAHE_CLIP) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    return clahe.apply(image)


def unsharp_mask(image: np.ndarray, amount: float = SHARPEN_AMOUNT, sigma: float = 1.0) -> np.ndarray:
    if amount <= 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def upscale_image(image: np.ndarray, scale: float = MODEL_VISUAL_SCALE) -> np.ndarray:
    if scale <= 1:
        return image
    height, width = image.shape[:2]
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)


def denoise_gray_uint8(image: np.ndarray, h: int) -> np.ndarray:
    """
    Gaussian-noise cleaning used by the whole project.

    Non-local means removes Gaussian-like random grain with less blur than plain
    Gaussian smoothing. Bilateral filtering then reduces remaining small noise
    while preserving object edges. CLAHE and unsharp masking are applied after
    denoising so the cleaned image is useful both visually and for classification.
    """
    cleaned = cv2.fastNlMeansDenoising(
        image,
        None,
        h=float(h),
        templateWindowSize=7,
        searchWindowSize=21,
    )
    cleaned = cv2.bilateralFilter(cleaned, d=5, sigmaColor=35, sigmaSpace=35)
    cleaned = apply_clahe_gray(cleaned)
    cleaned = unsharp_mask(cleaned)
    return upscale_image(cleaned)


def estimate_quality(gray: np.ndarray) -> dict[str, float]:
    gray_uint8 = np.uint8(np.clip(gray, 0.0, 1.0) * 255)
    smooth = cv2.GaussianBlur(gray_uint8, (0, 0), sigmaX=0.8).astype(np.float32) / 255.0
    residual = gray - smooth
    laplacian = cv2.Laplacian(gray_uint8, cv2.CV_32F)
    return {
        "noise": float(np.std(residual)),
        "contrast": float(np.percentile(gray, 98) - np.percentile(gray, 2)),
        "sharpness": float(np.var(laplacian) / (255.0 * 255.0)),
    }


def clean_image(path: Path) -> np.ndarray:
    """Clean an image while preserving high-resolution visual output."""
    gray = to_grayscale_uint8(path)
    h = infer_h_from_filename(path)
    cleaned = denoise_gray_uint8(gray, h=h)
    return cleaned.astype(np.float32) / 255.0


def resize_to_model_input(gray: np.ndarray, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(gray, 0.0, 1.0) * 255), mode="L")
    image = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color=0)
    return np.asarray(image, dtype=np.float32) / 255.0


def preprocess_image(path: Path, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    cleaned = clean_image(path)
    return resize_to_model_input(cleaned, size)


def save_grayscale(array: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.uint8(np.clip(array, 0.0, 1.0) * 255), mode="L")
    long_edge = max(image.size)
    if long_edge < MIN_CLEAN_LONG_EDGE:
        scale = MIN_CLEAN_LONG_EDGE / long_edge
        new_size = (int(round(image.width * scale)), int(round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    image.save(output_path)
