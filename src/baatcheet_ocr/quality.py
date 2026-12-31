"""Offline image quality analysis and targeted preprocessing planner (PDF §7).

Uses OpenCV (cv2) and NumPy locally.
Policy:
- ALWAYS recommend PreprocessingVariant.ORIGINAL first.
- Suggest targeted variants ONLY when measured image metrics justify them.
- Never silently overwrite the original image array.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .contracts import PreprocessingVariant


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable thresholds for image quality diagnostics."""

    min_width: int = 320
    min_height: int = 120
    min_pixels: int = 80_000
    blur_laplacian_var_min: float = 80.0
    dark_brightness_max: float = 70.0
    overexposed_brightness_min: float = 225.0
    low_contrast_std_max: float = 35.0
    clip_ratio_max: float = 0.20
    skew_deg_min: float = 2.0
    skew_deg_max: float = 45.0


@dataclass(frozen=True)
class ImageQualityReport:
    """Measured image quality signals and conservative preprocessing plan."""

    width: int
    height: int
    channels: int
    pixel_count: int
    megapixels: float
    blur_laplacian_var: float
    is_blurry: bool
    mean_brightness: float
    is_dark: bool
    is_overexposed: bool
    contrast_std: float
    is_low_contrast: bool
    dark_clip_ratio: float
    bright_clip_ratio: float
    is_clipped: bool
    estimated_skew_deg: float | None
    needs_deskew: bool
    is_low_resolution: bool
    recommended_variants: tuple[PreprocessingVariant, ...]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not self.recommended_variants
            or self.recommended_variants[0] is not PreprocessingVariant.ORIGINAL
        ):
            raise ValueError("recommended_variants must always start with ORIGINAL.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "pixel_count": self.pixel_count,
            "megapixels": round(self.megapixels, 4),
            "blur_laplacian_var": round(self.blur_laplacian_var, 3),
            "is_blurry": self.is_blurry,
            "mean_brightness": round(self.mean_brightness, 3),
            "is_dark": self.is_dark,
            "is_overexposed": self.is_overexposed,
            "contrast_std": round(self.contrast_std, 3),
            "is_low_contrast": self.is_low_contrast,
            "dark_clip_ratio": round(self.dark_clip_ratio, 4),
            "bright_clip_ratio": round(self.bright_clip_ratio, 4),
            "is_clipped": self.is_clipped,
            "estimated_skew_deg": (
                round(self.estimated_skew_deg, 3)
                if self.estimated_skew_deg is not None
                else None
            ),
            "needs_deskew": self.needs_deskew,
            "is_low_resolution": self.is_low_resolution,
            "recommended_variants": [v.value for v in self.recommended_variants],
            "warnings": list(self.warnings),
        }


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert 2D/3D BGR/BGRA numpy image to uint8 grayscale without mutating input."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _estimate_skew_angle_deg(gray: np.ndarray) -> float | None:
    """Estimate dominant text-region skew in degrees using minAreaRect."""
    try:
        # Use inverted Otsu threshold or Canny edges depending on foreground density.
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        nonzero_ratio = float(np.count_nonzero(binary)) / float(binary.size)
        if nonzero_ratio < 0.002 or nonzero_ratio > 0.65:
            edges = cv2.Canny(gray, 50, 150)
            coords = np.column_stack(np.where(edges > 0))
        else:
            coords = np.column_stack(np.where(binary > 0))

        if len(coords) < 60:
            return None

        # OpenCV expects (x, y) ordering.
        points = coords[:, ::-1].astype(np.float32)
        rect = cv2.minAreaRect(points)
        angle = float(rect[-1])
        width, height = rect[1]
        if width < 1.0 or height < 1.0:
            return None

        # Normalise OpenCV minAreaRect angle to [-45, 45].
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0
        return angle
    except cv2.error:
        return None


class ImageQualityAnalyzer:
    """Measures image quality indicators locally via OpenCV."""

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def analyze(self, image: np.ndarray) -> ImageQualityReport:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty numpy.ndarray.")
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

        height, width = int(image.shape[0]), int(image.shape[1])
        channels = 1 if image.ndim == 2 else int(image.shape[2])
        pixel_count = height * width
        megapixels = pixel_count / 1_000_000.0

        gray = _to_grayscale(image)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        dark_clip_ratio = float(np.mean(gray <= 5))
        bright_clip_ratio = float(np.mean(gray >= 250))

        t = self.thresholds
        is_blurry = laplacian_var < t.blur_laplacian_var_min
        is_dark = mean_brightness < t.dark_brightness_max
        is_overexposed = mean_brightness > t.overexposed_brightness_min
        is_low_contrast = contrast_std < t.low_contrast_std_max
        is_clipped = (
            dark_clip_ratio > t.clip_ratio_max or bright_clip_ratio > t.clip_ratio_max
        )
        is_low_resolution = (
            width < t.min_width or height < t.min_height or pixel_count < t.min_pixels
        )

        skew_deg = _estimate_skew_angle_deg(gray)
        needs_deskew = (
            skew_deg is not None
            and t.skew_deg_min <= abs(skew_deg) <= t.skew_deg_max
        )

        # Policy: ORIGINAL is always tried first.
        variants: list[PreprocessingVariant] = [PreprocessingVariant.ORIGINAL]
        warnings: list[str] = []

        if is_blurry:
            warnings.append(
                f"Low Laplacian variance ({laplacian_var:.1f} < {t.blur_laplacian_var_min:.1f}); "
                "image may be blurry. Ask user for a sharper capture if text is uncertain."
            )
        if is_dark:
            warnings.append(
                f"Image is underexposed (mean brightness {mean_brightness:.1f} < {t.dark_brightness_max:.1f})."
            )
            variants.append(PreprocessingVariant.ILLUMINATION_NORM)
        elif is_overexposed:
            warnings.append(
                f"Image may be overexposed (mean brightness {mean_brightness:.1f} > {t.overexposed_brightness_min:.1f})."
            )
            variants.append(PreprocessingVariant.ILLUMINATION_NORM)

        if is_clipped:
            warnings.append(
                f"Exposure clipping detected (dark={dark_clip_ratio:.2%}, bright={bright_clip_ratio:.2%})."
            )
            if PreprocessingVariant.ILLUMINATION_NORM not in variants:
                variants.append(PreprocessingVariant.ILLUMINATION_NORM)

        if is_low_contrast:
            warnings.append(
                f"Low luminance contrast (std={contrast_std:.1f} < {t.low_contrast_std_max:.1f})."
            )
            variants.append(PreprocessingVariant.CLAHE_CONTRAST)

        if needs_deskew and skew_deg is not None:
            warnings.append(f"Possible skew detected ({skew_deg:.1f} deg).")
            variants.append(PreprocessingVariant.DESKEW)

        if is_low_resolution:
            warnings.append(
                f"Low resolution ({width}x{height}); upscaling cannot restore lost detail."
            )
            variants.append(PreprocessingVariant.UPSCALE_2X)

        return ImageQualityReport(
            width=width,
            height=height,
            channels=channels,
            pixel_count=pixel_count,
            megapixels=megapixels,
            blur_laplacian_var=laplacian_var,
            is_blurry=is_blurry,
            mean_brightness=mean_brightness,
            is_dark=is_dark,
            is_overexposed=is_overexposed,
            contrast_std=contrast_std,
            is_low_contrast=is_low_contrast,
            dark_clip_ratio=dark_clip_ratio,
            bright_clip_ratio=bright_clip_ratio,
            is_clipped=is_clipped,
            estimated_skew_deg=skew_deg,
            needs_deskew=needs_deskew,
            is_low_resolution=is_low_resolution,
            recommended_variants=tuple(variants),
            warnings=tuple(warnings),
        )

    def plan_preprocessing(
        self,
        report: ImageQualityReport,
        allow_variants: bool = True,
    ) -> tuple[PreprocessingVariant, ...]:
        """Return ordered preprocessing variants (always starting with ORIGINAL)."""
        if not allow_variants:
            return (PreprocessingVariant.ORIGINAL,)
        return report.recommended_variants

    def build_variant(
        self,
        image: np.ndarray,
        variant: PreprocessingVariant,
        skew_angle_deg: float | None = None,
    ) -> np.ndarray:
        """Create a non-destructive preprocessed copy of image."""
        if variant is PreprocessingVariant.ORIGINAL:
            return image.copy()

        gray = _to_grayscale(image)

        if variant is PreprocessingVariant.GRAYSCALE:
            return gray.copy()

        if variant is PreprocessingVariant.CLAHE_CONTRAST:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(gray)

        if variant is PreprocessingVariant.ILLUMINATION_NORM:
            # Divide by a large-sigma background estimate to flatten uneven lighting/dark exposure.
            background = cv2.GaussianBlur(gray, (0, 0), sigmaX=25, sigmaY=25)
            background = np.maximum(background, 1)
            normalised = cv2.divide(gray, background, scale=215)
            return np.clip(normalised, 0, 255).astype(np.uint8)

        if variant is PreprocessingVariant.BILATERAL_DENOISE:
            return cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

        if variant is PreprocessingVariant.DESKEW:
            angle = skew_angle_deg if skew_angle_deg is not None else _estimate_skew_angle_deg(gray)
            if angle is None or abs(angle) < 0.2:
                return image.copy()
            h, w = image.shape[:2]
            center = (w / 2.0, h / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            # Compute expanded bounding box to avoid cropping edge characters (PDF §7).
            cos_a = abs(matrix[0, 0])
            sin_a = abs(matrix[0, 1])
            new_w = int(round((h * sin_a) + (w * cos_a)))
            new_h = int(round((h * cos_a) + (w * sin_a)))
            matrix[0, 2] += (new_w / 2.0) - center[0]
            matrix[1, 2] += (new_h / 2.0) - center[1]
            border_val = 255 if image.ndim == 2 else (255, 255, 255)
            return cv2.warpAffine(
                image,
                matrix,
                (new_w, new_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_val,
            )

        if variant is PreprocessingVariant.UPSCALE_2X:
            h, w = image.shape[:2]
            return cv2.resize(image, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        return image.copy()
