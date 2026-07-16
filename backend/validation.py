"""Pure request validation — no Modal or FastAPI imports, unit-testable anywhere."""
from __future__ import annotations

from dataclasses import dataclass

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGES = 4
VIEW_TAGS = ("front", "back", "left", "right")
QUALITIES = ("fast", "high")


class ValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ImageInput:
    filename: str
    content_type: str
    size: int
    view: str | None = None


@dataclass(frozen=True)
class GenerationRequest:
    quality: str
    images: tuple[ImageInput, ...]

    @property
    def multiview(self) -> bool:
        return len(self.images) > 1


def validate_request(images: list[ImageInput], quality: str) -> GenerationRequest:
    if quality not in QUALITIES:
        raise ValidationError("bad_quality", f"quality must be one of {'/'.join(QUALITIES)}")
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValidationError("bad_image_count", f"provide between 1 and {MAX_IMAGES} images")
    for img in images:
        if img.content_type not in ALLOWED_CONTENT_TYPES:
            raise ValidationError("bad_type", f"{img.filename}: unsupported type {img.content_type}")
        if img.size > MAX_IMAGE_BYTES:
            raise ValidationError("too_large", f"{img.filename}: exceeds the 10MB limit")
        if img.size == 0:
            raise ValidationError("empty_file", f"{img.filename}: file is empty")
    if len(images) > 1:
        views = [img.view for img in images]
        if any(v not in VIEW_TAGS for v in views):
            raise ValidationError("bad_view", "each image needs a view tag: front, back, left, or right")
        if len(set(views)) != len(views):
            raise ValidationError("duplicate_view", "view tags must be unique")
        if "front" not in views:
            raise ValidationError("missing_front", "multi-view requires a front image")
    return GenerationRequest(quality=quality, images=tuple(images))
