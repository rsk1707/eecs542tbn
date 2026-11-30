"""Local COCO/LVIS image resolution; annotation URLs never trigger downloads."""

from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from PIL import Image


class ImageResolver:
    """Resolve COCO file_name or LVIS coco_url under one or more local roots.

    A root can be the COCO directory (containing train2017/val2017), or an
    individual image directory. Paths cannot escape a supplied root.
    """

    def __init__(self, images: Sequence[dict], roots: str | Path | Sequence[str | Path]):
        self.images = {im["id"]: im for im in images}
        if len(self.images) != len(images):
            raise ValueError("Duplicate image IDs in metadata")
        self.roots = [Path(roots)] if isinstance(roots, (str, Path)) else [Path(p) for p in roots]
        if not self.roots:
            raise ValueError("At least one image root is required")

    def path(self, image_id: int) -> Path:
        image = self.images[image_id]
        name = image.get("file_name")
        url = image.get("coco_url")
        if not name:
            parsed = urlsplit(url or "")
            if parsed.scheme not in ("http", "https") or parsed.hostname != "images.cocodataset.org":
                raise ValueError(f"Missing local file_name or valid COCO URL for image {image_id}")
            name = parsed.path.lstrip("/")
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError(f"Unsafe image path for {image_id}")
        candidates = [Path(*relative.parts)]
        if len(relative.parts) > 1:
            candidates.append(Path(relative.name))
        elif url:
            # COCO metadata often has a bare file_name alongside a split URL.
            parsed = urlsplit(url)
            parts = PurePosixPath(parsed.path).parts
            if parsed.hostname == "images.cocodataset.org" and len(parts) >= 3:
                split = parts[-2]
                if split in ("train2017", "val2017", "test2017"):
                    candidates.insert(0, Path(split) / relative.name)
        for root in self.roots:
            for suffix in candidates:
                candidate = root / suffix
                resolved = candidate.resolve()
                if not resolved.is_relative_to(root.resolve()):
                    raise ValueError(f"Image path escapes its root: {candidate}")
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Image {image_id} ({name}) not found under {self.roots}")

    def load(self, image_id: int) -> Image.Image:
        metadata = self.images[image_id]
        with Image.open(self.path(image_id)) as image:
            if image.size != (metadata["width"], metadata["height"]):
                raise ValueError(f"Image dimensions disagree with annotations: {image_id}")
            return image.convert("RGB")
