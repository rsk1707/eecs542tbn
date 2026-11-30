"""Grounding DINO export job; model inference belongs on a compute node."""

import importlib.metadata
import json
from pathlib import Path
import random
import subprocess

from promptcorrect.data.images import ImageResolver
from promptcorrect.data.io import new_text_file
from promptcorrect.data.prepare import file_sha256
from promptcorrect.data.records import read_records
from .export import export_detections
from .grounding_dino import GroundingDinoDetector


def run_grounding_dino(
    annotations_file: str | Path, records_file: str | Path, image_root: str | Path | list[Path],
    output: str | Path, *, model_id: str = "IDEA-Research/grounding-dino-tiny",
    device: str = "cpu", threshold: float = 0.35, text_threshold: float = 0.25,
    seed: int = 0, revision: str | None = None,
) -> dict:
    """Export detections and provenance; a manifest marks a completed export."""
    import numpy as np
    import torch

    output = Path(output)
    manifest_file = output.with_suffix(".manifest.json")
    if output.exists() or manifest_file.exists():
        raise FileExistsError("Detection output or manifest already exists")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with Path(annotations_file).open(encoding="utf-8") as stream:
        images = json.load(stream)["images"]
    resolver = ImageResolver(images, image_root)
    records = list(read_records(records_file))
    for image_id in {record.image_id for record in records}:
        resolver.path(image_id)
    detector = GroundingDinoDetector(
        model_id, device=device, threshold=threshold, text_threshold=text_threshold,
        revision=revision,
    )

    count = export_detections(records, output, detector=detector, load_image=resolver.load, log_every=25)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    manifest = {
        "model_id": model_id, "revision": revision,
        "resolved_revision": getattr(detector.model.config, "_commit_hash", None),
        "seed": seed, "device": device, "threshold": threshold,
        "text_threshold": text_threshold, "git_commit": git_commit, "dirty": dirty,
        "annotations_sha256": file_sha256(annotations_file),
        "records_sha256": file_sha256(records_file), "detections_sha256": file_sha256(output),
        "n_detections": count, "phrase_policy": "unique categories of retained objects per image",
        "queries": [{"image_id": image_id, "phrase": phrase} for image_id, phrase in
                    sorted({(r.image_id, r.category_name) for r in records})],
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "Pillow")},
    }
    model_path = Path(model_id)
    if model_path.is_dir():
        manifest["local_model_files_sha256"] = {
            path.name: file_sha256(path) for path in sorted(model_path.iterdir())
            if path.is_file() and path.suffix in (".json", ".txt", ".safetensors", ".bin")
        }
    with new_text_file(manifest_file) as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest
