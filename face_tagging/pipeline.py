"""High level pipeline for clustering faces without requiring a GPU."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN

LOGGER = logging.getLogger(__name__)


def _load_face_recognition():
    try:
        import face_recognition  # type: ignore
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise ImportError(
            "face_recognition is required for face embedding extraction. "
            "Install it with `pip install face-recognition`."
        ) from exc

    return face_recognition


@dataclass
class FaceObservation:
    """Container describing a detected face."""

    source_path: Path
    location: Sequence[int]
    encoding: np.ndarray

    def to_dict(self) -> dict:
        return {
            "source_path": str(self.source_path),
            "location": list(map(int, self.location)),
        }


def iter_image_paths(directory: Path) -> Iterable[Path]:
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() in supported:
            yield path


def extract_faces(image_path: Path, model: str = "hog") -> List[FaceObservation]:
    """Extract face encodings for an image using CPU-friendly models."""

    face_recognition = _load_face_recognition()

    LOGGER.debug("Processing image %s", image_path)
    image = face_recognition.load_image_file(str(image_path))
    locations = face_recognition.face_locations(image, model=model)
    encodings = face_recognition.face_encodings(image, locations)
    observations = [
        FaceObservation(source_path=image_path, location=loc, encoding=enc)
        for loc, enc in zip(locations, encodings)
    ]
    LOGGER.debug("Found %d faces", len(observations))
    return observations


def cluster_encodings(
    observations: Sequence[FaceObservation],
    eps: float = 0.5,
    min_samples: int = 1,
) -> np.ndarray:
    """Run DBSCAN on the provided face encodings."""

    if not observations:
        return np.array([], dtype=int)

    encodings = np.stack([obs.encoding for obs in observations])
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
    labels = clustering.fit_predict(encodings)
    LOGGER.info("Generated %d clusters", len(set(labels)) - (1 if -1 in labels else 0))
    return labels


def save_cluster_results(
    observations: Sequence[FaceObservation],
    labels: np.ndarray,
    output_dir: Path,
) -> Path:
    """Persist clustering results as JSON metadata and cropped thumbnails."""

    output_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_dir = output_dir / "thumbnails"
    thumbnail_dir.mkdir(parents=True, exist_ok=True)

    clusters: dict[int, List[dict]] = {}

    for idx, (obs, label) in enumerate(zip(observations, labels)):
        record = obs.to_dict()
        record["cluster"] = int(label)
        clusters.setdefault(int(label), []).append(record)

        if label != -1:
            top, right, bottom, left = map(int, obs.location)
            with Image.open(obs.source_path) as im:
                crop = im.crop((left, top, right, bottom))
                thumb_path = thumbnail_dir / f"cluster_{label:03d}_{idx:04d}.jpg"
                crop.save(thumb_path, format="JPEG")
                record["thumbnail"] = str(thumb_path.relative_to(output_dir))

    metadata_path = output_dir / "clusters.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump({str(label): members for label, members in clusters.items()}, handle, indent=2)

    LOGGER.info("Saved clustering metadata to %s", metadata_path)
    return metadata_path


def cluster_directory(
    input_dir: Path,
    output_dir: Path,
    detection_model: str = "hog",
    eps: float = 0.5,
    min_samples: int = 1,
) -> Path:
    """Process an image directory and produce clustering metadata."""

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory {input_dir} does not exist")

    LOGGER.info("Scanning for images in %s", input_dir)
    observations: List[FaceObservation] = []
    for image_path in iter_image_paths(input_dir):
        observations.extend(extract_faces(image_path, model=detection_model))

    labels = cluster_encodings(observations, eps=eps, min_samples=min_samples)
    return save_cluster_results(observations, labels, output_dir)
