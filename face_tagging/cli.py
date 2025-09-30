"""Command line interface for the face tagging pipeline."""
from __future__ import annotations

import logging
from pathlib import Path

import click

from .pipeline import cluster_directory

LOG_LEVELS = {"critical": 50, "error": 40, "warning": 30, "info": 20, "debug": 10}


def configure_logging(verbosity: int) -> None:
    level = max(10, 30 - verbosity * 10)
    logging.basicConfig(level=level, format="%(asctime)s - %(levelname)s - %(message)s")


@click.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--detection-model",
    type=click.Choice(["hog", "cnn"], case_sensitive=False),
    default="hog",
    show_default=True,
    help="Face detection model. HOG works on CPU, CNN requires a GPU-enabled dlib build.",
)
@click.option("--eps", type=float, default=0.5, show_default=True, help="DBSCAN eps distance threshold")
@click.option(
    "--min-samples",
    type=int,
    default=1,
    show_default=True,
    help="Minimum samples for DBSCAN. Increase to reduce noise.",
)
@click.option("-v", "--verbose", count=True, help="Increase logging verbosity")
@click.option("-q", "--quiet", count=True, help="Reduce logging verbosity")
def main(
    input_dir: Path,
    output_dir: Path,
    detection_model: str,
    eps: float,
    min_samples: int,
    verbose: int,
    quiet: int,
) -> None:
    """Cluster faces inside INPUT_DIR and write results into OUTPUT_DIR."""

    verbosity = verbose - quiet
    configure_logging(verbosity)

    if detection_model.lower() != "hog":
        logging.warning(
            "The CNN face detector requires a GPU-enabled dlib build. "
            "For CPU-only environments, keep using the default HOG detector."
        )

    metadata_path = cluster_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        detection_model=detection_model.lower(),
        eps=eps,
        min_samples=min_samples,
    )

    logging.info("Clustering complete. Metadata stored at %s", metadata_path)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
