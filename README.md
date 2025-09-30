# face-tagging

Offline face clustering and tagging pipeline intended to run on Windows without a GPU. The
provided CLI scans a directory of photos, extracts face embeddings using the CPU-friendly HOG
model from [`face_recognition`](https://github.com/ageitgey/face_recognition), clusters them with
DBSCAN, and produces metadata and thumbnails you can use to organize your collection.

## Features

- CPU-only processing — works on machines without dedicated GPUs.
- Recursively scans folders of common image formats (JPEG, PNG, BMP, GIF, TIFF).
- Uses DBSCAN to automatically group similar faces and identify noise/outliers.
- Saves JSON metadata plus cropped face thumbnails for easy manual tagging.

## Getting started

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the CLI:

   ```bash
   python -m face_tagging.cli <input_dir> <output_dir>
   ```

   Example:

   ```bash
   python -m face_tagging.cli "D:/Photos" "D:/FaceClusters"
   ```

4. Inspect `clusters.json` inside the output directory. Each cluster lists the source image path,
   face location, and (if applicable) a relative path to the generated thumbnail.

### Adjusting clustering behaviour

- `--eps`: Controls how close two embeddings must be to belong to the same cluster. Lower values
  create more clusters; higher values merge similar faces.
- `--min-samples`: Minimum number of faces required to form a cluster. Increase this to reduce
  noise.
- `--detection-model`: Defaults to `hog` for CPU-only environments. The `cnn` option requires a
  GPU-enabled `dlib` build.

### Packaging for Windows

Use a packaging tool such as [PyInstaller](https://pyinstaller.org/en/stable/) to build a Windows
executable:

```bash
pyinstaller --onefile -n face-tagging-cli -p . face_tagging/cli.py
```

The resulting executable can be copied to a portable drive and run offline.

## Roadmap

- [ ] Optional GUI for browsing clusters and applying tags.
- [ ] Persist manual tags and enable search.
- [ ] Support incremental updates for new photos.
