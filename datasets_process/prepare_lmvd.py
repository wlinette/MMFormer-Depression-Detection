"""Prepare the Figshare LMVD features and the MMFformer holdout split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import tempfile

import numpy as np


if __package__:
    from .lmvd_extract_npy import LANDMARKS, extract_features_single
    from .lmvd_prepare_labels import NEGATIVE, POSITIVE, build_lmvd_labels
else:
    from lmvd_extract_npy import LANDMARKS, extract_features_single
    from lmvd_prepare_labels import NEGATIVE, POSITIVE, build_lmvd_labels


SPLITS = ("train", "valid", "test")

def index_files(folder, suffix):
    paths = {}
    for path in folder.glob(f"*{suffix}"):
        sample = int(path.stem)
        if sample in paths:
            raise ValueError(f"Duplicate numeric ID {sample} in {folder}")
        paths[sample] = path
    expected = set(POSITIVE + NEGATIVE)
    if paths.keys() != expected:
        raise ValueError(
            f"{folder}: missing {sorted(expected - paths.keys())}, "
            f"unexpected {sorted(paths.keys() - expected)}"
        )
    return paths


def assign_splits():
    for sample, label, split in build_lmvd_labels().itertuples(index=False, name=None):
        yield int(sample), label, split


def validate_array(path, width):
    array = np.load(path, allow_pickle=False)
    if (
        array.ndim != 2 or not len(array) or array.shape[1] != width
        or array.dtype != np.float32 or not np.isfinite(array).all()
    ):
        raise ValueError(f"Expected a nonempty float32 [T, {width}] array in {path}")


def prepare_pair(audio, video, target):
    validate_array(audio, 128)
    if target.exists() and target.stat().st_mtime_ns >= video.stat().st_mtime_ns:
        validate_array(target, len(LANDMARKS))
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            extract_features_single(video, output, chunksize=16384, dtype=np.float32)
            output.close()
            validate_array(temporary, len(LANDMARKS))
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    root = args.data
    audio = index_files(root / "Audio_feature", ".npy")
    video = index_files(root / "Video_feature", ".csv")
    prepared = root / "lmvd"
    (prepared / "visual").mkdir(parents=True, exist_ok=True)
    rows = []
    for sample, label, split in assign_splits():
        rows.append(
            {
                "index": audio[sample].stem,
                "label": label,
                "fold": split,
                "audio": audio[sample].relative_to(root).as_posix(),
                "video": video[sample].relative_to(root).as_posix(),
                "visual": f"lmvd/visual/{audio[sample].stem}_visual.npy",
            }
        )

    def process(row):
        prepare_pair(root / row["audio"], root / row["video"], root / row["visual"])

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, _ in enumerate(executor.map(process, rows), 1):
            if index % 100 == 0 or index == len(rows):
                print(f"{index}/{len(rows)} samples prepared", flush=True)

    manifest = prepared / "lmvd_labels.csv"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=prepared, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            output.close()
            os.replace(temporary, manifest)
        finally:
            temporary.unlink(missing_ok=True)

    counts = Counter((row["fold"], row["label"]) for row in rows)
    for split in SPLITS:
        print(f"{split}: {counts[split, 'depression']} depression, {counts[split, 'normal']} normal")
    print(manifest)


if __name__ == "__main__":
    main()
