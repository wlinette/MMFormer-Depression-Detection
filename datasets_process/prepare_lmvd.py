"""Prepare the Figshare LMVD features and the MMFformer holdout split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


POSITIVE = tuple(range(1, 602)) + tuple(range(1117, 1424))
NEGATIVE = tuple(range(602, 1117)) + tuple(range(1425, 1825))
SPLITS = ("train", "valid", "test")
LANDMARKS = [f"{axis}_{i}" for axis in ("x", "y") for i in range(68)]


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
    # Match the initial shuffle and the two class shuffles in the upstream script.
    ids = np.array(POSITIVE + NEGATIVE)
    shuffled = ids[np.random.RandomState(42).permutation(len(ids))]
    for label, members in (("depression", POSITIVE), ("normal", NEGATIVE)):
        group = shuffled[np.isin(shuffled, members)]
        group = group[np.random.RandomState(42).permutation(len(group))]
        train_end = len(group) * 7 // 10
        valid_end = train_end + len(group) // 10
        for split, split_ids in zip(
            SPLITS, (group[:train_end], group[train_end:valid_end], group[valid_end:])
        ):
            for sample in split_ids:
                yield int(sample), label, split


def visual_features(video):
    chunks = pd.read_csv(
        video,
        skipinitialspace=True,
        usecols=["frame", *LANDMARKS],
        chunksize=16384,
    )
    selected = [
        chunk.loc[(chunk["frame"] - 1) % 30 == 0, LANDMARKS].to_numpy(dtype=np.float64)
        for chunk in chunks
    ]
    features = np.concatenate(selected)
    if not len(features) or not np.isfinite(features).all():
        raise ValueError(f"Invalid or empty landmark sequence in {video}")
    # Same per-row standardization as sklearn.preprocessing.scale(axis=1).
    features -= features.mean(axis=1, keepdims=True)
    scale = features.std(axis=1, keepdims=True)
    scale[scale < 10 * np.finfo(scale.dtype).eps] = 1
    return (features / scale).astype(np.float32)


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
    features = visual_features(video)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            np.save(output, features, allow_pickle=False)
            output.close()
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
