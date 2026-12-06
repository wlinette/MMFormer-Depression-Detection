"""Read LMVD manifests and batch aligned audio and visual features."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .lmvd_prepare_labels import NEGATIVE, POSITIVE


CLASSES = ["normal", "depression"]
SPLITS = {"train": (1275, 635), "valid": (181, 90), "test": (367, 183)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(root):
    path = root / "lmvd/lmvd_labels.csv"
    records = {split: [] for split in SPLITS}
    seen = set()
    positive_ids = set(POSITIVE)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or ())
        id_key = next((key for key in ("id", "sample_id", "index", "sample", "video_id") if key in headers), None)
        split_key = next((key for key in ("split", "fold", "partition", "subset") if key in headers), None)
        label_key = next((key for key in ("label", "target", "depression") if key in headers), None)
        if not (id_key and split_key and label_key and {"audio", "visual"} <= headers):
            raise ValueError(f"Columnas inesperadas en {path}: {reader.fieldnames}")
        for row in reader:
            sample = str(row[id_key]).strip()
            sample_id = int(sample)
            if sample_id in seen:
                raise ValueError(f"ID repetido: {sample}")
            seen.add(sample_id)
            raw_label = row[label_key].strip().lower()
            label = CLASSES.index(raw_label) if raw_label in CLASSES else int(raw_label)
            split = row[split_key].strip().lower()
            if split not in records:
                raise ValueError(f"Partición inesperada para {sample}: {split}")
            records[split].append((sample, label, row["audio"], row["visual"]))
    if seen != set(POSITIVE + NEGATIVE):
        raise ValueError("Los identificadores del manifiesto no coinciden con LMVD.")
    for split, samples in records.items():
        counts = Counter(label for _, label, _, _ in samples)
        total, positive = SPLITS[split]
        if counts != {0: total - positive, 1: positive}:
            raise ValueError(f"Conteos incorrectos en {split}: {counts}")
        for sample, label, _, _ in samples:
            if label != int(int(sample) in positive_ids):
                raise ValueError(f"Etiqueta inesperada para {sample}")
    return records, sha256(path)


class PreparedLMVD(Dataset):
    def __init__(self, root, records):
        self.root = root.resolve()
        self.records = records

    def __len__(self):
        return len(self.records)

    def load_feature(self, relative, folder, dimensions):
        path = Path(relative.strip().replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or path.suffix != ".npy":
            raise ValueError(f"Ruta no admitida en el manifiesto: {relative}")
        candidate = self.root / path
        if not candidate.is_file():
            # The source manifest can include the original dataset root prefix.
            candidate = self.root / folder / path.name
        if not candidate.resolve().is_relative_to(self.root):
            raise ValueError(f"Ruta fuera del directorio de datos: {relative}")
        data = np.load(candidate, allow_pickle=False)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != dimensions:
            raise ValueError(f"Forma incorrecta en {candidate}: {data.shape}")
        return data

    def __getitem__(self, index):
        sample, label, audio_path, visual_path = self.records[index]
        visual = self.load_feature(visual_path, "lmvd/visual", 136)
        audio = self.load_feature(audio_path, "Audio_feature", 128)
        length = min(len(visual), len(audio))
        feature = np.concatenate((visual[:length], audio[:length]), axis=1, dtype=np.float32)
        if not np.isfinite(feature).all():
            raise ValueError(f"Valores no finitos en {sample}")
        return torch.from_numpy(feature), label


def collate(samples):
    sequences, labels = zip(*samples)
    features = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    mask = torch.arange(features.shape[1])[None, :] < lengths[:, None]
    return features, torch.tensor(labels, dtype=torch.float32), mask


def make_loader(root, records, split, batch_size, seed, workers=0):
    return DataLoader(
        PreparedLMVD(root, records[split]), batch_size=batch_size, shuffle=split == "train",
        collate_fn=collate, generator=torch.Generator().manual_seed(seed), num_workers=workers,
    )
