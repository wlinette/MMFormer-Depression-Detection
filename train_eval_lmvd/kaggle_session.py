"""Run one MMFformer training session inside a private Kaggle notebook."""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from datasets_process.lmvd_prepared import read_manifest, sha256

from .train_lmvd import BACKUP_FILES, TARGET


def mounted_file(inputs, reference, pattern):
    slug = reference.split("/")[1]
    matches = [path for path in inputs.rglob(pattern) if slug in path.parts]
    if len(matches) != 1:
        raise ValueError(f"Se esperaba un archivo {pattern} de {reference} en las entradas de Kaggle.")
    return matches[0]


def restore_output(source, output, manifest_hash, receipt=None):
    checkpoint = torch.load(source / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["config"]["manifest_sha256"] != manifest_hash:
        raise ValueError("La salida previa usa otro manifiesto LMVD.")
    snapshot = {key: checkpoint[key] for key in ("epoch", "config")}
    del checkpoint
    files = BACKUP_FILES + (("metrics.json",) if (source / "metrics.json").is_file() else ())
    if receipt is not None:
        if receipt["epoch"] != snapshot["epoch"] or receipt["config"] != snapshot["config"]:
            raise ValueError("El comprobante corresponde a otro checkpoint.")
        if set(receipt["files"]) != set(files):
            raise ValueError("El respaldo montado tiene un inventario inesperado.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        for name in files:
            target = stage / name
            shutil.copyfile(source / name, target)
            if receipt is not None:
                expected = receipt["files"][name]
                if target.stat().st_size != expected["bytes"] or sha256(target) != expected["sha256"]:
                    raise ValueError(f"El archivo {name} no coincide con el comprobante SHA-256.")
        for name in [*sorted(set(files) - {"last.pt"}), "last.pt"]:
            (stage / name).replace(output / name)
    return snapshot


def prepared_root(inputs, dataset, scratch, expected_zip_sha256):
    archives = [path for path in inputs.rglob("lmvd_prepared.zip") if dataset.split("/")[1] in path.parts]
    if len(archives) > 1:
        raise ValueError("Se esperaba un solo ZIP de LMVD entre las entradas de Kaggle.")
    if not archives:
        return mounted_file(inputs, dataset, "lmvd/lmvd_labels.csv").parent.parent
    archive = archives[0]
    if expected_zip_sha256 and sha256(archive) != expected_zip_sha256:
        raise ValueError("El SHA-256 del ZIP de LMVD no coincide con el esperado.")
    with ZipFile(archive) as compressed:
        compressed.extractall(scratch)
    manifests = list(scratch.rglob("lmvd/lmvd_labels.csv"))
    if len(manifests) != 1:
        raise ValueError("Se esperaba un solo manifiesto LMVD dentro del ZIP.")
    return manifests[0].parent.parent


def run_session(settings, inputs=Path("/kaggle/input"), work=Path("/kaggle/working")):
    started = time.monotonic()
    output = work / "lmvd_run"
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="lmvd-kaggle-") as temporary:
        stage = Path(temporary)
        data = prepared_root(inputs, settings["dataset"], stage, settings["zip_sha256"])
        _, manifest_hash = read_manifest(data)
        if manifest_hash != settings["manifest_sha256"]:
            raise ValueError(f"SHA-256 del manifiesto inesperado: {manifest_hash}")
        snapshot = None
        previous = settings["previous_notebook"]
        backup = settings["backup"]
        backup_input = settings["backup_input"]
        flags = []
        if settings["mode"] == "train":
            if backup and settings["persistence"] == "dataset":
                from kaggle_secrets import UserSecretsClient

                from .kaggle_backup import KaggleBackup

                os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
                storage = KaggleBackup(backup)
                storage.initialize(output)
                if not (output / "last.pt").is_file():
                    snapshot = storage.restore(output)
                flags.extend(("--kaggle-backup", backup))
            elif backup_input and not (output / "last.pt").is_file():
                path = mounted_file(inputs, backup_input, "snapshot.json")
                receipt = json.loads(path.read_text())
                if receipt["backup_ref"] != backup_input.rsplit("/", maxsplit=1)[0] or receipt["epoch"] < 1:
                    raise ValueError("La entrada montada corresponde a otro respaldo.")
                snapshot = restore_output(path.parent, output, manifest_hash, receipt)
            elif previous and not (output / "last.pt").is_file():
                source = mounted_file(inputs, previous, "lmvd_run/last.pt").parent
                snapshot = restore_output(source, output, manifest_hash)
            if (output / "last.pt").is_file():
                flags.append("--resume")
                if snapshot is None:
                    saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True, mmap=True)
                    snapshot = {key: saved[key] for key in ("epoch", "config")}
                    del saved
            expected = settings["expected_previous_epoch"]
            if expected is not None and (snapshot is None or snapshot["epoch"] != expected):
                raise ValueError(f"No se restauró la época esperada ({expected}).")
        precision = settings["precision"]
        if settings["allow_precision_change"]:
            flags.append("--allow-precision-change")
        elif snapshot is not None and precision == "auto":
            precision = snapshot["config"]["precision"]
        command = [
            sys.executable, "-u", "-m", "train_eval_lmvd.train_lmvd", "--from-scratch",
            "--data", str(data), "--manifest-sha256", manifest_hash,
            "--device", "cuda", "--precision", precision,
        ]
        smoke = stage / "smoke"
        subprocess.run([*command, "--smoke-test", "--output", str(smoke)], check=True)
        shutil.copyfile(smoke / "smoke.json", work / "cuda_probe.json")
        if settings["mode"] == "train":
            remaining = math.floor(settings["session_hours"] * 3600 - (time.monotonic() - started))
            if remaining < 300:
                raise RuntimeError("Presupuesto de sesión agotado antes de comenzar.")
            estimate = json.loads((smoke / "smoke.json").read_text())["estimated_compute_seconds_per_epoch"]
            print(f"Cota orientativa de épocas por cómputo: {int(remaining / estimate)}.", flush=True)
            subprocess.run([
                *command, *flags, "--output", str(output), "--epochs", str(TARGET),
                "--stop-after-epoch", str(settings["stop_after_epoch"]),
                "--session-seconds", str(remaining), "--workers", "2",
            ], check=True)
