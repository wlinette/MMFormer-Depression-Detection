"""Generate the private Kaggle notebook that runs the LMVD pipeline."""

import argparse
import base64
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_FILES = (
    "LICENSE",
    "datasets_process/__init__.py",
    "datasets_process/dvlog.py",
    "datasets_process/lmvd.py",
    "datasets_process/lmvd_prepared.py",
    "datasets_process/prepare_lmvd.py",
    "models/__init__.py",
    "models/base.py",
    "models/MultiModalDepDet.py",
    "models/Generate_Audio_Model.py",
    "models/Generate_Visual_Model.py",
    "models/transformer_timm.py",
    "models/mutualtransformer.py",
    "models/dfer/Temporal_Model.py",
    "models/dfer/VisualMAE/visual_models_vit.py",
    "models/dfer/VisualMAE/util/patch_embed.py",
    "train_eval_lmvd/__init__.py",
    "train_eval_lmvd/train_lmvd.py",
    "train_eval_lmvd/evaluate_lmvd.py",
    "train_eval_lmvd/kaggle_session.py",
    "train_eval_lmvd/kaggle_backup.py",
)


def code_cell(source, index):
    return {
        "cell_type": "code", "id": f"lmvd-{index}", "execution_count": None,
        "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True),
    }


def build(args):
    settings = {
        "mode": args.mode, "dataset": args.dataset, "backup": args.backup,
        "persistence": args.persistence, "previous_notebook": args.previous_notebook,
        "backup_input": args.backup_input,
        "expected_previous_epoch": args.expected_previous_epoch, "manifest_sha256": args.manifest_sha256,
        "zip_sha256": args.zip_sha256, "precision": args.precision,
        "allow_precision_change": args.allow_precision_change,
        "stop_after_epoch": args.stop_after_epoch, "session_hours": args.session_hours,
    }
    if not re.fullmatch(r"[0-9a-f]{64}", settings["manifest_sha256"]):
        raise ValueError("Introduce el SHA-256 del manifiesto LMVD en minúsculas.")
    if sum(bool(value) for value in (args.previous_notebook, args.backup_input, args.persistence == "dataset")) > 1:
        raise ValueError("Elige una sola fuente para recuperar el checkpoint.")
    if args.mode == "train" and args.persistence == "dataset" and not args.backup:
        raise ValueError("El modo dataset requiere --backup.")

    payload = io.BytesIO()
    with ZipFile(payload, "w", ZIP_DEFLATED) as archive:
        for name in PAYLOAD_FILES:
            archive.writestr(name, (ROOT / name).read_bytes())
    encoded = base64.b64encode(payload.getvalue()).decode("ascii")
    bootstrap = f'''import base64
import io
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

code = Path('/tmp/mmfformer_lmvd')
code.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(code)
os.chdir(code)
sys.path.insert(0, str(code))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'timm==0.4.5', 'einops==0.8.1'], check=True)
if settings['mode'] == 'train' and settings['persistence'] == 'dataset':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle==2.2.5', 'kagglesdk>=0.1.38,<0.2', 'six'], check=True)
'''
    notebook = {
        "cells": [
            code_cell(f"settings = {settings!r}\n", 1), code_cell(bootstrap, 2),
            code_cell("from train_eval_lmvd.kaggle_session import run_session\n\nrun_session(settings)\n", 3),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    datasets = [args.dataset]
    if args.backup_input:
        datasets.append(args.backup_input)
    metadata = {
        "id": args.kernel, "title": "MMFformer LMVD", "code_file": args.output.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": datasets,
        "kernel_sources": [args.previous_notebook] if args.previous_notebook else [],
        "competition_sources": [], "model_sources": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    args.output.with_name("kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel", required=True, metavar="OWNER/NOTEBOOK")
    parser.add_argument("--dataset", required=True, metavar="OWNER/DATASET/VERSION")
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--zip-sha256")
    parser.add_argument("--mode", choices=("train", "data-smoke"), default="train")
    parser.add_argument("--persistence", choices=("output", "dataset"), default="output")
    parser.add_argument("--backup", metavar="OWNER/DATASET")
    parser.add_argument("--backup-input", metavar="OWNER/DATASET/VERSION")
    parser.add_argument("--previous-notebook", metavar="OWNER/NOTEBOOK/VERSION")
    parser.add_argument("--expected-previous-epoch", type=int)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--allow-precision-change", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, default=225)
    parser.add_argument("--session-hours", type=float, default=1.0)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
