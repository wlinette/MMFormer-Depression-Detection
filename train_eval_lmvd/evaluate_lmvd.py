"""Evaluate a trained MMFformer checkpoint on the fixed LMVD test split."""

import argparse
import csv
import json
from pathlib import Path

import torch

from datasets_process.lmvd_prepared import read_manifest, sha256

from .train_lmvd import ARCHITECTURE, build_model, save_json, set_seed, test_metrics


def evaluate_checkpoint(data, weights, device, batch_size=None, history_path=None, expected_sha256=None):
    records, manifest_hash = read_manifest(data)
    weight_hash = sha256(weights)
    if expected_sha256 and weight_hash != expected_sha256:
        raise ValueError(f"SHA-256 del checkpoint inesperado: {weight_hash}")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["config"].copy()
    if config["architecture"] != ARCHITECTURE or config["manifest_sha256"] != manifest_hash:
        raise ValueError("El checkpoint corresponde a otra arquitectura o a otro manifiesto LMVD.")
    epoch = checkpoint["epoch"]
    metrics = {
        "best_epoch": epoch, "weights": str(weights), "weights_sha256": weight_hash,
        "manifest_sha256": manifest_hash,
    }
    if history_path is not None:
        with history_path.open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        if not history or [int(row["epoch"]) for row in history] != list(range(1, len(history) + 1)):
            raise ValueError("El historial de entrenamiento está vacío o incompleto.")
        best = max(history, key=lambda row: (float(row["val_f1_macro"]), -float(row["val_loss"])))
        if int(best["epoch"]) != epoch:
            raise ValueError("El checkpoint no coincide con la mejor época del historial.")
        metrics.update(completed_epochs=len(history), validation_f1_macro=float(best["val_f1_macro"]))
    config["micro_batch_size"] = batch_size or config["micro_batch_size"]
    if config["precision"] == "bf16" and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        config["precision"] = "fp32"
    set_seed(config["seed"])
    model = build_model(config["heads"], device)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    metrics["precision"] = config["precision"]
    metrics.update(test_metrics(model, data, records, config, device))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Historial de la corrida para verificar la selección")
    parser.add_argument("--weights-sha256", help="Huella esperada del checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Ruta del JSON de métricas")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size debe ser positivo.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no está disponible.")
    metrics = evaluate_checkpoint(
        args.data, args.weights, torch.device(args.device), args.batch_size, args.history, args.weights_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
