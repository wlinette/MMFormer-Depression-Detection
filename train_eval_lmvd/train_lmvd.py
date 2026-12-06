"""Train MMFformer on the fixed prepared LMVD split."""
import argparse
import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from torch.nn import functional as F

from datasets_process.lmvd_prepared import CLASSES, make_loader, read_manifest
TARGET = 225
ARCHITECTURE = "mmfformer-lt-dbc9c2cb3015561ee16bfb424fc6727caadfb74a"
HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "val_f1_macro", "learning_rate")
BACKUP_FILES = ("last.pt", "best_model.pt", "history.csv")


def forward_batch(model, batch, device, precision):
    features, labels, mask = [value.to(device) for value in batch]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        logits = model(features, mask).reshape(-1)
        loss = F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="sum")
    return loss, logits, labels


def train_epoch(model, loader, optimizer, device, precision, accumulation, epoch, smoke=False):
    model.train()
    total_loss, total_samples = 0.0, 0
    batches = iter(loader)
    batch_count = math.ceil(len(loader) / accumulation)
    for step in range(1, batch_count + 1):
        group = list(islice(batches, accumulation))
        sample_count = sum(len(batch[1]) for batch in group)
        optimizer.zero_grad(set_to_none=True)
        for batch in group:
            loss, _, _ = forward_batch(model, batch, device, precision)
            (loss / sample_count).backward()
            total_loss += loss.detach().item()
        if not math.isfinite(total_loss):
            raise FloatingPointError(f"Pérdida no finita en época {epoch}, lote {step}")
        optimizer.step()
        total_samples += sample_count
        if step in (1, batch_count) or step % 10 == 0:
            print(f"Época {epoch}, lote {step}/{batch_count}, train_loss={total_loss / total_samples:.6f}", flush=True)
        if smoke:
            break
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, device, precision):
    model.eval()
    total_loss, actual, predicted = 0.0, [], []
    for batch in loader:
        loss, logits, labels = forward_batch(model, batch, device, precision)
        total_loss += loss.item()
        actual.extend(labels.int().cpu().tolist())
        predicted.extend(logits.ge(0).int().cpu().tolist())
    if not math.isfinite(total_loss):
        raise FloatingPointError("Pérdida de evaluación no finita")
    return total_loss / len(actual), actual, predicted


def atomic_write(path, write):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_json(path, value):
    atomic_write(path, lambda stream: stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


def write_history(output, history):
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS)
    writer.writeheader()
    writer.writerows(history)
    atomic_write(output / "history.csv", lambda stream: stream.write(buffer.getvalue().encode()))


def save_checkpoint(path, payload):
    atomic_write(path, lambda stream: torch.save(payload, stream))


def recreate_best_alias(output):
    alias = output / "best.pt"
    canonical = output / "best_model.pt"
    if alias.exists() and alias.samefile(canonical):
        return
    temporary = output / ".best.alias"
    temporary.unlink(missing_ok=True)
    os.link(canonical, temporary)
    temporary.replace(alias)


def reconcile_checkpoints(output, state):
    pending = output / f".best-epoch-{state['best_epoch']}.pt"
    if pending.is_file():
        pending.replace(output / "best_model.pt")
    if not (output / "best_model.pt").is_file():
        raise FileNotFoundError("Falta best_model.pt de la misma copia que last.pt.")
    recreate_best_alias(output)
    write_history(output, state["history"])


def save_epoch(output, model, optimizer, config, history, best, improved):
    epoch = history[-1]["epoch"]
    model_state = model.state_dict()
    if improved:
        save_checkpoint(output / f".best-epoch-{epoch}.pt", {
            "model": model_state, "epoch": epoch, "config": config,
        })
    state = {
        "model": model_state, "optimizer": optimizer.state_dict(), "epoch": epoch,
        "config": config, "history": history, "best_epoch": best["epoch"],
    }
    save_checkpoint(output / "last.pt", state)
    reconcile_checkpoints(output, state)


def validate_resume(saved, active, allow_precision_change):
    changes = {key: (saved.get(key), active.get(key))
               for key in saved.keys() | active.keys() if saved.get(key) != active.get(key)}
    if allow_precision_change and changes.keys() == {"precision"}:
        print(f"Cambio de precisión autorizado: {changes['precision']}", flush=True)
    elif changes:
        raise ValueError(f"La configuración difiere de last.pt: {changes}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def verify_best(output, epoch, config):
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    if best["epoch"] != epoch:
        raise ValueError("best_model.pt y last.pt pertenecen a épocas distintas.")
    validate_resume(best["config"], config, allow_precision_change=True)
    return best


def test_metrics(model, root, records, config, device):
    loss, actual, predicted = evaluate(
        model, make_loader(root, records, "test", config["micro_batch_size"], config["seed"]),
        device, config["precision"],
    )
    if len(actual) != len(records["test"]):
        raise RuntimeError("Se evaluó un número incorrecto de muestras test.")
    return {
        "test_samples": len(actual), "test_loss": loss,
        "accuracy": accuracy_score(actual, predicted),
        "f1_macro": f1_score(actual, predicted, labels=[0, 1], average="macro", zero_division=0),
        "precision_macro": precision_score(actual, predicted, labels=[0, 1], average="macro", zero_division=0),
        "recall_macro": recall_score(actual, predicted, labels=[0, 1], average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "class_order": CLASSES, "matrix_axes": {"rows": "actual", "columns": "predicted"},
    }


def finish_test(output, model, root, records, epoch, config, device):
    metrics_path = output / "metrics.json"
    if metrics_path.is_file():
        return json.loads(metrics_path.read_text())
    best = verify_best(output, epoch, config)
    model.load_state_dict(best["model"])
    del best
    metrics = {
        "completed_epochs": config["epochs"], "best_epoch": epoch,
        "weights": str(output / "best_model.pt"), "weights_alias": str(output / "best.pt"),
        **test_metrics(model, root, records, config, device),
    }
    save_json(metrics_path, metrics)
    return metrics


def build_model(heads, device):
    from models.MultiModalDepDet import MultiModalDepDet

    return MultiModalDepDet(
        audio_input_size=128, video_input_size=136, mm_input_size=256,
        mm_output_sizes=[128, 129, 256, 273, 768], fusion="lt", num_heads=heads, pretrained=False,
    ).to(device)


def run(args):
    started = time.monotonic()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Activa GPU en la configuración del notebook de Kaggle.")
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        print(f"GPU={torch.cuda.get_device_name()} CUDA={torch.version.cuda} BF16 nativo={native_bf16}", flush=True)
    else:
        native_bf16 = False
    precision = ("bf16" if native_bf16 else "fp32") if args.precision == "auto" else args.precision
    if precision == "bf16" and not native_bf16:
        raise RuntimeError("BF16 nativo no está disponible. Usa FP32 en esta GPU.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, manifest_hash = read_manifest(args.data)
    if args.manifest_sha256 and manifest_hash != args.manifest_sha256:
        raise ValueError(f"SHA-256 del manifiesto inesperado: {manifest_hash}")
    config = dict(architecture=ARCHITECTURE, precision=precision, manifest_sha256=manifest_hash, **{
        name: getattr(args, name) for name in (
            "epochs", "batch_size", "micro_batch_size", "heads", "seed",
            "learning_rate", "weight_decay",
        )
    })
    print(f"Configuración: {config}", flush=True)

    last = output / "last.pt"
    if args.resume != last.is_file():
        raise ValueError("Para reanudar se requiere last.pt. Una corrida nueva requiere una carpeta sin checkpoints.")
    if not args.resume and any((output / name).exists() for name in (*BACKUP_FILES, "metrics.json")):
        raise ValueError("Hay archivos de otra corrida en el directorio de salida.")
    state = None
    saved_config = None
    history = []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        saved_config = state["config"]
        validate_resume(saved_config, config, args.allow_precision_change)
        history = state["history"]
        if not 1 <= state["epoch"] <= args.epochs or [row["epoch"] for row in history] != list(range(1, state["epoch"] + 1)):
            raise ValueError("Historial incompleto en last.pt.")
        expected_best = max(history, key=lambda row: (row["val_f1_macro"], -row["val_loss"]))
        if state["best_epoch"] != expected_best["epoch"]:
            raise ValueError("La mejor época guardada difiere del historial.")
        reconcile_checkpoints(output, state)
        verify_best(output, state["best_epoch"], config)
    first_epoch = len(history) + 1
    if first_epoch <= args.epochs and args.stop_after_epoch < first_epoch and not args.smoke_test:
        raise ValueError(f"El límite debe ser al menos {first_epoch}.")

    set_seed(args.seed)
    model = build_model(args.heads, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-8, weight_decay=args.weight_decay)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        del state
    if args.smoke_test:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        before = time.monotonic()
        train_loss = train_epoch(
            model, make_loader(args.data, records, "train", args.micro_batch_size, args.seed),
            optimizer, device, precision, 1, first_epoch, smoke=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.monotonic() - before
        before = time.monotonic()
        valid = make_loader(args.data, records, "valid", args.micro_batch_size, args.seed)
        val_loss, _, _ = evaluate(model, islice(valid, 1), device, precision)
        if device.type == "cuda":
            torch.cuda.synchronize()
        val_seconds = time.monotonic() - before
        report = {
            "device": str(device), "precision": precision, "train_loss": train_loss, "val_loss": val_loss,
            "train_microbatch_seconds": train_seconds, "val_microbatch_seconds": val_seconds,
            "estimated_compute_seconds_per_epoch": (
                train_seconds * math.ceil(len(records["train"]) / args.micro_batch_size)
                + val_seconds * math.ceil(len(records["valid"]) / args.micro_batch_size)
            ),
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
        }
        save_json(output / "smoke.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return

    backup = None
    if args.kaggle_backup:
        from .kaggle_backup import KaggleBackup
        backup = KaggleBackup(args.kaggle_backup)
        if args.resume:
            backup.publish(output, saved_config, len(history))
    best = max(history, key=lambda row: (row["val_f1_macro"], -row["val_loss"]), default=None)
    validation = make_loader(args.data, records, "valid", args.micro_batch_size, args.seed, args.workers)
    print(f"Primera época de esta sesión: {first_epoch}", flush=True)
    session_seconds = []
    for epoch in range(first_epoch, args.stop_after_epoch + 1):
        epoch_started = time.monotonic()
        remaining = args.session_seconds - (epoch_started - started)
        if session_seconds and remaining < max(session_seconds) * 1.20 + 300:
            print(f"Pausa antes de época {epoch}: margen de sesión insuficiente.", flush=True)
            break
        set_seed(args.seed + epoch)
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * (0.1 ** (int(epoch >= 100) + int(epoch >= 200)))
        train = make_loader(args.data, records, "train", args.micro_batch_size, args.seed + epoch, args.workers)
        train_loss = train_epoch(
            model, train, optimizer, device, precision, args.batch_size // args.micro_batch_size, epoch,
        )
        val_loss, actual, predicted = evaluate(model, validation, device, precision)
        val_f1 = f1_score(actual, predicted, labels=[0, 1], average="macro", zero_division=0)
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_f1_macro=val_f1,
                   learning_rate=optimizer.param_groups[0]["lr"])
        history.append(row)
        improved = best is None or (val_f1, -val_loss) > (best["val_f1_macro"], -best["val_loss"])
        if improved:
            best = row
        save_epoch(output, model, optimizer, config, history, best, improved)
        print(row, flush=True)
        if backup:
            backup.publish(output, config, epoch)
        session_seconds.append(time.monotonic() - epoch_started)
        print(f"Época {epoch} guardada en {session_seconds[-1]:.1f} s.", flush=True)
    if len(history) == args.epochs:
        metrics = finish_test(output, model, args.data, records, best["epoch"], config, device)
        if backup:
            backup.publish(output, config if session_seconds else saved_config, args.epochs)
        print(json.dumps(metrics, indent=2), flush=True)
    else:
        print(f"Pausa con {len(history)}/{args.epochs} épocas completas.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-scratch", action="store_true", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-sha256", help="Huella esperada del CSV de particiones")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--amp", action="store_const", const="bf16", dest="precision", help="Alias de --precision bf16")
    parser.add_argument("--allow-precision-change", action="store_true")
    parser.add_argument("--epochs", type=int, default=TARGET)
    parser.add_argument("--stop-after-epoch", type=int, help="Última época de esta sesión. Por defecto, --epochs.")
    parser.add_argument("--session-seconds", type=int, default=36000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--kaggle-backup", metavar="OWNER/DATASET")
    args = parser.parse_args()
    if args.stop_after_epoch is None:
        args.stop_after_epoch = args.epochs
    if not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error("--stop-after-epoch debe estar entre 1 y --epochs.")
    if args.heads < 1 or 128 % args.heads:
        parser.error("--heads debe ser divisor positivo de 128.")
    if args.micro_batch_size < 1 or args.batch_size < 1 or args.batch_size % args.micro_batch_size:
        parser.error("--batch-size debe ser un múltiplo positivo de --micro-batch-size.")
    if args.session_seconds < 1:
        parser.error("--session-seconds debe ser positivo.")
    if args.workers < 0:
        parser.error("--workers no puede ser negativo.")
    if args.smoke_test and (args.resume or args.kaggle_backup):
        parser.error("La prueba rápida utiliza una carpeta independiente y no restaura ni sube pesos.")
    return args


if __name__ == "__main__":
    run(parse_args())
