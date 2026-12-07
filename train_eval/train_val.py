#-*- coding: utf-8 -*-
"""
@author: Md Rezwanul Haque
"""
#----------------------------------------------------------------
# imports
#----------------------------------------------------------------
import math
from collections.abc import Sized
from contextlib import nullcontext
from itertools import count, islice

import torch
from tqdm import tqdm

from .utils import ShapeAdapter

adapter = ShapeAdapter()


def _forward_batch(net, batch, loss_fn, device, cross_infer, precision):
    x, y, mask = batch
    if cross_infer:
        x = adapter(x)
    x, y, mask = x.to(device), y.to(device).unsqueeze(1), mask.to(device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        logits = net(x, mask)
        loss = loss_fn(logits, y.to(torch.float32), net)
    return loss, logits, y


def train_epoch(
    net, train_loader, loss_fn, optimizer, lr_scheduler, device,
    current_epoch, total_epochs, tqdm_able, cross_infer=False, *,
    accumulation_steps=1, loss_reduction="mean", precision="fp32", max_steps=None,
):
    """Train for one epoch, optionally accumulating gradients across batches.

    ``loss_reduction`` describes how ``loss_fn`` reduces one batch. Each
    optimizer update averages gradients over all examples in its group.
    ``max_steps`` limits optimizer updates, including in smoke tests.
    """
    if accumulation_steps < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("accumulation_steps and max_steps must be positive")
    if loss_reduction not in {"mean", "sum"}:
        raise ValueError("loss_reduction must be 'mean' or 'sum'")
    net.train()
    sample_count = 0
    running_loss = 0.0
    correct_count = 0
    batches = iter(train_loader)
    total_steps = math.ceil(len(train_loader) / accumulation_steps) if isinstance(train_loader, Sized) else None
    if max_steps is not None:
        total_steps = min(max_steps, total_steps) if total_steps is not None else max_steps

    with tqdm(
        total=total_steps, desc=f"Training epoch {current_epoch}/{total_epochs}",
        leave=False, unit="step", disable=tqdm_able,
    ) as pbar:
        for step in count(1):
            group = list(islice(batches, accumulation_steps))
            if not group:
                break
            group_size = sum(len(batch[1]) for batch in group)
            optimizer.zero_grad()
            for batch in group:
                loss, logits, labels = _forward_batch(net, batch, loss_fn, device, cross_infer, precision)
                batch_size = len(labels)
                if loss_reduction == "sum":
                    (loss / group_size).backward()
                    running_loss += loss.item()
                else:
                    (loss * (batch_size / group_size)).backward()
                    running_loss += loss.item() * batch_size
                predicted = (logits.detach().reshape_as(labels) > 0).int()
                correct_count += (predicted == labels).sum().item()
            if not math.isfinite(running_loss):
                raise FloatingPointError(f"Non-finite loss in epoch {current_epoch}, step {step}")
            optimizer.step()
            sample_count += group_size
            pbar.set_postfix(loss=running_loss / sample_count, acc=correct_count / sample_count,
                             lr=optimizer.param_groups[0]["lr"], refresh=False)
            pbar.update()
            if step == max_steps:
                break

    if not sample_count:
        raise ValueError("The training loader contains no samples")
    optimizer.zero_grad()
    epoch_loss = running_loss / sample_count
    if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        lr_scheduler.step(epoch_loss)
    elif lr_scheduler is not None:
        lr_scheduler.step()
    return {"loss": epoch_loss, "acc": correct_count / sample_count}


def iter_eval_batches(net, loader, loss_fn, device, *, cross_infer=False, precision="fp32"):
    """Yield loss, logits and labels so callers can choose their own metrics."""
    net.eval()
    for batch in loader:
        with torch.no_grad():
            result = _forward_batch(net, batch, loss_fn, device, cross_infer, precision)
        yield result


def val(
    net, val_loader, loss_fn, device, tqdm_able, msg='additional metrics', cross_infer=False
):
    """Test the model on the validation / test set and calculate additional metrics.
    """
    sample_count = 0
    running_loss = 0.0
    TP, FP, TN, FN = 0, 0, 0, 0
    true_labels = []
    predicted_labels = []

    batches = iter_eval_batches(net, val_loader, loss_fn, device, cross_infer=cross_infer)
    total_batches = len(val_loader) if isinstance(val_loader, Sized) else None
    with tqdm(batches, total=total_batches, desc="Validating", leave=False, unit="batch", disable=tqdm_able) as pbar:
        for loss, y_pred, y in pbar:
            sample_count += len(y)
            running_loss += loss.item() * len(y)

            pred = (y_pred > 0.).int()
            TP += torch.sum((pred == 1) & (y == 1)).item()
            FP += torch.sum((pred == 1) & (y == 0)).item()
            TN += torch.sum((pred == 0) & (y == 0)).item()
            FN += torch.sum((pred == 0) & (y == 1)).item()

            true_labels.extend(y.cpu().numpy().flatten().tolist())
            predicted_labels.extend(pred.cpu().numpy().flatten().tolist())

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
            pbar.set_postfix(loss=running_loss / sample_count, acc=(TP + TN) / sample_count,
                             precision=precision, recall=recall, f1=f1_score)

    l = running_loss / sample_count
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )
    accuracy = (
        (TP + TN) / sample_count
        if sample_count > 0 else 0.0
    )

    num_samples = len(true_labels)
    if num_samples == 0:
        return {
            "loss": l, "acc": accuracy,
            "precision": precision, "recall": recall, "f1": f1_score,
            "weighted_accuracy": 0.0, "unweighted_accuracy": 0.0,
            "weighted_precision": 0.0, "unweighted_precision": 0.0,
            "weighted_recall": 0.0, "unweighted_recall": 0.0,
            "weighted_f1": 0.0, "unweighted_f1": 0.0,
        }

    ##================================================================================
    # After collecting true_labels and predicted_labels
    class_labels = sorted(list(set(true_labels)))
    class_counts = {label: true_labels.count(label) for label in class_labels}
    class_tp = {label: 0 for label in class_labels}
    class_fp = {label: 0 for label in class_labels}
    class_fn = {label: 0 for label in class_labels}
    class_tn = {label: 0 for label in class_labels}

    # Calculate TP, FP, FN for both classes
    for true, pred in zip(true_labels, predicted_labels):
        if true == 1 and pred == 1:
            class_tp[1] += 1
        elif true == 0 and pred == 1:
            class_fp[1] += 1
        elif true == 1 and pred == 0:
            class_fn[1] += 1
        elif true == 0 and pred == 0:
            class_tp[0] += 1
        elif true == 1 and pred == 0:
            class_fp[0] += 1
        elif true == 0 and pred == 1:
            class_fn[0] += 1
        elif true == 0 and pred == 0:
            class_tn[0] += 1

    # Class-specific metrics
    class_precision = {
        label: class_tp[label] / (class_tp[label] + class_fp[label]) 
        if (class_tp[label] + class_fp[label]) > 0 else 0.0
        for label in class_labels
    }
    class_recall = {
        label: class_tp[label] / (class_tp[label] + class_fn[label]) 
        if (class_tp[label] + class_fn[label]) > 0 else 0.0
        for label in class_labels
    }
    class_f1 = {
        label: 2 * (class_precision[label] * class_recall[label]) / (class_precision[label] + class_recall[label])
        if (class_precision[label] + class_recall[label]) > 0 else 0.0
        for label in class_labels
    }
    class_accuracy = {
        label: (class_tp[label] + class_tn[label]) / class_counts[label] 
        if class_counts[label] > 0 else 0.0
        for label in class_labels
    }

    # Weighted and unweighted metrics
    weighted_accuracy = sum(class_accuracy[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_precision = sum(class_precision[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_recall = sum(class_recall[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_f1 = sum(class_f1[label] * class_counts[label] for label in class_labels) / num_samples

    unweighted_accuracy = sum(class_accuracy.values()) / len(class_labels)
    unweighted_precision = sum(class_precision.values()) / len(class_labels)
    unweighted_recall = sum(class_recall.values()) / len(class_labels)
    unweighted_f1 = sum(class_f1.values()) / len(class_labels)

    return {
        "loss": l, "acc": accuracy,
        "precision": precision, "recall": recall, "f1": f1_score,
        "weighted_accuracy": weighted_accuracy,
        "unweighted_accuracy": unweighted_accuracy,
        "weighted_precision": weighted_precision,
        "unweighted_precision": unweighted_precision,
        "weighted_recall": weighted_recall,
        "unweighted_recall": unweighted_recall,
        "weighted_f1": weighted_f1,
        "unweighted_f1": unweighted_f1,
    }
