import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from datasets_process.lmvd_extract_npy import extract_features_single
from datasets_process.lmvd_prepared import SPLITS, PreparedLMVD, collate, read_manifest
from datasets_process.prepare_lmvd import LANDMARKS, assign_splits, prepare_pair
from train_eval_lmvd import evaluate_lmvd, train_local


class PipelineTests(unittest.TestCase):
    def test_manifest_is_disjoint_and_matches_lmvd(self):
        rows = list(assign_splits())
        self.assertEqual(len({index for index, _, _ in rows}), 1823)
        self.assertNotIn(1424, {index for index, _, _ in rows})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lmvd").mkdir()
            manifest = root / "lmvd/lmvd_labels.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["index", "label", "fold", "audio", "visual"])
                for index, label, fold in rows:
                    writer.writerow([index, label, fold, f"Audio_feature/{index}.npy", f"lmvd/visual/{index}_visual.npy"])
            records, digest = read_manifest(root)
            self.assertEqual(len(digest), 64)
            self.assertEqual({split: (len(group), sum(row[1] for row in group)) for split, group in records.items()}, SPLITS)
            with manifest.open("a") as stream:
                stream.write(f"{rows[0][0]},depression,train,unused.npy,unused.npy\n")
            with self.assertRaisesRegex(ValueError, "ID repetido"):
                read_manifest(root)

    def test_prepare_pair_and_collate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio, video, target = (root / name for name in ("audio.npy", "video.csv", "visual.npy"))
            np.save(audio, np.zeros((3, 128), dtype=np.float32))
            values = np.arange(136, dtype=np.float64)
            pd.DataFrame([
                [1, *values], [2, *(-values)], [31, *np.ones(136)], [61, *values[::-1]],
            ], columns=["frame", *LANDMARKS]).to_csv(video, index=False)
            prepare_pair(audio, video, target)
            modified = target.stat().st_mtime_ns
            prepare_pair(audio, video, target)
            self.assertEqual(target.stat().st_mtime_ns, modified)
            processed = np.load(target)
            original_output = root / "original.npy"
            with redirect_stdout(io.StringIO()):
                extract_features_single(video, original_output)
            original = np.load(original_output)
            self.assertEqual(original.dtype, np.float64)
            self.assertEqual(processed.dtype, np.float32)
            np.testing.assert_array_equal(processed, original.astype(np.float32))
            np.testing.assert_allclose(processed[0], (values - values.mean()) / values.std(), atol=1e-7)
            np.testing.assert_array_equal(processed[1], 0)
            np.testing.assert_allclose(processed[2], processed[0][::-1])
            dataset = PreparedLMVD(root, [("1", 1, audio.name, target.name)])
            sample, label = dataset[0]
            x, y, mask = collate([(sample, label), (sample[:2], 0)])
            self.assertEqual(tuple(x.shape), (2, 3, 264))
            self.assertEqual(y.tolist(), [1, 0])
            self.assertEqual(mask.tolist(), [[True, True, True], [True, True, False]])

    def test_accumulation_averages_the_actual_number_of_samples(self):
        class SmallModel(torch.nn.Linear):
            def forward(self, features, mask):
                return super().forward(features * mask)

        model = SmallModel(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.1)
        reference = copy.deepcopy(model)
        features = torch.arange(5, dtype=torch.float32).unsqueeze(1)
        labels = torch.tensor([0., 1., 0., 1., 0.])
        mask = torch.ones_like(features, dtype=torch.bool)
        batches = list(zip(features.split(2), labels.split(2), mask.split(2)))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        expected_loss = 0.0
        for inputs, targets, valid in zip(features.split(4), labels.split(4), mask.split(4)):
            reference_optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                reference(inputs, valid).squeeze(1), targets,
            )
            loss.backward()
            reference_optimizer.step()
            expected_loss += loss.item() * len(targets)
        actual_loss = train_local.train_epoch(model, batches, optimizer, torch.device("cpu"), "fp32", 2, 1)
        torch.testing.assert_close(model.weight, reference.weight)
        self.assertAlmostEqual(actual_loss, expected_loss / len(labels), places=6)

    def test_pause_resume_and_evaluate(self):
        class SmallModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(264, 1)

            def forward(self, features, mask):
                return self.classifier((features * mask.unsqueeze(-1)).sum(dim=1))

        def build_model(heads, device):
            return SmallModel().to(device)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            records = {}
            for index, split in enumerate(SPLITS):
                records[split] = []
                for label in (0, 1):
                    sample = f"{split}-{label}"
                    audio, video = f"{sample}-audio.npy", f"{sample}-visual.npy"
                    np.save(root / audio, np.full((2, 128), index, dtype=np.float32))
                    np.save(root / video, np.full((3, 136), label, dtype=np.float32))
                    records[split].append((sample, label, audio, video))
            command = [
                "--data", str(root), "--output", str(run), "--device", "cpu",
                "--epochs", "2", "--batch-size", "2", "--micro-batch-size", "1",
                "--manifest-sha256", "fixture",
            ]
            manifest = (records, "fixture")
            with (
                patch.object(train_local, "read_manifest", return_value=manifest),
                patch.object(train_local, "build_model", side_effect=build_model),
                patch.object(evaluate_lmvd, "read_manifest", return_value=manifest),
                patch.object(evaluate_lmvd, "build_model", side_effect=build_model),
            ):
                train_local.run(train_local.parse_args([*command, "--stop-after-epoch", "1"]))
                self.assertTrue((run / "last.pt").is_file())
                self.assertFalse((run / "metrics.json").exists())
                train_local.run(train_local.parse_args([*command, "--resume"]))
                weights = run / "best_model.pt"
                self.assertTrue(weights.samefile(run / "best.pt"))
                metrics = evaluate_lmvd.evaluate_checkpoint(root, weights, torch.device("cpu"), history_path=run / "history.csv")
                final = json.loads((run / "metrics.json").read_text())
                for key in ("accuracy", "f1_macro", "confusion_matrix", "test_loss", "best_epoch", "completed_epochs"):
                    self.assertEqual(metrics[key], final[key])
                self.assertEqual(metrics["test_samples"], 2)

    def test_local_device_selection(self):
        args = train_local.parse_args(["--data", "dataset", "--output", "runs/lmvd"])
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.stop_after_epoch, args.epochs)
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch.backends.mps, "is_available", return_value=False) as mps,
        ):
            self.assertEqual(train_local.select_device(args.device).type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA no está disponible"):
                train_local.select_device("cuda")
            mps.return_value = True
            self.assertEqual(train_local.select_device(args.device).type, "mps")
            self.assertEqual(train_local.select_device("cpu").type, "cpu")


if __name__ == "__main__":
    unittest.main()
