import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from datasets_process.lmvd_prepared import SPLITS, PreparedLMVD, collate, read_manifest, sha256
from datasets_process.prepare_lmvd import LANDMARKS, assign_splits, prepare_pair
from train_eval_lmvd import evaluate_lmvd, train_lmvd
from train_eval_lmvd.kaggle_session import restore_output
from train_eval_lmvd.make_notebook import build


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
            np.testing.assert_allclose(processed[0], (values - values.mean()) / values.std(), atol=1e-7)
            np.testing.assert_array_equal(processed[1], 0)
            np.testing.assert_allclose(processed[2], processed[0][::-1])
            dataset = PreparedLMVD(root, [("1", 1, audio.name, target.name)])
            sample, label = dataset[0]
            x, y, mask = collate([(sample, label), (sample[:2], 0)])
            self.assertEqual(tuple(x.shape), (2, 3, 264))
            self.assertEqual(y.tolist(), [1, 0])
            self.assertEqual(mask.tolist(), [[True, True, True], [True, True, False]])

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
            args = SimpleNamespace(
                data=root, output=run, device="cpu", precision="fp32", epochs=2,
                stop_after_epoch=1, session_seconds=3600, batch_size=2, micro_batch_size=1,
                heads=4, seed=2025, learning_rate=1e-5, weight_decay=0.1,
                workers=0, resume=False, smoke_test=False, kaggle_backup=None,
                manifest_sha256="fixture", allow_precision_change=False,
            )
            manifest = (records, "fixture")
            with (
                patch.object(train_lmvd, "read_manifest", return_value=manifest),
                patch.object(train_lmvd, "build_model", side_effect=build_model),
                patch.object(evaluate_lmvd, "read_manifest", return_value=manifest),
                patch.object(evaluate_lmvd, "build_model", side_effect=build_model),
            ):
                train_lmvd.run(args)
                self.assertTrue((run / "last.pt").is_file())
                self.assertFalse((run / "metrics.json").exists())
                saved = torch.load(run / "last.pt", weights_only=True)
                receipt = {
                    "epoch": 1, "config": saved["config"], "files": {
                        name: {"bytes": (run / name).stat().st_size, "sha256": sha256(run / name)}
                        for name in train_lmvd.BACKUP_FILES
                    },
                }
                restored = root / "restored"
                snapshot = restore_output(run, restored, "fixture", receipt)
                self.assertEqual(snapshot["epoch"], 1)
                self.assertEqual(sha256(restored / "last.pt"), receipt["files"]["last.pt"]["sha256"])
                run = args.output = restored
                args.resume, args.stop_after_epoch = True, 2
                train_lmvd.run(args)
                weights = run / "best_model.pt"
                self.assertTrue(weights.samefile(run / "best.pt"))
                metrics = evaluate_lmvd.evaluate_checkpoint(root, weights, torch.device("cpu"), history_path=run / "history.csv")
                final = json.loads((run / "metrics.json").read_text())
                for key in ("accuracy", "f1_macro", "confusion_matrix", "test_loss", "best_epoch", "completed_epochs"):
                    self.assertEqual(metrics[key], final[key])
                self.assertEqual(metrics["test_samples"], 2)

    def test_kaggle_notebook_has_versioned_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "lmvd.ipynb"
            build(SimpleNamespace(
                output=output, mode="train", kernel="owner/lmvd", dataset="owner/lmvd-data/1",
                backup=None, backup_input=None, persistence="output", previous_notebook="owner/lmvd/2",
                expected_previous_epoch=7, manifest_sha256="a" * 64, zip_sha256=None,
                precision="auto", allow_precision_change=False, stop_after_epoch=8, session_hours=1,
            ))
            metadata = json.loads(output.with_name("kernel-metadata.json").read_text())
            self.assertTrue(metadata["is_private"])
            self.assertEqual(metadata["dataset_sources"], ["owner/lmvd-data/1"])
            self.assertEqual(metadata["kernel_sources"], ["owner/lmvd/2"])
            for cell in json.loads(output.read_text())["cells"]:
                compile("".join(cell["source"]), output.name, "exec")


if __name__ == "__main__":
    unittest.main()
