"""Проверка цикла обучения на CPU без загрузки весов."""
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

STAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STAGE / "src"), str(STAGE.parent / "04_protocol/src")]
from qlora_training import _fit


class SmallModel(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.seen = []
        self.losses = []

    def forward(self, input_ids, attention_mask, labels):
        self.seen.extend(input_ids[:, 0].tolist())
        assert (labels[attention_mask == 0] == -100).all()
        targets = labels[labels != -100].float()
        loss = (self.weight - targets).square().mean()
        self.losses.append(loss.item())
        return SimpleNamespace(loss=loss)

    def save_pretrained(self, path):
        torch.save(self.state_dict(), path / "test_weights.pt")


class TrainingLoopTest(unittest.TestCase):
    def run_fit(self, size):
        rows = [{"input_ids": [i, 1] + [2] * (i % 2),
                 "labels": [-100, 1] + [2] * (i % 2)} for i in range(size)]
        model = SmallModel()
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="end", pad_token_id=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter"
            with patch("qlora_training.training_examples", return_value=rows), \
                 patch.object(torch.cuda, "reset_peak_memory_stats"), \
                 patch.object(torch.cuda, "max_memory_allocated", return_value=0):
                _fit(torch, tokenizer, model, Path(temp), path, 1024)
            self.assertTrue((path / "test_weights.pt").exists())
            metrics = json.loads((path / "train_results.json").read_text())
            history = json.loads((path / "trainer_state.json").read_text())["log_history"]
        return model, metrics, history

    def test_protocol(self):
        model, metrics, history = self.run_fit(1200)
        order = list(range(1200))
        random.Random(0).shuffle(order)
        for epoch in range(2):
            indices = list(range(1200))
            random.Random(epoch).shuffle(indices)
            self.assertEqual(model.seen[epoch * 1200:(epoch + 1) * 1200],
                             [order[i] for i in indices])
        self.assertEqual(metrics["steps"], 150)
        self.assertEqual([r["loss"] for r in history], model.losses[3::4])
        self.assertNotEqual(model.weight.item(), 1.0)

    def test_partial_accumulation(self):
        model, metrics, history = self.run_fit(17)
        self.assertEqual(metrics["steps"], 4)
        self.assertEqual([r["loss"] for r in history], [model.losses[i] for i in (3, 4, 8, 9)])
