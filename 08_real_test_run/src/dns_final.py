"""Итоговая оценка базовой Gemma 4 E4B на DNS real_test."""

import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
from metrics import Record, counts, f1, load_rows, score
from prompts import load_shots
from run_model import ROOT, load_items, run

STAGE = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "02_eda/results/split_manifest.json"
ANSWERS = ROOT / "data/results/real_test__gemma4_e4b__few-shot__schema.jsonl"


def evaluation_ids() -> list[str]:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    excluded = json.loads(
        (STAGE / "results/excluded_ids.json").read_text(encoding="utf-8")
    )
    test = splits["real_test"]
    if len(test) != 236 or len(set(test)) != 236:
        raise ValueError("В исходном real_test должно быть 236 уникальных карточек")
    if set(test).intersection(splits["pilot"] + splits["real_val"]):
        raise ValueError("Тест пересекается с пилотом или real_val")
    if (
        len(excluded) != 14
        or len(set(excluded)) != 14
        or not set(excluded).issubset(test)
    ):
        raise ValueError("Ожидаются 14 уникальных исключений из real_test")
    return [key for key in test if key not in excluded]


def run_gemma() -> None:
    """Воспроизвести единственный выбранный режим с локальными данными на CUDA."""
    data = ROOT / "data"
    args = Namespace(
        model="gemma4_e4b",
        split="real_test",
        mode="few-shot",
        format="schema",
        revision=None,
        limit=None,
        splits=SPLITS,
        out_dir=ANSWERS.parent,
        cards=data / "dns_cards_500.json",
        pairs=data / "eda/gold_pairs.csv",
    )
    with args.pairs.open(encoding="utf-8", newline="") as stream:
        conflicts = {
            row["url"]
            for row in csv.DictReader(stream)
            if row["статус"] == "другое значение"
        }
    items = [item for item in load_items(args) if item["id"] not in conflicts]
    if [item["id"] for item in items] != evaluation_ids():
        raise ValueError("Исключения по эталону отличаются от итогового прогона DNS")
    run(args, items, load_shots(data / "synthetic/fewshot.jsonl"))


def evaluate(path: Path) -> Record:
    """Пересчитать метрики и интервалы по сохранённым ответам без загрузки модели."""
    ids = evaluation_ids()
    by_id = {row["id"]: row for row in load_rows(path)}
    if set(by_id) != set(ids):
        raise ValueError(
            "Файл ответов должен содержать все 222 карточки итогового теста"
        )
    # Порядок манифеста нужен для воспроизведения исходных bootstrap-интервалов.
    rows = [by_id[key] for key in ids]
    normalized = score(rows)
    if normalized["false_null"] is None:
        raise ValueError("В эталоне DNS real_test должны быть значения null")
    per_card = np.array([np.sum(counts(row), axis=0) for row in rows])
    invalid = np.array([row["pred"] is None for row in rows])
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(4000):
        indices = rng.integers(0, len(rows), len(rows))
        tp, fp, fn, false_null, nulls = per_card[indices].sum(axis=0)
        samples.append(
            (
                f1(tp, fp, fn),
                false_null / nulls if nulls else 0.0,
                invalid[indices].mean(),
            )
        )
    f1_ci, null_ci, invalid_ci = np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()
    return {
        "n": len(rows),
        "strict_micro_f1": score(rows, soft=False)["micro_f1"],
        "micro_f1": normalized["micro_f1"],
        "micro_f1_ci95": f1_ci,
        "macro_f1": normalized["macro_f1"],
        "exact": normalized["exact"],
        "false_on_null": normalized["false_null"],
        "false_on_null_ci95": null_ci,
        "false_on_null_count": int(per_card[:, 3].sum()),
        "gold_null_count": int(per_card[:, 4].sum()),
        "invalid_rate": normalized["invalid_rate"],
        "invalid_rate_ci95": invalid_ci,
        "invalid_count": int(invalid.sum()),
        "bootstrap_repeats": len(samples),
        "bootstrap_seed": 0,
        "thresholds_met": (
            normalized["micro_f1"] >= 0.90
            and normalized["false_null"] <= 0.10
            and normalized["invalid_rate"] < 0.01
        ),
    }
