"""Инференс и парное сравнение базовой модели с QLoRA на М.Видео."""

import json
from argparse import Namespace
from pathlib import Path
from statistics import mean

import numpy as np
from metrics import ATTRS, Record, counts, load_rows, norm, score
from prompts import load_shots
from qlora_training import BASELINE_MODES
from run_model import ROOT, run

STAGE = Path(__file__).resolve().parents[1]
SPLIT = "mvideo_final_150"
OUTPUT = ROOT / "data/results"

# В сводке М.Видео один генератор использовался последовательно для восьми пар.
BOOTSTRAP_ORDER = (
    "gemma4_e4b",
    "yandex5_lite_8b",
    "ministral3_8b",
    "qwen35_9b",
    "llama31_8b",
    "tlite21_8b",
    "phi4_mini",
    "gigachat31_10b",
)


def sample_ids() -> list[str]:
    path = STAGE / "results/sample_manifest.json"
    ids = json.loads(path.read_text(encoding="utf-8"))["ids"]
    if len(ids) != 150 or len(set(ids)) != 150:
        raise ValueError("В выборке М.Видео должно быть 150 уникальных карточек")
    return ids


def load_cards(path: Path) -> list[Record]:
    """В запрос идёт описание, а candidate_gold служит эталоном."""
    cards = json.loads(path.read_text(encoding="utf-8"))
    by_id = {card["url"]: card for card in cards}
    ids = sample_ids()
    if len(cards) != len(ids) or set(by_id) != set(ids):
        raise ValueError("Состав карточек М.Видео отличается от манифеста")
    items = []
    for key in ids:
        card = by_id[key]
        gold = {}
        for attr in ATTRS:
            value = card["candidate_gold"][attr]
            gold[attr] = norm(attr, value) if value is not None else None
        items.append({"id": key, "text": card["description"], "gold": gold})
    return items


def run_transfer(model: str, cards: Path, *, adapter: bool = False) -> None:
    """Выполнить один базовый или адаптерный прогон без обучения."""
    base_mode, fmt = BASELINE_MODES[model]
    mode = "zero-shot" if adapter else base_mode
    weights = ROOT / "adapters" / model if adapter else None
    if weights and not (weights / "adapter_config.json").is_file():
        raise FileNotFoundError(f"В {weights} нужен сохранённый адаптер этапа 07")
    args = Namespace(
        model=model,
        mode=mode,
        format=fmt,
        split=SPLIT,
        adapter=weights,
        revision=None,
        out_dir=OUTPUT,
    )
    shots = (
        load_shots(ROOT / "data/synthetic/fewshot.jsonl") if mode == "few-shot" else []
    )
    run(args, load_cards(cards), shots)


def answer_paths(model: str, archive: Path | None = None) -> tuple[Path, Path]:
    """Пути к ответам общего конвейера или к двум исходным прогонам ВКР."""
    mode, fmt = BASELINE_MODES[model]
    base = f"{SPLIT}__{model}__{mode}__{fmt}.jsonl"
    if archive is not None:
        adapter = (
            f"{model}-qlora_lr0.0002_ep2__mvideo__{model}-qlora__zero-shot__{fmt}.jsonl"
        )
        return archive / "base" / base, archive / "adapters" / adapter
    adapter = f"{SPLIT}__{model}__zero-shot__{fmt}__qlora.jsonl"
    return OUTPUT / base, OUTPUT / adapter


def _ci95(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def _summary(rows: list[Record], indices: np.ndarray) -> tuple[Record, np.ndarray]:
    point = score(rows)
    per_card = np.array([np.sum(counts(row), axis=0) for row in rows])
    tp, fp, fn, false_null, nulls = per_card[indices].sum(axis=1).T
    f1_samples = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    result = {
        "strict_micro_f1": score(rows, soft=False)["micro_f1"],
        "micro_f1": point["micro_f1"],
        "micro_f1_ci95": _ci95(f1_samples),
        "macro_f1": point["macro_f1"],
        "exact": point["exact"],
        "false_on_null": point["false_null"],
        "false_on_null_ci95": _ci95(false_null / np.maximum(nulls, 1)),
        "false_on_null_count": int(per_card[:, 3].sum()),
        "gold_null_count": int(per_card[:, 4].sum()),
        "invalid_rate": point["invalid_rate"],
        "invalid_count": sum(row["pred"] is None for row in rows),
    }
    if all(row.get("sec") is not None for row in rows):
        seconds = [row["sec"] for row in rows]
        result.update(
            seconds_mean=mean(seconds), seconds_p95=float(np.percentile(seconds, 95))
        )
    for field in ("tokens", "tokens_in"):
        if all(row.get(field) is not None for row in rows):
            result[f"{field}_mean"] = mean(row[field] for row in rows)
    return result, f1_samples


def evaluate(model: str, archive: Path | None = None) -> Record:
    """Пересчитать результаты выбранной пары по двум локальным JSONL."""
    base_path, adapter_path = answer_paths(model, archive)
    base_rows, adapted_rows = load_rows(base_path), load_rows(adapter_path)
    # load_rows сортирует карточки по id, как в исходной сводке ВКР.
    ids = sorted(sample_ids())
    for rows in (base_rows, adapted_rows):
        if [row["id"] for row in rows] != ids:
            raise ValueError(
                "Для сравнения нужны все 150 карточек М.Видео из манифеста"
            )
    if any(b["gold"] != a["gold"] for b, a in zip(base_rows, adapted_rows)):
        raise ValueError("Эталоны базового и адаптерного запусков различаются")

    n = len(ids)
    rng = np.random.default_rng(0)
    # Пропустить выборки предшествующих моделей, даже если их ответы не загружены.
    for _ in range(BOOTSTRAP_ORDER.index(model)):
        rng.integers(0, n, size=(4000, n))
    indices = rng.integers(0, n, size=(4000, n))
    base, base_f1 = _summary(base_rows, indices)
    adapted, adapted_f1 = _summary(adapted_rows, indices)
    mode, fmt = BASELINE_MODES[model]
    return {
        "model": model,
        "split": SPLIT,
        "n": n,
        "format": fmt,
        "base": {"mode": mode, **base},
        "adapter": {"mode": "zero-shot", **adapted},
        "comparison": {
            "delta_micro_f1": adapted["micro_f1"] - base["micro_f1"],
            "ci95": _ci95(adapted_f1 - base_f1),
            "bootstrap_repeats": len(indices),
            "bootstrap_seed": 0,
        },
    }
