"""Общий запуск QLoRA для ноутбуков ВКР."""
import json
import math
import random
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from prompts import ATTRS, make_prompt
from run_model import MODELS, load_model


# Базовые режимы, зафиксированные на DNS real_val (таблица 32 ВКР).
BASELINE_MODES = {
    "gemma4_e4b": ("few-shot", "schema"),
    "phi4_mini": ("few-shot", "free"),
    "qwen35_9b": ("few-shot", "free"),
    "llama31_8b": ("few-shot", "free"),
    "ministral3_8b": ("zero-shot", "schema"),
    "gigachat31_10b": ("few-shot", "schema"),
    "tlite21_8b": ("few-shot", "free"),
    "yandex5_lite_8b": ("few-shot", "free"),
}


def training_length(model_key: str) -> int:
    return 2048 if model_key in {"ministral3_8b", "gigachat31_10b"} else 1024


def training_examples(data_dir: Path, tokenizer: Any, max_length: int = 1024) -> list[dict[str, list[int]]]:
    examples = []
    for name in ("train", "train_names"):
        path = data_dir / f"{name}.jsonl"
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                row = json.loads(line)
                prompt = make_prompt(row["description"], [])
                chat = [{"role": "user", "content": prompt}]
                text = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                answer = json.dumps({key: row["gold"][key] for key in ATTRS}, ensure_ascii=False)
                prefix = tokenizer(text, add_special_tokens=False)["input_ids"]
                target = tokenizer(answer + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]
                if len(prefix) >= max_length or not target:
                    raise ValueError(f"{path}:{number}: в пределах {max_length} токенов нет ответа")
                target = target[:max_length - len(prefix)]
                examples.append({"input_ids": prefix + target, "labels": [-100] * len(prefix) + target})
    if not examples:
        raise ValueError("Пустая обучающая выборка")
    return examples


def train_qlora(model_id: str, data_dir: Path, output_dir: Path) -> Path:
    from transformers import set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    key = next((key for key, name in MODELS.items() if model_id in (key, name)), None)
    if key is None:
        raise ValueError(f"Неизвестная модель: {model_id}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Для нового запуска нужна пустая папка: {output_dir}")
    set_seed(0)
    with TemporaryDirectory(prefix="vkr-train-") as directory:
        torch, tokenizer, model, _ = load_model(
            Namespace(model=key, revision=None), Path(directory), training=True
        )
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear"
        ))
        model.peft_config["default"].base_model_name_or_path = MODELS[key]
        return _fit(torch, tokenizer, model, data_dir, output_dir, training_length(key))


def _batch(torch: Any, examples: list[dict[str, list[int]]], pad: int, device: Any) -> dict:
    width = max(len(row["input_ids"]) for row in examples)
    shape = (len(examples), width)
    ids = torch.full(shape, pad, dtype=torch.long)
    labels = torch.full(shape, -100, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.long)
    for index, row in enumerate(examples):
        length = len(row["input_ids"])
        ids[index, :length] = torch.tensor(row["input_ids"])
        labels[index, :length] = torch.tensor(row["labels"])
        mask[index, :length] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device),
            "labels": labels.to(device)}


def _fit(torch: Any, tokenizer: Any, model: Any, data_dir: Path, output_dir: Path,
         max_length: int) -> Path:
    from transformers import get_linear_schedule_with_warmup

    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples = training_examples(data_dir, tokenizer, max_length)
    random.Random(0).shuffle(examples)
    batch_size, accumulation, epochs = 4, 4, 2
    lr = 2e-4
    batches = math.ceil(len(examples) / batch_size)
    steps = epochs * math.ceil(batches / accumulation)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
    model.train()
    optimizer.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    history = []
    loss_sum = torch.zeros((), device=model.device)
    for epoch in range(epochs):
        order = list(range(len(examples)))
        random.Random(epoch).shuffle(order)
        for k, start in enumerate(range(0, len(order), batch_size)):
            rows = [examples[i] for i in order[start:start + batch_size]]
            inputs = _batch(torch, rows, tokenizer.pad_token_id, model.device)
            loss = model(**inputs).loss
            group_start = k - k % accumulation
            group_size = min(accumulation, batches - group_start)
            (loss / group_size).backward()
            loss_sum += loss.detach().float()
            if k + 1 == group_start + group_size:
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                history.append({"epoch": epoch, "step": len(history) + 1, "loss": loss.item()})
    runtime = perf_counter() - started
    metrics = {
        "train_runtime": runtime, "train_loss": loss_sum.item() / (epochs * batches),
        "train_samples_per_second": epochs * len(examples) / runtime,
        "train_steps_per_second": len(history) / runtime,
        "examples": len(examples), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "learning_rate": lr, "epochs": epochs, "epoch": epochs, "steps": len(history),
        "max_length": max_length,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        saved = Path(temp)
        model.save_pretrained(saved)
        state = {"global_step": len(history), "epoch": epochs, "log_history": history}
        for filename, result in (("train_results.json", metrics), ("all_results.json", metrics),
                                 ("trainer_state.json", state)):
            (saved / filename).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        saved.replace(output_dir)
    return output_dir
