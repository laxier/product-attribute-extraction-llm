"""Общий запуск QLoRA для ноутбуков ВКР."""
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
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
                target = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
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


def _fit(torch: Any, tokenizer: Any, model: Any, data_dir: Path, output_dir: Path,
         max_length: int) -> Path:
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples = training_examples(data_dir, tokenizer, max_length)
    args = TrainingArguments(
        output_dir=str(output_dir), learning_rate=2e-4, num_train_epochs=2,
        per_device_train_batch_size=4, gradient_accumulation_steps=4, seed=0,
        warmup_ratio=0.05, optim="adamw_torch", weight_decay=0.01,
        logging_steps=1, save_strategy="no", report_to="none", bf16=True,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
    trainer.save_model(str(output_dir))
    trainer.save_metrics("train", {
        **result.metrics, "examples": len(examples),
        "peak_memory_gb": peak_memory_gb,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "learning_rate": args.learning_rate, "epochs": args.num_train_epochs,
        "steps": trainer.state.global_step, "max_length": max_length,
    })
    trainer.save_state()
    return output_dir
