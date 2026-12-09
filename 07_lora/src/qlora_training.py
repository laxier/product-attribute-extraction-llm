"""Общий запуск QLoRA для ноутбуков ВКР."""
import json
from pathlib import Path
from typing import Any

from prompts import ATTRS, make_prompt


def training_examples(data_dir: Path, tokenizer: Any) -> list[dict[str, list[int]]]:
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
                if len(prefix) + len(target) > 1024:
                    raise ValueError(f"{path}:{number}: пример длиннее 1024 токенов")
                examples.append({"input_ids": prefix + target, "labels": [-100] * len(prefix) + target})
    if not examples:
        raise ValueError("Пустая обучающая выборка")
    return examples


def train_qlora(model_id: str, data_dir: Path, output_dir: Path) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig,
        DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed,
    )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Для нового запуска нужна пустая папка: {output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("Для обучения нужна CUDA")
    set_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples = training_examples(data_dir, tokenizer)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, device_map={"": torch.cuda.current_device()}, quantization_config=quantization
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear"
    ))
    args = TrainingArguments(
        output_dir=str(output_dir), learning_rate=2e-4, num_train_epochs=2,
        per_device_train_batch_size=4, gradient_accumulation_steps=4, seed=0,
        warmup_ratio=0.05, optim="adamw_torch", weight_decay=0.01,
        save_strategy="no", report_to="none", bf16=True,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    trainer.save_model(str(output_dir))
    trainer.save_metrics("train", {
        **result.metrics, "examples": len(examples),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    })
    return output_dir
