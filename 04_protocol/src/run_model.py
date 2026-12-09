"""Запуск одного базового режима на pilot или real_val."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from metrics import ATTRS, Record, load_rows, parse, score
from prompts import SCHEMA_JSON, load_shots, make_prompt

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "gemma4_e4b": "google/gemma-4-E4B-it",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "ministral3_8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "phi4_mini": "microsoft/Phi-4-mini-instruct",
    "gigachat31_10b": "ai-sage/GigaChat3.1-10B-A1.8B-bf16",
    "tlite21_8b": "t-tech/T-lite-it-2.1",
    "yandex5_lite_8b": "yandex/YandexGPT-5-Lite-8B-instruct",
}


def load_items(args: argparse.Namespace) -> list[Record]:
    ids = json.loads(args.splits.read_text(encoding="utf-8"))[args.split]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Разбиение пустое или содержит повторяющиеся id")
    ids = ids[:args.limit]
    cards = {c["url"]: c["description"] for c in
             json.loads(args.cards.read_text(encoding="utf-8"))}
    gold: dict[str, dict[str, str | None]] = {}
    with args.pairs.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            attr = row["атрибут"]
            key = row["url"]
            if attr not in ATTRS:
                raise ValueError(f"Неизвестный атрибут: {attr}")
            values = gold.setdefault(key, {})
            value = row["эталон"] or None
            if attr in values and values[attr] != value:
                raise ValueError("Конфликтующие строки в эталоне")
            values[attr] = value
    return [{"id": key, "text": cards[key],
             "gold": dict.fromkeys(ATTRS) | gold[key]} for key in ids]


def load_model(args: argparse.Namespace, workspace: Path, *, training: bool = False) -> tuple[Any, Any, Any, str | None]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Для NF4 требуется CUDA")
    name = MODELS[args.model]
    kwargs = {"revision": args.revision}
    revision = None
    if args.model == "gigachat31_10b":
        if transformers.__version__ != "4.57.6":
            raise RuntimeError("Для GigaChat требуется transformers==4.57.6")
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(name, **kwargs))
        revision = snapshot.name
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        config["routed_scaling_factor"] = float(config["routed_scaling_factor"])
        for entry in snapshot.iterdir():
            if entry.name != "config.json":
                (workspace / entry.name).symlink_to(entry.resolve())
        (workspace / "config.json").write_text(json.dumps(config), encoding="utf-8")
        name, kwargs = str(workspace), {}

    tokenizer_options = {"fix_mistral_regex": True} if args.model == "ministral3_8b" else {}
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs, **tokenizer_options)
    adapter = getattr(args, "adapter", None)
    dtype = torch.bfloat16 if training or adapter else torch.float16
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=dtype)
    model_options = dict(quantization_config=quantization, device_map="auto", **kwargs)
    if adapter:
        model_options["torch_dtype"] = dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **model_options)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **model_options)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model.config.use_cache = True
    model.eval()
    return torch, tokenizer, model, revision or getattr(model.config, "_commit_hash", None)


def generate(tokenizer: Any, model: Any, torch: Any, prompt: str,
             processor: Any, gigachat: bool) -> tuple[str, float, int, int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    kwargs = {"return_token_type_ids": False} if gigachat else {}
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                       **kwargs).to(model.device)
    started = perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=200, do_sample=False,
            logits_processor=[processor] if processor is not None else [],
            stop_strings=["}"], tokenizer=tokenizer,
        )
    seconds = perf_counter() - started
    n_input = inputs["input_ids"].shape[1]
    new = output[0][n_input:]
    return tokenizer.decode(new, skip_special_tokens=True).strip(), seconds, len(new), n_input


def write_json(path: Path, payload: Record) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args: argparse.Namespace, items: list[Record], shots: list[Record]) -> None:
    from importlib.metadata import PackageNotFoundError, version
    import numpy as np

    tag = f"{args.split}__{args.model}__{args.mode}__{args.format}"
    adapter = getattr(args, "adapter", None)
    if adapter:
        tag += "__qlora"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{tag}.jsonl"
    manifest_path = args.out_dir / f"{tag}.manifest.json"
    summary_path = args.out_dir / f"{tag}.summary.json"
    if path.exists() and not manifest_path.exists():
        raise ValueError("Для продолжения существующего прогона нужен его манифест")
    rows = load_rows(path) if path.exists() and path.stat().st_size else []
    have = {row["id"]: row["gold"] for row in rows}
    expected = {item["id"]: item["gold"] for item in items}
    if any(key not in expected or expected[key] != gold for key, gold in have.items()):
        raise ValueError("Сохранённые карточки или эталоны не совпадают со входом")
    payload = [{"id": item["id"], "gold": item["gold"],
                "prompt": make_prompt(item["text"], shots)} for item in items]
    fingerprint = sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    versions = {}
    for package in ("torch", "transformers", "accelerate", "bitsandbytes", "xgrammar",
                    "flash-linear-attention", "mistral-common", "tokenizers", "huggingface-hub"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    with TemporaryDirectory(prefix="vkr-model-") as directory:
        torch, tokenizer, model, resolved = load_model(args, Path(directory))
        configuration = {
            "model": MODELS[args.model], "requested_revision": args.revision,
            "resolved_revision": resolved, "split": args.split, "mode": args.mode,
            "format": args.format, "n": len(items), "versions": versions,
            "gpu": torch.cuda.get_device_name(0), "input_sha256": fingerprint,
            "generation": {"quantization": "nf4", "compute_dtype": "float16",
                           "max_new_tokens": 200, "do_sample": False, "stop": "}"},
            "schema": SCHEMA_JSON if args.format == "schema" else None,
        }
        if adapter:
            configuration["generation"]["compute_dtype"] = "bfloat16"
            configuration["adapter"] = str(adapter.resolve())
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                configuration[filename] = sha256((adapter / filename).read_bytes()).hexdigest()
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != configuration:
                raise ValueError("Параметры прогона изменились. Укажите другой --out-dir")
        else:
            write_json(manifest_path, configuration)

        if len(have) == len(items) and summary_path.exists():
            print(summary_path)
            return

        compiled = None
        if args.format == "schema":
            import xgrammar as xgr
            from xgrammar.contrib.hf import LogitsProcessor

            info = xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=model.get_output_embeddings().out_features)
            compiled = xgr.GrammarCompiler(info).compile_json_schema(
                json.dumps(SCHEMA_JSON), any_whitespace=False)

        torch.cuda.reset_peak_memory_stats()
        needs_newline = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
        with path.open("a", encoding="utf-8") as stream:
            for item in payload:
                if item["id"] in have:
                    continue
                processor = LogitsProcessor(compiled) if compiled is not None else None
                raw, sec, tokens, tokens_in = generate(
                    tokenizer, model, torch, item["prompt"], processor,
                    args.model == "gigachat31_10b")
                row = {"id": item["id"], "gold": item["gold"], "raw": raw,
                       "pred": parse(raw), "sec": sec, "tokens": tokens,
                       "tokens_in": tokens_in}
                line = json.dumps(row, ensure_ascii=False) + "\n"
                stream.write(("\n" if needs_newline else "") + line)
                needs_newline = False
                stream.flush()
                rows.append(row)
        summary = {
            "normalized": score(rows), "strict": score(rows, False),
            "seconds_mean": mean(r["sec"] for r in rows),
            "seconds_p95": float(np.percentile([r["sec"] for r in rows], 95)),
            "tokens_mean": mean(r["tokens"] for r in rows),
            "tokens_in_mean": mean(r["tokens_in"] for r in rows),
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if not have else None,
        }
        write_json(summary_path, summary)
    print(summary_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--revision", help="Версия весов Hugging Face")
    parser.add_argument("--split", choices=["pilot", "real_val"], required=True)
    parser.add_argument("--mode", choices=["zero-shot", "few-shot"], required=True)
    parser.add_argument("--format", choices=["free", "schema"], required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cards", type=Path, default=ROOT / "data/dns_cards_500.json")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/eda/gold_pairs.csv")
    parser.add_argument("--splits", type=Path,
                        default=ROOT / "02_eda/results/split_manifest.json")
    parser.add_argument("--fewshot", type=Path, default=ROOT / "data/synthetic/fewshot.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/results")
    parser.add_argument("--dry-run", action="store_true", help="Проверить входы без CUDA")
    parser.add_argument("--adapter", type=Path, help="Сохранённый адаптер QLoRA")
    args = parser.parse_args(argv)
    if args.adapter and args.mode != "zero-shot":
        parser.error("Адаптер оценивается в режиме zero-shot")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    items = load_items(args)
    shots = load_shots(args.fewshot) if args.mode == "few-shot" else []
    if args.dry_run:
        for item in items:
            make_prompt(item["text"], shots)
        print(f"{args.split}: {len(items)} карточек, примеров в запросе: {len(shots)}")
        return
    run(args, items, shots)


if __name__ == "__main__":
    main()
