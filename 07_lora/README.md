# Обучение QLoRA

Для Gemma 4 E4B используйте ядро с CUDA и поддержкой BF16, PyTorch, Transformers с поддержкой Gemma 4, Accelerate, PEFT и bitsandbytes. Из ноутбука, открытого в корне репозитория:

```python
import sys
from pathlib import Path

root = Path.cwd()
sys.path[:0] = [str(root / "07_lora/src"), str(root / "04_protocol/src")]
from train_gemma import train

adapter = train(root / "data/synthetic", root / "adapters/gemma4_e4b")
```

Импорт загружает функции. Вызов `train` читает `train.jsonl` и `train_names.jsonl`, обучает адаптер и сохраняет его вместе с метриками в указанную папку. Для нового запуска укажите пустую папку. Языковая модель учится предсказывать JSON ответа, токены промпта исключены из функции потерь.
