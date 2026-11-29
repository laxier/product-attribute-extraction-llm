"""Парсер и метрики существующего эксперимента, без загрузки моделей."""
import json
from pathlib import Path
import re
from typing import Any

ATTRS = ['диагональ', 'разрешение', 'частота', 'тип матрицы',
         'яркость', 'контрастность', 'изогнутость']
Record = dict[str, Any]


def parse(raw: str) -> dict[str, str | None] | None:
    match = re.search(r'\{.*\}', raw, re.S)
    try:
        obj = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return {a: None if obj.get(a) in (None, '', 'null')
            else str(obj[a]).strip() for a in ATTRS}


def number(value: str) -> str:
    match = re.search(r'\d+(?:[.,]\d+)?', value)
    if match is None:
        raise ValueError('Число не найдено')
    return match.group().replace(',', '.')


def norm(attr: str, value: str) -> str | None:
    try:
        if attr == 'диагональ':
            return f'{float(number(value)):g}'
        if attr in ('частота', 'яркость'):
            return number(value)
        if attr == 'разрешение':
            width, height = re.findall(r'\d+', value)[:2]
            return f'{width}x{height}' if int(width) >= 640 else None
        if attr == 'контрастность':
            text = re.sub(r'(?<=\d)\s(?=\d{3}\b)', '', value.lower())
            result = float(number(text)) * (10**6 if re.search(r'm|м', text) else 1)
            return str(int(result)) if result >= 100 else None
        if attr == 'тип матрицы':
            return value.upper().replace('QD-', '')
        if attr == 'изогнутость':
            return value.lower()
    except (ValueError, TypeError, AttributeError, OverflowError):
        return value
    raise ValueError(f'Неизвестный атрибут: {attr}')


def load_rows(path: Path) -> list[Record]:
    """Сохранённый pred не парсится повторно; конфликтующие дубли запрещены."""
    rows = {}
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError(f'{path}:{line_no}: нужен строковый id')
        gold = row.get('gold')
        if not isinstance(gold, dict) or set(gold) != set(ATTRS):
            raise ValueError(f'{path}:{line_no}: нужны семь полей gold')
        if 'pred' not in row:
            if not isinstance(row.get('raw'), str):
                raise ValueError(f'{path}:{line_no}: нужен pred или raw')
            row['pred'] = parse(row['raw'])
        pred = row['pred']
        for values in [gold] + ([pred] if pred is not None else []):
            if (not isinstance(values, dict) or set(values) != set(ATTRS)
                    or any(v is not None and not isinstance(v, str)
                           for v in values.values())):
                raise ValueError(f'{path}:{line_no}: ожидаются строки/null по семи полям')
        key = row['id']
        if key in rows:
            if any(rows[key][field] != row[field] for field in ('gold', 'pred')):
                raise ValueError(f'{path}:{line_no}: конфликтующий дубль id')
        else:
            rows[key] = row
    if not rows:
        raise ValueError(f'Пустой файл результатов: {path}')
    return [rows[key] for key in sorted(rows)]


def counts(row: Record, soft: bool = True) -> list[list[int]]:
    pred = row['pred'] or dict.fromkeys(ATTRS)
    result = []
    for attr in ATTRS:
        gold, value = row['gold'][attr], pred[attr]
        if soft and value is not None:
            value = norm(attr, value)
        tp = int(gold is not None and value == gold)
        fp = int(value is not None and value != gold)
        fn = int(gold is not None and value != gold)
        result.append([tp, fp, fn, int(gold is None and value is not None),
                       int(gold is None)])
    return result


def f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def score(rows: list[Record], soft: bool = True) -> dict[str, Any]:
    if not rows:
        raise ValueError('Нельзя оценить пустой набор')
    per_attr = [[0, 0, 0, 0, 0] for _ in ATTRS]
    exact = 0
    for row in rows:
        card = counts(row, soft)
        exact += all(c[1] == c[2] == 0 for c in card)
        for total, values in zip(per_attr, card):
            for i, value in enumerate(values):
                total[i] += value
    totals = [sum(c[i] for c in per_attr) for i in range(5)]
    active = [f1(*c[:3]) for c in per_attr if sum(c[:3])]
    return {
        'n': len(rows), 'micro_f1': f1(*totals[:3]),
        'macro_f1': sum(active) / len(active) if active else None,
        'exact': exact / len(rows),
        'false_null': totals[3] / totals[4] if totals[4] else None,
        'invalid_rate': sum(r['pred'] is None for r in rows) / len(rows),
        'per_attr': {a: f1(*c[:3]) for a, c in zip(ATTRS, per_attr)},
    }
