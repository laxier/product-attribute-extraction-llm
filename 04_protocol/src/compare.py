"""Оценка локальных JSONL и парный bootstrap: первый запуск минус второй."""
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from metrics import Record, counts, load_rows, score


def paired_bootstrap(left: list[Record], right: list[Record], *,
                     dns_base: bool = False) -> dict[str, Any]:
    if not left or not right:
        raise ValueError('Нужны непустые результаты')
    left = sorted(left, key=lambda r: r['id'])
    right = sorted(right, key=lambda r: r['id'])
    if ([r['id'] for r in left] != [r['id'] for r in right]
            or len({r['id'] for r in left}) != len(left)):
        raise ValueError('Для парного сравнения нужны одинаковые уникальные id')
    if any(a['gold'] != b['gold'] for a, b in zip(left, right)):
        raise ValueError('Эталоны сравниваемых запусков различаются')
    arrays = [np.asarray([np.sum(counts(row), axis=0) for row in rows])
              for rows in (left, right)]
    if dns_base:
        # В расчёте для таблиц 22–23 номера карточек считались строковыми
        # метками групп: 0, 1, 10, 100, ..., 2. Сохраняем этот порядок.
        order = sorted(range(len(left)), key=str)
        arrays = [array[order] for array in arrays]
    rng = np.random.default_rng(0)
    differences = []
    for _ in range(4000):
        indices = rng.integers(0, len(left), len(left))
        metrics = []
        for array in arrays:
            tp, fp, fn, _, _ = array[indices].sum(axis=0)
            denominator = 2 * tp + fp + fn
            metrics.append(2 * tp / denominator if denominator else 0.0)
        differences.append(metrics[0] - metrics[1])
    return {
        'delta_micro_f1': score(left)['micro_f1'] - score(right)['micro_f1'],
        'ci95': np.percentile(differences, [2.5, 97.5]).tolist(),
        'bootstrap_repeats': 4000, 'bootstrap_seed': 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path, nargs='?')
    parser.add_argument('--out', type=Path, required=True,
                        help='Путь локальной агрегированной сводки')
    parser.add_argument('--dns-base', action='store_true',
                        help='Порядок bootstrap исходного сравнения H1/H2 на DNS')
    args = parser.parse_args()
    left = load_rows(args.left)
    result = {'normalized': score(left), 'strict': score(left, False)}
    if args.right:
        right = load_rows(args.right)
        result['right_normalized'] = score(right)
        result['comparison'] = paired_bootstrap(left, right, dns_base=args.dns_base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
