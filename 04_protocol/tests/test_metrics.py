"""Регрессии парсера, счётчиков и парного сравнения; совместимы с pytest."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from metrics import ATTRS, load_rows, parse, score
from compare import paired_bootstrap


def row(identifier: str, predicted: str | None) -> dict:
    gold = dict.fromkeys(ATTRS)
    gold['диагональ'] = '27'
    pred = dict.fromkeys(ATTRS)
    pred['диагональ'] = predicted
    return {'id': identifier, 'gold': gold, 'pred': pred}


def test_parser_is_not_schema_validation() -> None:
    assert parse('{}') == dict.fromkeys(ATTRS)
    assert parse('Нет ответа') is None
    assert parse('{} {}') is None
    assert parse('{"диагональ": 27, "extra": true}')['диагональ'] == '27'


def test_normalization_and_invalid_answers() -> None:
    sample = row('a', '27 дюймов')
    assert score([sample])['micro_f1'] == 1
    assert score([sample], False)['micro_f1'] == 0
    sample['pred'] = None
    assert score([sample])['invalid_rate'] == 1
    assert score([sample])['micro_f1'] == 0


def test_wrong_value_counts_as_fp_and_fn() -> None:
    good, bad = row('a', '27'), row('b', '24')
    assert score([good, bad])['micro_f1'] == 0.5
    bad['pred']['яркость'] = '300'
    assert score([good, bad])['micro_f1'] == 0.4
    assert score([good, bad])['false_null'] == 1 / 12


def test_bootstrap_is_paired_and_reproducible() -> None:
    good = [row('b', '27'), row('a', '27')]
    bad = [row('a', '24'), row('b', '24')]
    result = paired_bootstrap(good, bad)
    assert result['ci95'] == [1.0, 1.0]
    assert result == paired_bootstrap(good, bad)
    assert paired_bootstrap(good, good)['ci95'] == [0.0, 0.0]


def test_mismatched_pairs_are_rejected() -> None:
    for wrong in [row('other', '27'), row('a', '27')]:
        if wrong['id'] == 'a':
            wrong['gold']['диагональ'] = '24'
        try:
            paired_bootstrap([row('a', '27')], [wrong])
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched pair accepted')


def test_duplicate_ids_are_not_counted_twice() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'rows.jsonl'
        records = [row('a', '27'), row('a', '27')]
        path.write_text('\n'.join(json.dumps(r) for r in records))
        assert len(load_rows(path)) == 1
        records[-1]['pred']['диагональ'] = '24'
        path.write_text('\n'.join(json.dumps(r) for r in records))
        try:
            load_rows(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Conflicting duplicate accepted')


def test_dns_base_bootstrap_uses_historical_string_group_labels() -> None:
    import numpy as np

    # Одинаковая длина всех эталонов даёт F1 = доле совпадений, если
    # неправильный ответ непустой. При 25 карточках «10» стоит перед «2».
    left = [row(f'{i:02}', '27' if i < 16 else '24') for i in range(25)]
    right = [row(f'{i:02}', '24' if i < 16 else '27') for i in range(25)]
    group_labels = np.array([str(i) for i in range(25)])
    _, group_ids = np.unique(group_labels, return_inverse=True)
    draws = np.random.default_rng(0).integers(0, 25, (4000, 25))
    signed = np.where(np.arange(25) < 16, 1, -1)
    weights = np.array([np.bincount(draw, minlength=25) for draw in draws])
    expected = np.percentile(weights[:, group_ids] @ signed / 25, [2.5, 97.5])
    result = paired_bootstrap(left, right, dns_base=True)
    assert np.allclose(result['ci95'], expected)


def test_adapter_bootstrap_follows_manifest_order() -> None:
    left = [row(f'{i:02}', '27' if i < 16 else '24') for i in range(25)]
    right = [row(f'{i:02}', '24' if i < 16 else '27') for i in range(25)]
    order = [left[i]['id'] for i in sorted(range(len(left)), key=str)]
    expected = paired_bootstrap(left, right, dns_base=True)
    assert paired_bootstrap(left[::-1], right, card_order=order) == expected
    for invalid in [order[:-1], order[:-1] + [order[0]]]:
        try:
            paired_bootstrap(left, right, card_order=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Неполный или некорректный манифест принят')
