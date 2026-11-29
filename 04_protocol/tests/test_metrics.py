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
