import pandas as pd
import pytest
from src.models import VARIANT_MODEL_NAMES, select_backtest_variant


def folds():
    return pd.DataFrame([
        dict(origin_date=d, split=split, model=label,
             WAPE=0.4 if v == 'poisson' else 0.5, BiasPct=0.)
        for d, split in [('2026-08-03', 'selection'), ('2026-08-04', 'selection'),
                         ('2026-09-27', 'selection'), ('2026-06-29', 'test')]
        for v, label in VARIANT_MODEL_NAMES.items()])


def test_backtest_excludes_unfinished_and_held_out_folds():
    df = folds()
    before = select_backtest_variant(df, '2026-09-03', 30)
    assert before['selection_origins'] == ['2026-08-03']
    assert before['latest_target_date'] == '2026-09-02'
    df.loc[(df.origin_date != '2026-08-03') &
           (df.model == VARIANT_MODEL_NAMES['poisson']), 'WAPE'] = 999
    assert before == select_backtest_variant(df, '2026-09-03', 30)


def test_backtest_fails_closed_without_mature_folds():
    with pytest.raises(ValueError):
        select_backtest_variant(folds(), '2026-09-02', 30)


def test_backtest_rejects_incomplete_candidate_set():
    with pytest.raises(ValueError):
        select_backtest_variant(folds().iloc[1:], '2026-09-03', 30)
