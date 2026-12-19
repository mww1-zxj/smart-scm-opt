import math

import pytest

from src.inventory import (order_up_to, reorder_point, round_order_qty,
                           safety_stock, z_value)


def test_z_value_known_levels():
    assert z_value(0.95) == pytest.approx(1.6449, abs=1e-3)
    assert z_value(0.90) == pytest.approx(1.2816, abs=1e-3)
    assert z_value(0.85) == pytest.approx(1.0364, abs=1e-3)


def test_z_value_rejects_bad_level():
    with pytest.raises(ValueError):
        z_value(0.4)


def test_safety_stock_formula():
    # SS = Z * sqrt(L*sigma_d^2 + mu^2*sigma_L^2)
    expected = z_value(0.95) * math.sqrt(7 * 10 ** 2 + 50 ** 2 * 2 ** 2)
    assert safety_stock(50, 10, 7, 2, 0.95) == pytest.approx(expected)


def test_safety_stock_increases_with_service_level():
    assert safety_stock(50, 10, 7, 2, 0.95) > safety_stock(50, 10, 7, 2, 0.85)


def test_rop_and_order_up_to():
    assert reorder_point(50, 7, 100) == 450
    assert order_up_to(50, 7, 7, 100) == 800


def test_round_order_qty_moq_and_pack():
    assert round_order_qty(0, 100, 12) == 0
    assert round_order_qty(-5, 100, 12) == 0
    assert round_order_qty(30, 100, 12) == 108  # 满足MOQ并按包装取整
    assert round_order_qty(250, 100, 12) == 252
