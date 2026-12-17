"""KEEPP Russia provider: the CMA figures arrive intact and every module that
keys off the provider works on the Russian lines."""

import numpy as np
import pandas as pd
import pytest

from keepp_mc import russia_cma as ruc
from keepp_mc import geography as geo
from keepp_mc import liquidity as liq
from keepp_mc import personal_lines as pl
from keepp_mc import engine
from keepp_mc import universe as uni
from keepp_mc import run_store as rs

SRC = ruc.get(10)

# russia_cma.xlsx, App inputs sheet (USD, compound %, rounded to 2 dp)
CMA = {
    "RUB cash": (5.08, 19.46), "CNY cash": (4.00, 5.23),
    "OFZ floaters (ОФЗ-ПК)": (5.37, 20.24), "OFZ fixed (ОФЗ-ПД)": (10.03, 25.58),
    "RUB corp AA fixed (Cbonds)": (9.89, 23.69), "RUB corp AA FRN (Cbonds)": (6.29, 20.42),
    "OFZ in CNY": (7.87, 10.38), "CNY corporate IG": (8.03, 6.00),
    "Russian equities": (12.46, 28.00), "Gold": (4.04, 18.72),
}


def test_lines_match_the_cma():
    assert set(SRC.BY_NAME) == set(CMA)
    for name, (r, v) in CMA.items():
        got_r, got_v = SRC.lookup(name)
        assert got_r == pytest.approx(r, abs=0.006), name
        assert got_v == pytest.approx(v, abs=0.006), name


def test_arithmetic_is_compound_plus_half_variance():
    for n, c, a, v, _c5, _cat in SRC.LINES:
        assert a == pytest.approx(c + v * v / 200.0, abs=1e-3)


def test_categories():
    assert SRC.CHOICES[ruc.EQ] == ["Russian equities"]
    assert SRC.CHOICES[ruc.ALT] == ["Gold"]
    assert len(SRC.CHOICES[ruc.FI]) == 8
    assert all(SRC.DEFAULT_LINE[k] in SRC.CHOICES[k] for k in ruc.CATEGORY_KEYS)
    assert SRC.CASH_LINE in SRC.BY_NAME


def test_correlation_matrix_is_valid():
    C = SRC.corr_for(list(SRC.BY_NAME))
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(C), 1.0)
    assert np.linalg.eigvalsh(C).min() > 0
    # spot checks against the Correlation USD sheet
    i = list(SRC.BY_NAME)
    assert C[i.index("RUB cash"), i.index("OFZ fixed (ОФЗ-ПД)")] == pytest.approx(0.8317, abs=1e-4)
    assert C[i.index("OFZ in CNY"), i.index("CNY corporate IG")] == pytest.approx(0.90, abs=1e-4)


def test_geography_all_russia_except_gold():
    lines = ["OFZ fixed (ОФЗ-ПД)", "Russian equities", "Gold", "CNY corporate IG"]
    cats = ["Fixed Income", "Equities", "Alternatives", "Fixed Income"]
    bd = geo.breakdown(SRC, lines, cats, [40, 30, 10, 20])
    assert bd.at["Russia", "Total"] == pytest.approx(90.0)
    assert bd.at["Global", "Total"] == pytest.approx(10.0)


def test_liquidity_tiers_follow_cma_labels():
    assert liq.tier_label(SRC, "RUB cash") == "L1"
    assert liq.tier_label(SRC, "OFZ fixed (ОФЗ-ПД)") == "L2"
    assert liq.tier_label(SRC, "RUB corp AA fixed (Cbonds)") == "L2/L3"
    assert liq.tier_label(SRC, "CNY corporate IG") == "L3"


def test_personal_lines_proxy_onto_russian_lines():
    assert pl.proxy_of(SRC, pl.PERSONAL_PE) == "Russian equities"
    assert pl.proxy_of(SRC, pl.PERSONAL_PC) == "RUB corp AA fixed (Cbonds)"
    C = pl.corr_for(SRC, ["Russian equities", pl.PERSONAL_PE])
    assert C[0, 1] == pytest.approx(pl.SELF_CORR)


def test_universe_frame_has_every_line():
    alloc = pd.DataFrame([{"Category": "Equities", "LTCMA line": "Russian equities",
                           "Weight %": 100.0, "Return %": 12.46, "Vol %": 28.0}])
    u = uni.universe_alloc(alloc, SRC)
    assert len(u) == 10
    assert u["Weight %"].sum() == pytest.approx(100.0)


def test_run_labels():
    assert rs.source_label(ruc.source_id()) == "KEEPP Russia"
    assert "KEEPP Russia" in rs.auto_label(3, "Base", 10, ruc.source_id())


def test_simulation_reconciles_with_analytic():
    """Median simulated growth ≈ analytic compound return of the mix."""
    lines = ["RUB cash", "OFZ fixed (ОФЗ-ПД)", "CNY corporate IG", "Russian equities", "Gold"]
    w = np.array([10, 30, 20, 30, 10], dtype=float)
    r = [SRC.lookup(n)[0] for n in lines]
    v = [SRC.lookup(n)[1] for n in lines]
    C = SRC.corr_for(lines)
    res, repaired = engine.simulate(tuple(w), tuple(r), tuple(v), C, 20000, 10, 7)
    assert not repaired                                   # CMA matrix needs no repair
    mu = np.array(r) / 100 + (np.array(v) / 100) ** 2 / 2
    cov = np.outer(np.array(v) / 100, np.array(v) / 100) * C
    wd = w / 100
    analytic = wd @ mu - 0.5 * wd @ cov @ wd            # median growth rate of the mix
    row10 = [x for x in res.rows if x["_years"] == 10][0]
    assert row10["Median"] == pytest.approx(analytic, abs=0.004)
    assert res.analytic_vol == pytest.approx(np.sqrt(wd @ cov @ wd), rel=1e-6)
