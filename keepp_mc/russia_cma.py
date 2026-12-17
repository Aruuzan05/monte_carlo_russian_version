"""
KEEPP Russia — in-house capital market assumptions for the Russian portfolio.

J.P. Morgan and BlackRock publish nothing for Russian assets, so this app runs
on KEEPP's own assumptions, built in Russian_MC/cma/russia_returns.py and
exported to russia_cma.xlsx. This module exposes the SAME interface as
blackrock_cma.BlackRockSource (LINES, BY_NAME, LABEL, CHOICES, resolve, lookup,
category_of, corr_for, sync_group, ...), so app.py, universe.py, compare.py and
the optimizer work on it without knowing which provider they are reading.

Pure numpy / pandas. No Streamlit import.

WHERE THE NUMBERS COME FROM
russia_cma.csv and russia_correlations.csv are extracted from the workbook by:

    python -m keepp_mc.russia_cma path/to/russia_cma.xlsx

  - Summary sheet: per line the USD compound return, USD volatility, the RUB
    figures (reference only), sleeve, benchmark, liquidity and method.
  - Correlation USD sheet: the 10 x 10 matrix of monthly USD returns,
    Ledoit-Wolf shrunk and repaired to positive-definite.
Re-run the command whenever russia_cma.xlsx is rebuilt, and commit the CSVs.

WHAT THE FIGURES MEAN
  1. US DOLLARS. Returns and volatilities are what a USD investor gets: RUB and
     CNY lines include the currency (RUB depreciation d ≈ 3.5% a year in the
     returns; ruble volatility ≈ 19.5% in the risk). That is why RUB cash shows
     ~19.5% volatility — for a USD investor it is a ruble position.
  2. COMPOUND, 10-YEAR. Each return is a 10-year (2027–2036) geometric average
     built from a year-by-year path, which is what engine.py expects
     (m = ln(1+g)/12). KEEPP publishes one horizon, so — unlike BlackRock — the
     same figures are used whatever number of years the simulation runs.
  3. CORRELATIONS are estimated from history (12.2022–11.2026, 48 months, the
     span RUCNYTR allows), not published by a provider; the mapping of each
     line to its data series is documented in russia_cma.xlsx.

CATEGORIES. The app's three groups: cash, OFZ, corporate and CNY bonds under
Fixed Income; Russian equities under Equities; gold under Alternatives.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import jpm_ltcma as jpm

FI, EQ, ALT = jpm.FI, jpm.EQ, jpm.ALT
CATEGORY_NAME = dict(jpm.CATEGORY_NAME)
CATEGORY_KEYS = list(jpm.CATEGORY_KEYS)

KEY = "russia"
EDITION = "November 2026"
AS_OF = "2 November 2026 (Cbonds 13 November 2026)"
NAME = "KEEPP Russia CMA (Nov 2026)"
SHORT = "KEEPP Russia"
HORIZON_YEARS = 10

_DIR = Path(__file__).parent / "data"
_CSV = _DIR / "russia_cma.csv"
_CORR_CSV = _DIR / "russia_correlations.csv"

# CMA sleeve -> app category
_SLEEVE_CAT = {"Cash": FI, "Fixed income RUB": FI, "FX bonds": FI,
               "Equity": EQ, "Real assets": ALT}

DEFAULT_LINE = {FI: "OFZ fixed (ОФЗ-ПД)", EQ: "Russian equities", ALT: "Gold"}
# The cash floor and the optimizer's risk-free default use this line. It is a
# ruble position for a USD investor (≈19.5% volatility), so the risk-free rate
# is editable in the optimizer's Advanced limits.
CASH_LINE = "RUB cash"

# CMA liquidity label -> the app's liquidity tiers (liquidity.py)
LIQUIDITY_TIER = {"T0": {"L1": 1.0}, "T1": {"L2": 1.0},
                  "T1–T2": {"L2": 0.5, "L3": 0.5}, "T2": {"L3": 1.0},
                  "T3": {"L4": 1.0}}

CSV_COLS = ["asset", "sleeve", "category", "local_ccy", "benchmark",
            "ret_usd", "vol_usd", "ret_rub", "vol_rub", "liquidity",
            "return_method", "vol_method"]


# --------------------------------------------------------------------------
# Extraction from russia_cma.xlsx
# --------------------------------------------------------------------------
def extract(xlsx_path):
    """(lines frame, correlation frame) from russia_cma.xlsx, figures in %.
    Reads cached values, so the workbook must have been recalculated (opened
    and saved in Excel, or built by russia_returns.py + recalc)."""
    from openpyxl import load_workbook
    wb = load_workbook(xlsx_path, data_only=True)
    S = wb["Summary"]
    head = [c.value for c in S[4]]
    col = {h: i for i, h in enumerate(head) if h}
    need = ["Asset", "Sleeve", "Local ccy", "Benchmark", "Return, RUB",
            "Return, USD", "Vol, USD", "Vol, RUB (reference)", "Liquidity",
            "Return method", "Vol method"]
    missing = [h for h in need if h not in col]
    if missing:
        raise ValueError(f"Summary sheet is missing columns {missing}")
    rows = []
    for r in S.iter_rows(min_row=5, values_only=True):
        name = r[col["Asset"]]
        usd = r[col["Return, USD"]]
        if not name or usd is None or not isinstance(usd, (int, float)):
            continue
        sleeve = r[col["Sleeve"]]
        if sleeve is None:          # summary rows below the table (e.g. RUB depreciation d)
            continue
        if sleeve not in _SLEEVE_CAT:
            raise ValueError(f"unknown sleeve {sleeve!r} for {name!r}")
        rows.append({
            "asset": str(name).strip(), "sleeve": sleeve,
            "category": _SLEEVE_CAT[sleeve], "local_ccy": r[col["Local ccy"]],
            "benchmark": r[col["Benchmark"]],
            "ret_usd": round(100 * float(usd), 4),
            "vol_usd": round(100 * float(r[col["Vol, USD"]]), 4),
            "ret_rub": round(100 * float(r[col["Return, RUB"]]), 4),
            "vol_rub": round(100 * float(r[col["Vol, RUB (reference)"]]), 4),
            "liquidity": r[col["Liquidity"]],
            "return_method": r[col["Return method"]],
            "vol_method": r[col["Vol method"]],
        })
    lines = pd.DataFrame(rows, columns=CSV_COLS)
    if lines.empty:
        raise ValueError("no asset rows found on the Summary sheet — recalculate the workbook first")

    C = wb["Correlation USD"]
    names = [c.value for c in C[4]][1:]
    names = [str(n).strip() for n in names if n]
    mat = []
    for i in range(len(names)):
        row = [c.value for c in C[5 + i]][1:1 + len(names)]
        mat.append([float(x) for x in row])
    corr = pd.DataFrame(mat, index=names, columns=names)
    if set(names) != set(lines["asset"]):
        raise ValueError("correlation matrix and Summary list different assets: "
                         f"{sorted(set(names) ^ set(lines['asset']))}")
    return lines, corr.loc[list(lines["asset"]), list(lines["asset"])]


# --------------------------------------------------------------------------
# Load once
# --------------------------------------------------------------------------
def _load():
    df = pd.read_csv(_CSV, encoding="utf-8")
    C = pd.read_csv(_CORR_CSV, index_col=0, encoding="utf-8")
    names = list(df["asset"])
    C = C.loc[names, names].to_numpy(dtype=float)
    C = (C + C.T) / 2.0
    np.fill_diagonal(C, 1.0)
    if np.linalg.eigvalsh(C).min() <= 1e-10:          # same repair as J.P. Morgan
        C = jpm._higham(C)
    return df, names, C


if _CSV.exists() and _CORR_CSV.exists():
    _DF, NAMES, CORR = _load()
else:  # first extraction (python -m keepp_mc.russia_cma …) runs before the CSVs exist
    _DF, NAMES, CORR = pd.DataFrame(columns=CSV_COLS), [], np.zeros((0, 0))
CORR_INDEX = {n: i for i, n in enumerate(NAMES)}
_CAT_OF = dict(zip(_DF["asset"], _DF["category"]))
_RET = dict(zip(_DF["asset"], _DF["ret_usd"].astype(float)))
_VOL = dict(zip(_DF["asset"], _DF["vol_usd"].astype(float)))
INFO = _DF.set_index("asset")


def horizon_note(years: int) -> str:
    years = int(years)
    if years == HORIZON_YEARS:
        return "KEEPP's 10-year figures (2027–2036)"
    return (f"KEEPP's 10-year figures (2027–2036) — KEEPP publishes one horizon, "
            f"so the same figures are used for {years} year{'s' if years != 1 else ''}")


class RussiaSource:
    """KEEPP Russia assumptions. Built through `get()`."""

    FI, EQ, ALT = FI, EQ, ALT
    CATEGORY_NAME = CATEGORY_NAME
    CATEGORY_KEYS = CATEGORY_KEYS
    DEFAULT_LINE = DEFAULT_LINE
    CASH_LINE = CASH_LINE
    EXPANSION: set = set()
    KEY = KEY
    NAME = NAME
    SHORT = SHORT

    def __init__(self, years: int = HORIZON_YEARS):
        self.years = int(years)
        # (name, compound, arithmetic = g + s^2/2, vol, compound again, cat)
        self.LINES = [(n, round(_RET[n], 4), round(_RET[n] + _VOL[n] ** 2 / 200.0, 4),
                       round(_VOL[n], 4), round(_RET[n], 4), _CAT_OF[n])
                      for k in CATEGORY_KEYS for n in NAMES if _CAT_OF[n] == k]
        self.EXTRA_LINES: list = []
        self.BY_NAME = {n: (c, a, v, c5, f) for n, c, a, v, c5, f in self.LINES}
        self.LABEL = {n: n for n, *_ in self.LINES}
        self.NAME_OF = dict(self.LABEL)
        self.CHOICES = {k: [n for n, *_, c in self.LINES if c == k]
                        for k in CATEGORY_KEYS}
        self.EXTRA_CHOICES = {k: [] for k in CATEGORY_KEYS}
        self.CORR, self.CORR_INDEX = CORR, CORR_INDEX
        self.SOURCE_ID = source_id()
        self.HORIZON_NOTE = horizon_note(years)
        # liquidity.py / geography.py read these when present
        self.LIQUIDITY = {n: LIQUIDITY_TIER.get(str(INFO.at[n, "liquidity"]), {"L5": 1.0})
                          for n in NAMES}
        # Every line is a Russian issuer (CNY bonds included); gold is priced
        # globally, so it counts as Global.
        self.GEOGRAPHY = {n: ({"Global": 1.0} if n == "Gold" else {"Russia": 1.0})
                          for n in NAMES}

    def resolve(self, label_or_name):
        return str(label_or_name).strip()

    def lookup(self, label_or_name):
        row = self.BY_NAME.get(self.resolve(label_or_name))
        return (row[0], row[2]) if row else None

    def category_of(self, label_or_name):
        row = self.BY_NAME.get(self.resolve(label_or_name))
        return row[4] if row else None

    def corr_for(self, lines):
        idx = []
        for p in lines:
            name = self.resolve(p)
            if name not in CORR_INDEX:
                raise KeyError(f"no correlation row for {p!r}")
            idx.append(CORR_INDEX[name])
        return CORR[np.ix_(idx, idx)]

    def sync_group(self, prev, edited, category_key):
        """Same rules as jpm_ltcma.sync_group, on KEEPP Russia's lines."""
        allowed = set(self.CHOICES[category_key])
        default_line = self.LABEL[DEFAULT_LINE[category_key]]
        out = edited.copy().reset_index(drop=True)
        deleted = len(out) < len(prev)
        dirty = False
        for i in range(len(out)):
            line = out.at[i, "LTCMA line"]
            forced = False
            if not isinstance(line, str) or line not in allowed:
                out.at[i, "LTCMA line"] = line = default_line
                forced = dirty = True
            was = prev.at[i, "LTCMA line"] if i < len(prev) else None
            if forced or (not deleted and line != was):
                out.at[i, "Return %"], out.at[i, "Vol %"] = self.lookup(line)
                dirty = True
            for col in ("Weight %", "Return %", "Vol %"):
                try:
                    v = float(out.at[i, col])
                except (TypeError, ValueError):
                    v = float("nan")
                if v != v:
                    out.at[i, col] = 0.0
                    dirty = True
                else:
                    out.at[i, col] = v
        return out, dirty


def source_id() -> str:
    """What a saved run records: provider and edition."""
    return f"{KEY}-2026-11"


@functools.lru_cache(maxsize=64)
def get(years: int = HORIZON_YEARS) -> RussiaSource:
    return RussiaSource(int(years))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m keepp_mc.russia_cma <russia_cma.xlsx>")
    lines, corr = extract(sys.argv[1])
    lines.to_csv(_CSV, index=False, encoding="utf-8")
    corr.round(6).to_csv(_CORR_CSV, encoding="utf-8")
    print(f"Wrote {_CSV.name} ({len(lines)} lines) and {_CORR_CSV.name} "
          f"({corr.shape[0]}x{corr.shape[1]}).")
