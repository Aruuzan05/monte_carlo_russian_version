# KEEPP Monte Carlo — Russian portfolio version

A copy of the investor version (commit b0ae10a, 30 Nov 2026) that runs on
**KEEPP Russia**, KEEPP's own capital market assumptions for Russian assets,
instead of J.P. Morgan or BlackRock. Wealth is measured in **US dollars**.

## Where the numbers come from

`russia_cma.xlsx` (built by `Russian_MC/cma/russia_returns.py`) → two CSVs:

```
python -m keepp_mc.russia_cma path/to/russia_cma.xlsx
```

writes `keepp_mc/data/russia_cma.csv` (10 lines: USD compound return, USD vol,
RUB reference figures, sleeve, liquidity, method) and
`keepp_mc/data/russia_correlations.csv` (10 × 10, USD monthly returns).
Re-run it whenever the CMA workbook is rebuilt, then commit both CSVs.

| Line | Category | Return % (USD) | Vol % (USD) | Liquidity |
|---|---|---|---|---|
| RUB cash | Fixed Income | 5.08 | 19.46 | L1 |
| CNY cash | Fixed Income | 4.00 | 5.23 | L1 |
| OFZ floaters (ОФЗ-ПК) | Fixed Income | 5.37 | 20.24 | L2 |
| OFZ fixed (ОФЗ-ПД) | Fixed Income | 10.03 | 25.58 | L2 |
| RUB corp AA fixed (Cbonds) | Fixed Income | 9.89 | 23.69 | L2/L3 |
| RUB corp AA FRN (Cbonds) | Fixed Income | 6.29 | 20.42 | L2/L3 |
| OFZ in CNY | Fixed Income | 7.87 | 10.38 | L2 |
| CNY corporate IG | Fixed Income | 8.03 | 6.00 | L3 |
| Russian equities | Equities | 12.46 | 28.00 | L2 |
| Gold | Alternatives | 4.04 | 18.72 | L2 |

## What changed versus the investor version

| File | Change |
|---|---|
| `keepp_mc/russia_cma.py` | **New.** The KEEPP Russia provider: same interface as `blackrock_cma.BlackRockSource`, plus the extractor from `russia_cma.xlsx`. |
| `keepp_mc/data/russia_cma.csv`, `russia_correlations.csv` | **New.** Extracted CMA figures. |
| `app.py` | Uses KEEPP Russia only (no J.P. Morgan / BlackRock switch); Russian seed mix for Custom mode; plain-language names; "Where the assumptions come from" rewritten; saved-runs views show Keepp vs KEEPP Russia; Backtest tab shows a notice (`RU_BACKTEST = False`). |
| `keepp_mc/geography.py` | Region "Russia" added (last, so existing positions are unchanged); a source may carry its own `GEOGRAPHY` table. |
| `keepp_mc/liquidity.py` | A source may carry its own `LIQUIDITY` table (KEEPP Russia maps T0/T1/T1–T2/T2 to L1/L2/L2–L3/L3). |
| `keepp_mc/personal_lines.py` | Personal PE → Russian equities, Personal PC → RUB corp AA fixed, for correlations. |
| `keepp_mc/run_store.py` | Saved runs are labelled "KEEPP Russia". |
| `tests/test_russia.py` | **New.** 10 checks: figures match the CMA, matrix valid, geography / liquidity / personal lines, simulation reconciles with the analytic median. |

All 13 test files pass.

## Known limits

- **No backtest yet.** Needs Russian history (MOEX MCFTR, RGBITR, RUCBTR3YNS, RUCNYTR, gold) in `backtest_data.py` and a Russia proxy map in `backtest.py`; then set `RU_BACKTEST = True`.
- **One horizon.** KEEPP publishes 10-year figures; other horizons reuse them.
- **Cash line = RUB cash**, so the optimizer's default risk-free rate is 5.08% with ~19.5% vol for a USD investor; edit it under *Advanced limits*.
- **Correlations cover 48 months** (12.2022–11.2026) and miss 2014.
- **The optimizer likes CNY corporates** (8.0% at 6.0% vol); their vol rests on four years of RUCNYTR history — treat the max-Sharpe mix with care or cap single holdings.
