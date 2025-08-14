#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter Hunter v3 — 2024-onward sims, dedup across restarts, runs forever.

- Randomizes strategy params for binance_bot.py.
- Forces simulation start date to 2024-01-01 by default (i.e., "from 2024 onward").
  You can override with --simulate-from or --from-year=YYYY.
- Reads existing 'results' CSV on startup and NEVER re-runs a combo seen before.
- Appends each run to 'results' and re-sorts best → worst by ROI%.

Run:
  python parameter_search.py
  # or override start date:
  python parameter_search.py --simulate-from 2024-01-01
  python parameter_search.py --from-year 2024

Stop: Ctrl+C (file stays sorted).

Requires: binance_bot.py in same folder; uses its cache. Pure stdlib here.
"""

import argparse
import csv
import hashlib
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime

# ===========================
# EDITABLE DEFAULTS (top)
# ===========================

PYTHON = sys.executable
BOT_SCRIPT = "binance_bot.py"

# Base data / backtest context (defaults to 2024-onward; CLI can override)
DEFAULT_FROM_YEAR = 2024
DEFAULT_INTERVAL = "5m"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_START_BALANCE = 10.0
DEFAULT_END_IN = "fiat"          # 'fiat' | 'btc'

# Fees / execution (typical Binance spot; tweak as you like)
TAKER_FEE = 0.0010               # 0.10%
MAKER_FEE = 0.0010               # 0.10%
BNB_DISCOUNT = True              # 25% discount if paying fees in BNB
ASSUME_MAKER = False             # if True, uses maker_fee; else taker_fee
SLIPPAGE_BPS = 2                 # 2 bps ≈ 0.02% per trade
MIN_NOTIONAL = 10.0
COOLDOWN_BARS = 12

# Strategy feature toggles / fixed bits
USE_TRAILING = True
USE_HTF = True
HTF_INTERVAL = "1h"
HTF_EMA = 200
HTF_MODE = "above"               # 'above' | 'slope'

# Search behavior
SLEEP_BETWEEN_RUNS = 1.0         # seconds between runs
RESULTS_FILE = "results"         # CSV with no extension (as requested)
KEEP_TOP_PREVIEW = 10
RANDOM_SEED = None               # int for reproducibility, else None
MAX_SAMPLING_ATTEMPTS = 10000

# Parameter ranges
RANGE_SHORT_EMA = (8, 40)            # inclusive
RANGE_LONG_EMA  = (30, 200)          # inclusive
RANGE_RSI_PER   = (10, 21)
RANGE_RSI_BUY_MIN = (45.0, 55.0)
RANGE_RSI_BUY_MAX = (60.0, 75.0)
RANGE_RSI_SELL_MAX = (45.0, 55.0)
RANGE_ADX_PERIOD = (10, 21)
RANGE_ADX_MIN = (18.0, 35.0)
RANGE_ATR_PERIOD = (10, 21)
RANGE_ATR_MULT = (2.0, 5.0)

# ===========================
# Parsing & CSV schema
# ===========================

NETPL_RE = re.compile(r"Net P/L \(USDT\):\s*([\-0-9\.,]+)\s*\(\s*([\-0-9\.]+)%\s*\)")
MM_RE    = re.compile(r"Mark-to-market:\s*([0-9\.,]+)\s*USDT", re.IGNORECASE)
FINAL_USDT_RE = re.compile(r"Final USDT:\s*([0-9\.,]+)")
FINAL_BTC_RE  = re.compile(r"Final BTC:\s*([0-9\.\-eE]+)")
TRADES_RE     = re.compile(r"Trades made:\s*([0-9]+)")

FIELDNAMES = [
    "timestamp","symbol","interval","simulate_from","start_balance","end_in",
    "roi_percent","net_pl_usdt","mark_to_market","final_usdt","final_btc","trades",
    # strategy knobs
    "short_ema","long_ema","rsi_period","rsi_buy_min","rsi_buy_max","rsi_sell_max",
    "adx_period","adx_min","atr_period","atr_mult","trailing_stop",
    "htf_enabled","htf_interval","htf_ema","htf_mode",
    # exec/fees
    "taker_fee","maker_fee","bnb_discount","assume_maker","slippage_bps","min_notional","cooldown_bars",
    # dedup
    "combo_key"
]

# ===========================
# Helpers
# ===========================

def ensure_results_file(path: str):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, FIELDNAMES).writeheader()

def load_results(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows

def write_sorted_results(path: str, rows: list):
    def safe_float(v, default=-1e12):
        try: return float(v)
        except Exception: return default
    rows_sorted = sorted(rows, key=lambda r: safe_float(r.get("roi_percent")), reverse=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDNAMES)
        w.writeheader()
        for row in rows_sorted:
            w.writerow(row)
    os.replace(tmp, path)
    return rows_sorted

def fflt(x, nd=6):
    return f"{float(x):.{nd}f}"

def combo_key_from_params(symbol, interval, simulate_from, start_balance, end_in, params: dict) -> str:
    parts = [
        symbol, interval, simulate_from, fflt(start_balance, 2), end_in,
        fflt(TAKER_FEE, 6), fflt(MAKER_FEE, 6), str(BNB_DISCOUNT), str(ASSUME_MAKER),
        str(SLIPPAGE_BPS), fflt(MIN_NOTIONAL, 2), str(COOLDOWN_BARS),
        # strategy
        str(params["short_ema"]), str(params["long_ema"]), str(params["rsi_period"]),
        fflt(params["rsi_buy_min"], 3), fflt(params["rsi_buy_max"], 3), fflt(params["rsi_sell_max"], 3),
        str(params["adx_period"]), fflt(params["adx_min"], 3),
        str(params["atr_period"]), fflt(params["atr_mult"], 3),
        str(params["trailing_stop"]),
        str(params["htf_enabled"]),
        (HTF_INTERVAL if params["htf_enabled"] else ""),
        (str(HTF_EMA) if params["htf_enabled"] else ""),
        (HTF_MODE if params["htf_enabled"] else "")
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()

def combo_key_from_row(row: dict) -> str:
    if row.get("combo_key"):
        return row["combo_key"]
    parts = [
        row.get("symbol",""), row.get("interval",""), row.get("simulate_from",""), fflt(row.get("start_balance","0"), 2), row.get("end_in",""),
        fflt(row.get("taker_fee","0"), 6), fflt(row.get("maker_fee","0"), 6), row.get("bnb_discount",""), row.get("assume_maker",""),
        row.get("slippage_bps",""), fflt(row.get("min_notional","0"), 2), row.get("cooldown_bars",""),
        row.get("short_ema",""), row.get("long_ema",""), row.get("rsi_period",""),
        fflt(row.get("rsi_buy_min","0"), 3), fflt(row.get("rsi_buy_max","0"), 3), fflt(row.get("rsi_sell_max","0"), 3),
        row.get("adx_period",""), fflt(row.get("adx_min","0"), 3),
        row.get("atr_period",""), fflt(row.get("atr_mult","0"), 3),
        row.get("trailing_stop",""),
        row.get("htf_enabled",""),
        row.get("htf_interval","") if row.get("htf_enabled","") in ("True","true","1") else "",
        row.get("htf_ema","") if row.get("htf_enabled","") in ("True","true","1") else "",
        row.get("htf_mode","") if row.get("htf_enabled","") in ("True","true","1") else "",
    ]
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()

def rand_int(lo, hi): return random.randint(lo, hi)
def rand_float(lo, hi, nd=2): return round(random.uniform(lo, hi), nd)

def sample_params():
    while True:
        short_ema = rand_int(*RANGE_SHORT_EMA)
        long_ema  = rand_int(*RANGE_LONG_EMA)
        if short_ema >= long_ema: continue
        rsi_period = rand_int(*RANGE_RSI_PER)
        rsi_buy_min = rand_float(*RANGE_RSI_BUY_MIN, nd=1)
        rsi_buy_max = rand_float(*RANGE_RSI_BUY_MAX, nd=1)
        if rsi_buy_min > rsi_buy_max: continue
        rsi_sell_max = rand_float(*RANGE_RSI_SELL_MAX, nd=1)
        adx_period = rand_int(*RANGE_ADX_PERIOD)
        adx_min = rand_float(*RANGE_ADX_MIN, nd=1)
        atr_period = rand_int(*RANGE_ATR_PERIOD)
        atr_mult = rand_float(*RANGE_ATR_MULT, nd=1)
        trailing = USE_TRAILING if random.random() < 0.7 else (not USE_TRAILING)
        htf_enabled = USE_HTF if random.random() < 0.7 else (not USE_HTF)
        return {
            "short_ema": short_ema, "long_ema": long_ema,
            "rsi_period": rsi_period,
            "rsi_buy_min": rsi_buy_min, "rsi_buy_max": rsi_buy_max, "rsi_sell_max": rsi_sell_max,
            "adx_period": adx_period, "adx_min": adx_min,
            "atr_period": atr_period, "atr_mult": atr_mult,
            "trailing_stop": trailing,
            "htf_enabled": htf_enabled,
            "htf_interval": HTF_INTERVAL, "htf_ema": HTF_EMA, "htf_mode": HTF_MODE,
        }

def build_cmd(symbol, interval, simulate_from, start_balance, end_in, params: dict):
    cmd = [
        PYTHON, BOT_SCRIPT,
        "--symbol", symbol,
        "--interval", interval,
        "--simulate", simulate_from,  # <-- 2024-onward date plugged in here
        "--start-balance", str(start_balance),
        "--end-in", end_in,
        "--taker-fee", str(TAKER_FEE),
        "--maker-fee", str(MAKER_FEE),
        "--slippage-bps", str(SLIPPAGE_BPS),
        "--min-notional", str(MIN_NOTIONAL),
        "--cooldown-bars", str(COOLDOWN_BARS),
        "--short-ema", str(params["short_ema"]),
        "--long-ema", str(params["long_ema"]),
        "--rsi-period", str(params["rsi_period"]),
        "--rsi-buy-min", str(params["rsi_buy_min"]),
        "--rsi-buy-max", str(params["rsi_buy_max"]),
        "--rsi-sell-max", str(params["rsi_sell_max"]),
        "--adx-period", str(params["adx_period"]),
        "--adx-min", str(params["adx_min"]),
        "--atr-period", str(params["atr_period"]),
        "--atr-mult", str(params["atr_mult"]),
        "--no-cache-save",
    ]
    if params["trailing_stop"]:
        cmd.append("--trailing-stop")
    if params["htf_enabled"]:
        cmd += ["--htf-interval", params["htf_interval"], "--htf-ema", str(params["htf_ema"]), "--htf-mode", params["htf_mode"]]
    else:
        cmd.append("--no-htf")
    if BNB_DISCOUNT: cmd.append("--bnb-discount")
    if ASSUME_MAKER: cmd.append("--assume-maker")
    return cmd

def run_bot(cmd: list):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return out.returncode, out.stdout + "\n" + out.stderr
    except Exception as e:
        return 999, f"[runner] exception: {e!r}"

def parse_metrics(text: str):
    metrics = {"roi_percent": float("-inf"), "net_pl_usdt": None, "mark_to_market": None,
               "final_usdt": None, "final_btc": None, "trades": None}
    m = NETPL_RE.search(text)
    if m:
        pnl_str, roi_str = m.groups()
        try: metrics["net_pl_usdt"] = float(pnl_str.replace(",", "")); 
        except: pass
        try: metrics["roi_percent"] = float(roi_str)
        except: pass
    m = MM_RE.search(text)
    if m:
        try: metrics["mark_to_market"] = float(m.group(1).replace(",", ""))
        except: pass
    m = FINAL_USDT_RE.search(text)
    if m:
        try: metrics["final_usdt"] = float(m.group(1).replace(",", ""))
        except: pass
    m = FINAL_BTC_RE.search(text)
    if m:
        try: metrics["final_btc"] = float(m.group(1))
        except: pass
    m = TRADES_RE.search(text)
    if m:
        try: metrics["trades"] = int(m.group(1))
        except: pass
    return metrics

def append_result(path: str, row: dict):
    rows = load_results(path)
    rows.append(row)
    return write_sorted_results(path, rows)

def preview_top(rows_sorted, n=KEEP_TOP_PREVIEW):
    print("\n==== Leaderboard (top {}) ====".format(n))
    for i, r in enumerate(rows_sorted[:n], 1):
        try: roi = float(r.get("roi_percent","-inf"))
        except: roi = float("-inf")
        print(f"{i:2d}. ROI {roi:>7.2f}% | P/L {r.get('net_pl_usdt','NA'):>10} "
              f"| short={r.get('short_ema')} long={r.get('long_ema')} "
              f"| rsi=({r.get('rsi_buy_min')}-{r.get('rsi_buy_max')})/{r.get('rsi_sell_max')} "
              f"| adx>={r.get('adx_min')} atrx{r.get('atr_mult')} "
              f"| trail={r.get('trailing_stop')} htf={r.get('htf_enabled')}")

# ===========================
# Main (2024-onward, dedup)
# ===========================

def main():
    ap = argparse.ArgumentParser(description="Parameter Hunter v3 — 2024-onward sims + dedup")
    ap.add_argument("--simulate-from", help="Explicit start date (yyyy-mm-dd or dd.mm.yyyy). Defaults to Jan 1 of --from-year.")
    ap.add_argument("--from-year", type=int, default=DEFAULT_FROM_YEAR, help="Start at Jan 1 of this year (default: 2024).")
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL)
    ap.add_argument("--interval", default=DEFAULT_INTERVAL)
    ap.add_argument("--start-balance", type=float, default=DEFAULT_START_BALANCE)
    ap.add_argument("--end-in", choices=["fiat","btc"], default=DEFAULT_END_IN)
    args = ap.parse_args()

    simulate_from = args.simulate_from or f"{args.from_year:04d}-01-01"
    symbol = args.symbol.upper()
    interval = args.interval
    start_balance = float(args.start_balance)
    end_in = args.end_in

    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    if not os.path.exists(BOT_SCRIPT):
        print(f"[!] {BOT_SCRIPT} not found.")
        sys.exit(1)

    ensure_results_file(RESULTS_FILE)

    # Build tried set from existing results
    tried_keys = set()
    existing = load_results(RESULTS_FILE)
    for row in existing:
        tried_keys.add(combo_key_from_row(row))
    print(f"[i] Using simulate_from={simulate_from} (2024-onward ✅)")
    print(f"[i] Loaded {len(existing)} rows from '{RESULTS_FILE}'. Already tried: {len(tried_keys)}")

    # graceful exit
    def handle_sig(sig, frame):
        print("\n[!] Caught signal, exiting cleanly.")
        sys.exit(0)
    signal.signal(signal.SIGINT, handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_sig)

    iter_idx = 0
    while True:
        iter_idx += 1

        # sample until unique
        attempts = 0
        while True:
            attempts += 1
            params = sample_params()
            key = combo_key_from_params(symbol, interval, simulate_from, start_balance, end_in, params)
            if key not in tried_keys:
                break
            if attempts % 100 == 0:
                print(f"[{iter_idx}] {attempts} collisions… still hunting fresh combos.")
            if attempts >= MAX_SAMPLING_ATTEMPTS:
                print(f"[!] Hit {MAX_SAMPLING_ATTEMPTS} collisions. Widen your param ranges.")
                attempts = 0  # keep trying gently

        cmd = build_cmd(symbol, interval, simulate_from, start_balance, end_in, params)
        t0 = time.time()
        rc, text = run_bot(cmd)
        elapsed = time.time() - t0

        if rc != 0:
            print(f"[{iter_idx}] run failed rc={rc} | cmd: {shlex.join(cmd)}")
            print(text[-1200:])
            time.sleep(SLEEP_BETWEEN_RUNS)
            continue

        metrics = parse_metrics(text)
        ts = datetime.utcnow().isoformat(timespec="seconds") + "Z"

        row = {
            "timestamp": ts,
            "symbol": symbol,
            "interval": interval,
            "simulate_from": simulate_from,
            "start_balance": start_balance,
            "end_in": end_in,
            "roi_percent": metrics["roi_percent"],
            "net_pl_usdt": metrics["net_pl_usdt"],
            "mark_to_market": metrics["mark_to_market"],
            "final_usdt": metrics["final_usdt"],
            "final_btc": metrics["final_btc"],
            "trades": metrics["trades"],
            "short_ema": params["short_ema"],
            "long_ema": params["long_ema"],
            "rsi_period": params["rsi_period"],
            "rsi_buy_min": params["rsi_buy_min"],
            "rsi_buy_max": params["rsi_buy_max"],
            "rsi_sell_max": params["rsi_sell_max"],
            "adx_period": params["adx_period"],
            "adx_min": params["adx_min"],
            "atr_period": params["atr_period"],
            "atr_mult": params["atr_mult"],
            "trailing_stop": params["trailing_stop"],
            "htf_enabled": params["htf_enabled"],
            "htf_interval": params["htf_interval"] if params["htf_enabled"] else "",
            "htf_ema": params["htf_ema"] if params["htf_enabled"] else "",
            "htf_mode": params["htf_mode"] if params["htf_enabled"] else "",
            "taker_fee": TAKER_FEE,
            "maker_fee": MAKER_FEE,
            "bnb_discount": BNB_DISCOUNT,
            "assume_maker": ASSUME_MAKER,
            "slippage_bps": SLIPPAGE_BPS,
            "min_notional": MIN_NOTIONAL,
            "cooldown_bars": COOLDOWN_BARS,
            "combo_key": key,
        }

        tried_keys.add(key)
        rows_sorted = append_result(RESULTS_FILE, row)

        print(f"[{iter_idx}] rc=0, {elapsed:.1f}s | ROI={row['roi_percent']:.2f}% "
              f"| PL={row['net_pl_usdt']} | short={row['short_ema']}, long={row['long_ema']}, "
              f"rsi=({row['rsi_buy_min']}-{row['rsi_buy_max']})/{row['rsi_sell_max']}, "
              f"adx>={row['adx_min']}, atrx{row['atr_mult']}, trail={row['trailing_stop']}, htf={row['htf_enabled']}")

        preview_top(rows_sorted, KEEP_TOP_PREVIEW)
        time.sleep(SLEEP_BETWEEN_RUNS)

if __name__ == "__main__":
    main()

