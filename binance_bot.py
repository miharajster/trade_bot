#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binance Spot Trading Bot — EMA/RSI/ADX + ATR Trailing Stop + HTF Regime + Walk-Forward Optimization

Features
- Auto-downloads Binance klines via public REST (no API key) + on-disk caching
- Strategy: fast/slow EMA crossover + RSI band + ADX trend filter
- Optional ATR×N trailing stop
- Optional higher-timeframe (HTF) 200-EMA regime filter
- Fees (maker/taker), optional BNB 25% fee discount, slippage (bps), min-notional, cooldown bars
- Walk-Forward Optimization (WFO): grid search on in-sample, trade out-of-sample
- Console progress with live USDT/BTC readout
- End state: --end-in fiat|btc

Quick start
  pip install pandas numpy requests tqdm
  python binance_bot.py --simulate 2024-01-01 --interval 5m --start-balance 10 \
    --wfo-is 5000 --wfo-oos 1000 \
    --grid-short 12,20,30 --grid-long 36,60,90 \
    --grid-rsi-buy-min 48,50 --grid-rsi-buy-max 66,68,70 \
    --grid-rsi-sell-max 48,50 --grid-adx-min 20,25 \
    --adx-period 14 --atr-period 14 --atr-mult 3 --trailing-stop \
    --cooldown-bars 12 --min-notional 10 --slippage-bps 2 \
    --htf-interval 1h --htf-ema 200 --htf-mode above \
    --end-in fiat --bnb-discount
"""

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

BINANCE_API_URL = "https://api.binance.com/api/v3/klines"

# interval -> milliseconds per bar
INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
}

# ---------- utils

def parse_date(s: str) -> dt.datetime:
    for fmt in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise ValueError("Use dd.mm.yyyy or yyyy-mm-dd")

def parse_int_grid(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]

def parse_float_grid(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_jsonl(path: str) -> pd.DataFrame:
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            s=line.strip()
            if not s: continue
            o=json.loads(s)
            if "time" in o:
                ts = pd.to_datetime(int(o["time"]),unit="ms") if isinstance(o["time"],(int,float)) else pd.to_datetime(o["time"])
                rows.append({"time":ts,"open":float(o["open"]),"high":float(o["high"]),
                             "low":float(o["low"]),"close":float(o["close"]), "volume":float(o.get("volume",0))})
            elif "t" in o:
                rows.append({"time":pd.to_datetime(int(o["t"]),unit="ms"),"open":float(o["o"]),
                             "high":float(o["h"]),"low":float(o["l"]),"close":float(o["c"]), "volume":float(o.get("v",0))})
    if not rows: raise ValueError("No rows parsed from JSONL.")
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)

def maybe_resample(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Resample base 1m data to higher intervals. Uses 'min'/'h' (no deprecated aliases)."""
    if interval == "1m":
        return df
    rule_map = {
        "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
        "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
        "1d": "1D",
    }
    rule = rule_map.get(interval, "1min")
    ohlc = (
        df.set_index("time")
          .resample(rule)
          .agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
          .dropna(subset=["close"])
          .reset_index()
    )
    return ohlc

# ---------- downloader

def estimate_pages(start_ms: int, end_ms: int, interval_ms: int, page_limit:int=1000) -> int:
    # number of 1000-bar pages we expect to pull
    bars_total = 0
    if end_ms > start_ms:
        bars_total = (end_ms - start_ms) // interval_ms
        if (end_ms - start_ms) % interval_ms:
            bars_total += 1
    return max(1, math.ceil(bars_total / page_limit))

def fetch_klines(symbol:str, interval:str, start:dt.datetime,
                 end:Optional[dt.datetime]=None, sleep_s:float=0.12, progress=True)->pd.DataFrame:
    if interval not in INTERVAL_MS:
        raise ValueError("Unsupported interval")
    start_ms = int(start.replace(tzinfo=dt.timezone.utc).timestamp()*1000)
    end_dt   = end or dt.datetime.now(dt.timezone.utc)
    end_ms   = int(end_dt.timestamp()*1000)
    interval_ms = INTERVAL_MS[interval]

    pages = estimate_pages(start_ms, end_ms, interval_ms, 1000)
    session = requests.Session()
    rows=[]; pbar=tqdm(total=pages, desc="Downloading", dynamic_ncols=True) if progress else None
    cur = start_ms
    while cur < end_ms:
        r = session.get(BINANCE_API_URL, params={
            "symbol":symbol.upper(),"interval":interval,"startTime":cur,"limit":1000
        }, timeout=30)
        if r.status_code != 200:
            time.sleep(0.5)
            r = session.get(BINANCE_API_URL, params={
                "symbol":symbol.upper(),"interval":interval,"startTime":cur,"limit":1000
            }, timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        data = r.json()
        if not data: break

        for k in data:
            rows.append({
                "time": pd.to_datetime(int(k[0]),unit="ms"),
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
                "close": float(k[4]), "volume": float(k[5]),
            })

        last_close = int(data[-1][6])  # closeTime
        nxt = last_close + 1
        if nxt <= cur: nxt = cur + interval_ms
        cur = nxt

        if pbar: pbar.update(1)
        time.sleep(sleep_s)
        if cur >= end_ms: break

    if pbar: pbar.close()
    if not rows: raise ValueError("No klines downloaded")
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)

# ---------- indicators

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi_series(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    up = pd.Series(np.where(delta>0, delta, 0.0), index=prices.index)
    dn = pd.Series(np.where(delta<0, -delta, 0.0), index=prices.index)
    up_ewm = up.ewm(alpha=1/period, adjust=False).mean()
    dn_ewm = dn.ewm(alpha=1/period, adjust=False).mean().replace(0.0, 1e-12)
    rs = up_ewm / dn_ewm
    return 100 - (100/(1+rs))

def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"]  - prev_close).abs()
    ], axis=1).max(axis=1)

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = true_range(df)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up_move   = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm  = np.where((up_move>down_move) & (up_move>0), up_move, 0.0)
    minus_dm = np.where((down_move>up_move) & (down_move>0), down_move, 0.0)
    atr_ = atr(df, period)
    plus_di  = pd.Series(100 * (pd.Series(plus_dm).ewm(alpha=1/period, adjust=False).mean() / atr_.replace(0,1e-12)), index=df.index)
    minus_di = pd.Series(100 * (pd.Series(minus_dm).ewm(alpha=1/period, adjust=False).mean() / atr_.replace(0,1e-12)), index=df.index)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0,1e-12)
    return dx.ewm(alpha=1/period, adjust=False).mean()

def compute_htf_ema(df: pd.DataFrame, htf: str, period: int) -> pd.Series:
    """Compute HTF EMA(period) and align forward to base tf."""
    rule_map = {
        "15m": "15min", "30m": "30min",
        "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "12h": "12h",
        "1d": "1D",
    }
    rule = rule_map.get(htf)
    if not rule: raise ValueError("Unsupported --htf-interval")
    h = df.set_index("time").resample(rule)["close"].last().dropna()
    h_ema = ema(h, period)
    aligned = h_ema.reindex(df.set_index("time").index, method="ffill").reset_index(drop=True)
    return aligned

# ---------- strategy

class StrategyParams:
    __slots__ = (
        "short_ema","long_ema","rsi_period","rsi_buy_min","rsi_buy_max","rsi_sell_max",
        "adx_period","adx_min","atr_period","atr_mult","use_trailing",
        "use_htf","htf_interval","htf_ema_period","htf_mode"
    )
    def __init__(self, short_ema:int, long_ema:int, rsi_period:int,
                 rsi_buy_min:float, rsi_buy_max:float, rsi_sell_max:float,
                 adx_period:int, adx_min:float,
                 atr_period:int, atr_mult:float, use_trailing:bool,
                 use_htf:bool, htf_interval:str, htf_ema_period:int, htf_mode:str):
        if short_ema >= long_ema:
            raise ValueError("short EMA must be < long EMA")
        self.short_ema=short_ema; self.long_ema=long_ema
        self.rsi_period=rsi_period
        self.rsi_buy_min=rsi_buy_min; self.rsi_buy_max=rsi_buy_max; self.rsi_sell_max=rsi_sell_max
        self.adx_period=adx_period; self.adx_min=adx_min
        self.atr_period=atr_period; self.atr_mult=atr_mult; self.use_trailing=use_trailing
        self.use_htf=use_htf; self.htf_interval=htf_interval; self.htf_ema_period=htf_ema_period; self.htf_mode=htf_mode

def compute_indicators(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    out=df.copy()
    out["EMA_s"]=ema(out["close"], p.short_ema)
    out["EMA_l"]=ema(out["close"], p.long_ema)
    out["RSI"]=rsi_series(out["close"], p.rsi_period)
    out["ADX"]=adx(out, p.adx_period)
    out["ATR"]=atr(out, p.atr_period)
    # crossover events
    out["bull"]=(out["EMA_s"]>out["EMA_l"]) & (out["EMA_s"].shift(1)<=out["EMA_l"].shift(1))
    out["bear"]=(out["EMA_s"]<out["EMA_l"]) & (out["EMA_s"].shift(1)>=out["EMA_l"].shift(1))
    # HTF regime filter
    if p.use_htf:
        out["HTF_EMA"]=compute_htf_ema(out[["time","close"]].copy(), p.htf_interval, p.htf_ema_period)
        out["HTF_OK"] = (out["close"] >= out["HTF_EMA"]) if p.htf_mode=="above" else (out["HTF_EMA"].diff() > 0)
    else:
        out["HTF_OK"]=True
    return out

def buy_signal(row: pd.Series, p: StrategyParams, in_pos: bool)->bool:
    if in_pos: return False
    if any(np.isnan([row.EMA_s,row.EMA_l,row.RSI,row.ADX])): return False
    if not row.bull: return False
    if not (p.rsi_buy_min <= row.RSI <= p.rsi_buy_max): return False
    if row.ADX < p.adx_min: return False
    if not bool(row.HTF_OK): return False
    return row.close >= max(row.EMA_s, row.EMA_l)

def sell_signal(row: pd.Series, p: StrategyParams, in_pos: bool, trailing_stop: Optional[float])->bool:
    if not in_pos: return False
    if any(np.isnan([row.EMA_s,row.EMA_l,row.RSI,row.ADX])): return False
    if trailing_stop is not None and row.close <= trailing_stop: return True
    if row.bear: return True
    if row.RSI < p.rsi_sell_max: return True
    return False

# ---------- backtester

class Backtester:
    def __init__(self, df: pd.DataFrame, params: StrategyParams,
                 start_balance: float=10000.0, taker_fee: float=0.001, maker_fee: float=0.001,
                 bnb_discount: bool=False, assume_maker: bool=False, qty_precision:int=6,
                 min_notional: float=10.0, cooldown_bars:int=10, end_in:str="fiat",
                 slippage_bps:int=0):
        self.df=compute_indicators(df, params)
        self.p=params
        self.usdt=float(start_balance); self.btc=0.0
        # fee after optional BNB discount (25%)
        self.taker=taker_fee*(0.75 if bnb_discount else 1.0)
        self.maker=maker_fee*(0.75 if bnb_discount else 1.0)
        self.assume_maker=assume_maker
        self.qprec=qty_precision; self.min_notional=min_notional
        self.cooldown=cooldown_bars; self.end_in=end_in
        self.slip = abs(slippage_bps)/10_000.0
        self.trades: List[Dict[str,Any]]=[]
        self._last_trade_idx=-10**9
        self._in_pos=False; self._trail=None; self._entry_price=None

    def fee(self)->float: return self.maker if self.assume_maker else self.taker
    def _can(self,i:int)->bool: return (i-self._last_trade_idx) >= self.cooldown

    def _buy_all(self, px:float, atr_val: float, t:pd.Timestamp, i:int):
        if not self._can(i) or self.usdt < self.min_notional: return
        px_eff = px * (1 + self.slip)
        fee_usdt = self.usdt * self.fee()
        usable = self.usdt - fee_usdt
        qty = round(usable / px_eff, self.qprec)
        if qty <= 0: return
        self.trades.append({"time":t,"side":"BUY","price":px_eff,"qty":qty})
        self.btc += qty
        self.usdt = 0.0
        self._last_trade_idx=i
        self._in_pos=True; self._entry_price=px_eff
        self._trail = (px_eff - self.p.atr_mult*atr_val) if (self.p.use_trailing and not np.isnan(atr_val)) else None

    def _sell_all(self, px:float, t:pd.Timestamp, i:int):
        if not self._can(i) or self.btc*px < self.min_notional: return
        px_eff = px * (1 - self.slip)
        gross = self.btc * px_eff
        fee_usdt = gross * self.fee()
        net = gross - fee_usdt
        qty = self.btc
        self.trades.append({"time":t,"side":"SELL","price":px_eff,"qty":qty})
        self.btc=0.0; self.usdt += net
        self._last_trade_idx=i
        self._in_pos=False; self._trail=None; self._entry_price=None

    def run(self, show_progress=True)->Dict[str,Any]:
        it=self.df.itertuples(index=False)
        total=len(self.df)
        if show_progress: it=tqdm(it,total=total,desc="Simulating",dynamic_ncols=True)
        last_px=None; last_t=None
        for i,row in enumerate(it):
            last_px=row.close; last_t=row.time
            # update trailing stop
            if self._in_pos and self.p.use_trailing and not np.isnan(row.ATR):
                new_stop = row.close - self.p.atr_mult*row.ATR
                if self._trail is None or new_stop > self._trail:
                    self._trail = new_stop

            if buy_signal(row,self.p,self._in_pos):
                self._buy_all(row.close, row.ATR if not np.isnan(row.ATR) else 0.0, row.time, i)
            elif sell_signal(row,self.p,self._in_pos,self._trail):
                self._sell_all(row.close, row.time, i)

            if show_progress and i % 400 == 0:
                mark=self.usdt + (self.btc*row.close if self.btc>0 else 0.0)
                it.set_postfix({"USDT":f"{self.usdt:,.2f}","BTC":f"{self.btc:.6f}","Px":f"{row.close:,.2f}"})

        # end state
        if last_px is not None and last_t is not None:
            if self.end_in=="fiat" and self.btc>0: self._sell_all(last_px,last_t,total)
            if self.end_in=="btc"  and self.btc==0 and self.usdt>=self.min_notional:
                atr_val = float(self.df.iloc[-1]["ATR"]) if not np.isnan(self.df.iloc[-1]["ATR"]) else 0.0
                self._buy_all(last_px, atr_val, last_t, total)

        return {"final_fiat":self.usdt,"final_btc":self.btc,"trades":self.trades,"bars":total,
                "last_price":float(last_px) if last_px is not None else None, "last_time":last_t}

# ---------- WFO

def simulate_is(df_is: pd.DataFrame, p: StrategyParams, fee:float, cooldown:int, slip:float) -> float:
    """Return mark-to-market starting from 1.0 USDT (min_notional ignored for comparability)."""
    dfi = compute_indicators(df_is, p)
    usdt=1.0; btc=0.0; last_trade=-10**9
    in_pos=False; trail=None; last_px=None
    for i,row in enumerate(dfi.itertuples(index=False)):
        last_px=row.close
        # trailing update
        if in_pos and p.use_trailing and not np.isnan(row.ATR):
            new_stop = row.close - p.atr_mult*row.ATR
            if trail is None or new_stop>trail: trail=new_stop
        can = (i-last_trade)>=cooldown
        if buy_signal(row,p,in_pos) and can:
            px_eff = row.close*(1+slip)
            fee_usdt=usdt*fee; usable=usdt-fee_usdt
            qty = usable/px_eff
            if qty>0:
                btc += qty; usdt = 0.0; last_trade=i; in_pos=True
                trail = row.close - p.atr_mult*(row.ATR if not np.isnan(row.ATR) else 0.0) if p.use_trailing else None
        elif sell_signal(row,p,in_pos,trail) and can:
            px_eff = row.close*(1-slip)
            gross = btc*px_eff; net=gross - gross*fee
            usdt += net; btc=0.0; last_trade=i; in_pos=False; trail=None
    return usdt + btc*(last_px if last_px is not None else 0.0)

def walk_forward(df: pd.DataFrame,
                 start_balance: float, fee:float, assume_maker:bool, qty_precision:int,
                 min_notional: float, cooldown_bars:int, end_in:str, slip:float,
                 base_p: StrategyParams,
                 grid_short: List[int], grid_long: List[int],
                 grid_bmin: List[float], grid_bmax: List[float],
                 grid_smax: List[float], grid_adx_min: List[float],
                 is_bars: int, oos_bars: int) -> Dict[str,Any]:
    usdt=start_balance; btc=0.0; trades=[]
    total=len(df)
    # warm-up to have indicators available
    idx = max(base_p.long_ema, base_p.rsi_period, base_p.adx_period, base_p.atr_period) + 5
    if idx < is_bars: idx = is_bars
    pbar=tqdm(total=max(0,total-idx), desc="WFO", dynamic_ncols=True)
    last_px=None; last_t=None; last_trade_idx=-10**9; in_pos=False; trail=None

    while idx < total:
        is_start=max(0, idx - is_bars)
        is_end=idx
        oos_end=min(total, idx + oos_bars)
        df_is = df.iloc[is_start:is_end].copy()
        df_oos = df.iloc[is_end:oos_end].copy()
        if df_oos.empty: break

        # grid search on IS
        best=None; score=-1.0
        for s in grid_short:
            for l in grid_long:
                if s>=l: continue
                for bmin in grid_bmin:
                    for bmax in grid_bmax:
                        if bmin>bmax: continue
                        for smax in grid_smax:
                            for adxmin in grid_adx_min:
                                p = StrategyParams(
                                    s,l,base_p.rsi_period,bmin,bmax,smax,
                                    base_p.adx_period, adxmin,
                                    base_p.atr_period, base_p.atr_mult, base_p.use_trailing,
                                    base_p.use_htf, base_p.htf_interval, base_p.htf_ema_period, base_p.htf_mode
                                )
                                sc = simulate_is(df_is, p, fee=fee, cooldown=cooldown_bars, slip=slip)
                                if sc>score: score=sc; best=p

        # trade OOS with best params
        dfo = compute_indicators(df_oos, best)
        for j,row in enumerate(dfo.itertuples(index=False)):
            i_global = is_end + j
            last_px=row.close; last_t=row.time
            # trailing update
            if in_pos and best.use_trailing and not np.isnan(row.ATR):
                new_stop = row.close - best.atr_mult*row.ATR
                if trail is None or new_stop>trail: trail=new_stop
            can = (i_global - last_trade_idx) >= cooldown_bars
            if buy_signal(row,best,in_pos) and can:
                if usdt >= min_notional:
                    px_eff=row.close*(1+slip)
                    fee_usdt=usdt*fee; usable=usdt-fee_usdt
                    qty = round(usable/px_eff, qty_precision)
                    if qty>0:
                        trades.append({"time":row.time,"side":"BUY","price":px_eff,"qty":qty})
                        btc += qty; usdt = 0.0; in_pos=True; last_trade_idx=i_global
                        trail = row.close - best.atr_mult*(row.ATR if not np.isnan(row.ATR) else 0.0) if best.use_trailing else None
            elif sell_signal(row,best,in_pos,trail) and can:
                if btc*row.close >= min_notional and btc>0:
                    px_eff=row.close*(1-slip)
                    gross = btc*px_eff; net=gross - gross*fee
                    qty=btc
                    trades.append({"time":row.time,"side":"SELL","price":px_eff,"qty":qty})
                    btc=0.0; usdt += net; in_pos=False; last_trade_idx=i_global; trail=None

        step=len(df_oos); idx += step; pbar.update(step)

    pbar.close()
    if last_px is not None and last_t is not None:
        if end_in=="fiat" and btc>0:
            px_eff=last_px*(1-slip); gross=btc*px_eff; net=gross - gross*fee
            trades.append({"time":last_t,"side":"SELL","price":px_eff,"qty":btc})
            btc=0.0; usdt+=net
        elif end_in=="btc" and btc==0 and usdt>=min_notional:
            px_eff=last_px*(1+slip); fee_usdt=usdt*fee; usable=usdt-fee_usdt
            qty=round(usable/px_eff, 6)
            if qty>0:
                trades.append({"time":last_t,"side":"BUY","price":px_eff,"qty":qty})
                btc += qty; usdt = 0.0

    return {"final_fiat":usdt,"final_btc":btc,"trades":trades,"bars":total,"last_price":last_px,"last_time":last_t}

# ---------- main

def main():
    ap=argparse.ArgumentParser(description="Binance Spot Bot — EMA/RSI/ADX + ATR TS + HTF + WFO")
    ap.add_argument("--symbol",default="BTCUSDT")
    ap.add_argument("--interval",default="5m",choices=list(INTERVAL_MS.keys()))
    ap.add_argument("--simulate",required=True,help="dd.mm.yyyy or yyyy-mm-dd")
    ap.add_argument("--data-file")
    ap.add_argument("--cache-dir",default=".cache")
    ap.add_argument("--start-balance",type=float,default=100.0)

    # fees / execution
    ap.add_argument("--taker-fee",type=float,default=0.001)
    ap.add_argument("--maker-fee",type=float,default=0.001)
    ap.add_argument("--bnb-discount",action="store_true", help="Apply 25% spot fee discount (BNB)")
    ap.add_argument("--assume-maker",dest="assume_maker",action="store_true", help="Assume maker fills instead of taker")
    ap.add_argument("--qty-precision",type=int,default=6)
    ap.add_argument("--min-notional",type=float,default=10.0)
    ap.add_argument("--cooldown-bars",type=int,default=10)
    ap.add_argument("--slippage-bps",type=int,default=0, help="Per-trade slippage in basis points")
    ap.add_argument("--end-in",choices=["fiat","btc"],default="fiat")

    # strategy core
    ap.add_argument("--short-ema",type=int,default=20)
    ap.add_argument("--long-ema",type=int,default=60)
    ap.add_argument("--rsi-period",type=int,default=14)
    ap.add_argument("--rsi-buy-min",type=float,default=50.0)
    ap.add_argument("--rsi-buy-max",type=float,default=68.0)
    ap.add_argument("--rsi-sell-max",type=float,default=50.0)
    ap.add_argument("--adx-period",type=int,default=14)
    ap.add_argument("--adx-min",type=float,default=25.0)
    ap.add_argument("--atr-period",type=int,default=14)
    ap.add_argument("--atr-mult",type=float,default=3.0)
    ap.add_argument("--trailing-stop",action="store_true", help="Enable ATR trailing stop")

    # higher timeframe regime filter
    ap.add_argument("--htf-interval",default="1h",choices=["15m","30m","1h","2h","4h","6h","12h","1d"])
    ap.add_argument("--htf-ema",type=int,default=200)
    ap.add_argument("--htf-mode",choices=["above","slope"],default="above")
    ap.add_argument("--no-htf",action="store_true")

    # WFO
    ap.add_argument("--wfo-is",type=int,default=0,help="in-sample bars (0 disables WFO)")
    ap.add_argument("--wfo-oos",type=int,default=0,help="out-of-sample bars")
    ap.add_argument("--grid-short",type=str,default="12,20,30")
    ap.add_argument("--grid-long",type=str,default="36,60,90")
    ap.add_argument("--grid-rsi-buy-min",type=str,default="48,50")
    ap.add_argument("--grid-rsi-buy-max",type=str,default="66,68,70")
    ap.add_argument("--grid-rsi-sell-max",type=str,default="48,50")
    ap.add_argument("--grid-adx-min",type=str,default="20,25")
    ap.add_argument("--no-cache-save",action="store_true")
    args=ap.parse_args()

    symbol=args.symbol.upper(); interval=args.interval; start_dt=parse_date(args.simulate)

    # load / download
    df=None
    if args.data_file and os.path.exists(args.data_file):
        print(f"[i] Loading local: {args.data_file}")
        df=load_jsonl(args.data_file)
    if df is None:
        ensure_dir(args.cache_dir)
        today=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        cache=os.path.join(args.cache_dir, f"{symbol}_{interval}_{start_dt.strftime('%Y-%m-%d')}_to_{today}.jsonl")
        if os.path.exists(cache):
            print(f"[i] Loading cache: {cache}")
            df=load_jsonl(cache)
        else:
            print(f"[i] Downloading {symbol} {interval} from {start_dt.date()}…")
            df=fetch_klines(symbol, interval, start_dt)
            if not args.no_cache_save:
                rows=[{"time":int(pd.Timestamp(r.time).timestamp()*1000),
                       "open":r.open,"high":r.high,"low":r.low,"close":r.close,"volume":r.volume}
                      for r in df.itertuples(index=False)]
                write_jsonl(cache, rows)

    df=df.sort_values("time").reset_index(drop=True)
    df=df[df["time"]>=pd.Timestamp(start_dt)].reset_index(drop=True)
    if df.empty:
        print("[!] No data after start date."); sys.exit(1)
    df=maybe_resample(df, interval)

    base_params = StrategyParams(
        short_ema=args.short_ema, long_ema=args.long_ema, rsi_period=args.rsi_period,
        rsi_buy_min=args.rsi_buy_min, rsi_buy_max=args.rsi_buy_max, rsi_sell_max=args.rsi_sell_max,
        adx_period=args.adx_period, adx_min=args.adx_min,
        atr_period=args.atr_period, atr_mult=args.atr_mult, use_trailing=args.trailing_stop,
        use_htf=not args.no_htf, htf_interval=args.htf_interval, htf_ema_period=args.htf_ema, htf_mode=args.htf_mode
    )

    # ----- WFO path
    if args.wfo_is>0 and args.wfo_oos>0:
        grid_short = parse_int_grid(args.grid_short)
        grid_long  = parse_int_grid(args.grid_long)
        grid_bmin  = parse_float_grid(args.grid_rsi_buy_min)
        grid_bmax  = parse_float_grid(args.grid_rsi_buy_max)
        grid_smax  = parse_float_grid(args.grid_rsi_sell_max)
        grid_adx   = parse_float_grid(args.grid_adx_min)

        print(f"[i] WFO on | IS={args.wfo_is} | OOS={args.wfo_oos} | grid={len(grid_short)}x{len(grid_long)}x{len(grid_bmin)}x{len(grid_bmax)}x{len(grid_smax)}x{len(grid_adx)}")
        fee_used = (args.maker_fee if args.assume_maker else args.taker_fee) * (0.75 if args.bnb_discount else 1.0)
        res = walk_forward(
            df=df,
            start_balance=args.start_balance,
            fee=fee_used,
            assume_maker=args.assume_maker,
            qty_precision=args.qty_precision,
            min_notional=args.min_notional,
            cooldown_bars=args.cooldown_bars,
            end_in=args.end_in,
            slip=abs(args.slippage_bps)/10_000.0,
            base_p=base_params,
            grid_short=grid_short, grid_long=grid_long,
            grid_bmin=grid_bmin, grid_bmax=grid_bmax,
            grid_smax=grid_smax, grid_adx_min=grid_adx,
            is_bars=args.wfo_is, oos_bars=args.wfo_oos
        )
        last_px=res["last_price"]; mark = res["final_fiat"] + (res["final_btc"]*last_px if last_px else 0.0)
        print("\n=== WFO Simulation Result ===")
        print(f"Symbol:         {symbol}")
        print(f"Interval:       {interval}")
        print(f"Bars tested:    {res['bars']}")
        print(f"Final USDT:     {res['final_fiat']:,.2f}")
        print(f"Final BTC:      {res['final_btc']:.8f}")
        if last_px:
            print(f"Mark-to-market: {mark:,.2f} USDT  (Px={last_px:,.2f})")
            print(f"Net P/L (USDT): {mark-args.start_balance:,.2f}  ({((mark/args.start_balance)-1)*100:.2f}%)")
        if res["trades"]:
            print("\nLast 5 trades:")
            for t in res["trades"][-5:]:
                print(f"  {t['time']}  {t['side']:>4}  {t['qty']} @ {t['price']:,.2f}")
        return

    # ----- fixed-params path
    print(f"[i] Fixed backtest | shortEMA={args.short_ema} longEMA={args.long_ema} "
          f"RSI=({args.rsi_buy_min}-{args.rsi_buy_max})/{args.rsi_sell_max} ADX>={args.adx_min} "
          f"{'HTF ON' if not args.no_htf else 'HTF OFF'} | ATRx{args.atr_mult if args.trailing_stop else 0} TS")
    bt=Backtester(
        df=df, params=base_params, start_balance=args.start_balance,
        taker_fee=args.taker_fee, maker_fee=args.maker_fee, bnb_discount=args.bnb_discount,
        assume_maker=args.assume_maker, qty_precision=args.qty_precision,
        min_notional=args.min_notional, cooldown_bars=args.cooldown_bars,
        end_in=args.end_in, slippage_bps=args.slippage_bps
    )
    res=bt.run(show_progress=True)
    last_px=res["last_price"]; mark = res["final_fiat"] + (res["final_btc"]*last_px if last_px else 0.0)
    print("\n=== Simulation Result ===")
    print(f"Symbol:         {symbol}")
    print(f"Interval:       {interval}")
    print(f"Bars tested:    {res['bars']}")
    print(f"Trades made:    {len(res['trades'])}")
    print(f"Final USDT:     {res['final_fiat']:,.2f}")
    print(f"Final BTC:      {res['final_btc']:.8f}")
    if last_px:
        print(f"Mark-to-market: {mark:,.2f} USDT  (Px={last_px:,.2f})")
        print(f"Net P/L (USDT): {mark-args.start_balance:,.2f}  ({((mark/args.start_balance)-1)*100:.2f}%)")
    if res["trades"]:
        print("\nLast 5 trades:")
        for t in res["trades"][-5:]:
            print(f"  {t['time']}  {t['side']:>4}  {t['qty']} @ {t['price']:,.2f}")

if __name__=="__main__":
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    main()

