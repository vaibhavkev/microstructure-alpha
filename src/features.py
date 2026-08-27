"""
Build bar-level microstructure features from tick-level aggregated trades.

Data note: this is TRADE flow, not limit-order-book flow.  Binance publishes
tick-level trades free; its book snapshots are sampled ~every 25s, far too
coarse for short-horizon work.  So the signal here is built from signed
aggressor volume (the Lee-Ready / Kyle strand of the microstructure
literature) rather than from queue imbalance at the touch.  Worth being
precise about, because "order book imbalance" would be a different claim.

Trade sign convention:
  is_buyer_maker == True  -> the BUYER was resting, so the AGGRESSOR SOLD -> -1
  is_buyer_maker == False -> the SELLER was resting, so the AGGRESSOR BOUGHT -> +1
Getting this backwards flips the sign of every result, so it is asserted
against price impact in run_alpha.py rather than trusted.
"""

import numpy as np
import pandas as pd


def load_trades(path):
    df = pd.read_csv(path, usecols=["price", "quantity", "transact_time",
                                    "is_buyer_maker"])
    df["ts"] = pd.to_datetime(df["transact_time"], unit="ms")
    # aggressor sign: +1 buyer-initiated, -1 seller-initiated
    df["sign"] = np.where(df["is_buyer_maker"], -1.0, 1.0)
    df["signed_qty"] = df["sign"] * df["quantity"]
    df["notional"] = df["price"] * df["quantity"]
    return df.set_index("ts").sort_index()


def make_bars(trades, freq="1s"):
    """Aggregate ticks into fixed-time bars.

    A 'mid proxy' is built as the midpoint of the last buyer-initiated and
    last seller-initiated trade price in the bar.  Using the plain last trade
    price instead would bake in BID-ASK BOUNCE: consecutive trades alternate
    between hitting the bid and lifting the offer, which injects negative
    autocorrelation into returns and can manufacture signal that is really
    just the spread oscillating.  The proxy is crude but removes most of it.
    """
    g = trades.resample(freq)

    bars = pd.DataFrame({
        "last":       g["price"].last(),
        "vwap":       g.apply(lambda x: (x["notional"].sum() / x["quantity"].sum())
                              if x["quantity"].sum() > 0 else np.nan),
        "volume":     g["quantity"].sum(),
        "n_trades":   g["price"].count(),
        "signed_vol": g["signed_qty"].sum(),
        "hi":         g["price"].max(),
        "lo":         g["price"].min(),
    })

    buys  = trades[trades["sign"] > 0].resample(freq)["price"].last()
    sells = trades[trades["sign"] < 0].resample(freq)["price"].last()
    bars["last_buy"], bars["last_sell"] = buys, sells
    bars[["last_buy", "last_sell"]] = bars[["last_buy", "last_sell"]].ffill()
    bars["mid"] = (bars["last_buy"] + bars["last_sell"]) / 2
    bars["mid"] = bars["mid"].fillna(bars["last"]).ffill()

    # flag bars where the mid proxy had to be carried forward on either side
    bars["stale_mid"] = (buys.reindex(bars.index).isna()
                         | sells.reindex(bars.index).isna())

    bars = bars[bars["n_trades"] > 0].copy()

    # VWAP is the primary price series.  The mid proxy is ffilled on ~39% of
    # 1s bars, and that staleness smears each move across several bars,
    # manufacturing positive return autocorrelation (+0.110 at lag 1 vs
    # +0.082 for the plain last trade).  Momentum then "predicts" the
    # catch-up, which is an artifact of how the series was built rather than
    # a tradeable effect.  VWAP exists in every bar that has any trade, so it
    # is never carried forward, and volume-weighting damps bid-ask bounce.
    bars["px"] = bars["vwap"].fillna(bars["last"])
    bars["ret"] = np.log(bars["px"]).diff()
    bars["ret_mid"] = np.log(bars["mid"]).diff()
    return bars


def add_features(bars, windows=(5, 30, 120)):
    """Features known at bar close, using only backward-looking windows."""
    f = pd.DataFrame(index=bars.index)

    # --- order flow ---
    f["ofi"] = bars["signed_vol"]
    f["ofi_ratio"] = bars["signed_vol"] / bars["volume"].replace(0, np.nan)
    for w in windows:
        f[f"ofi_{w}"] = bars["signed_vol"].rolling(w).sum()
        # normalise by recent volume: raw OFI is not comparable across regimes
        f[f"ofi_norm_{w}"] = (bars["signed_vol"].rolling(w).sum()
                              / bars["volume"].rolling(w).sum().replace(0, np.nan))

    # --- activity / liquidity ---
    f["trade_intensity"] = bars["n_trades"]
    f["log_volume"] = np.log1p(bars["volume"])
    f["spread_proxy"] = (bars["hi"] - bars["lo"]) / bars["mid"]

    # --- volatility ---
    for w in windows:
        f[f"rv_{w}"] = bars["ret"].rolling(w).std()

    # --- price impact (Kyle's lambda): |return| per unit signed volume ---
    for w in windows:
        num = bars["ret"].abs().rolling(w).mean()
        den = bars["signed_vol"].abs().rolling(w).mean().replace(0, np.nan)
        f[f"kyle_{w}"] = num / den

    # --- short-horizon momentum / reversal ---
    for w in windows:
        f[f"mom_{w}"] = bars["ret"].rolling(w).sum()

    return f


def forward_returns(bars, horizons):
    """Target: forward log return of the mid proxy over k bars.

    Shifted by -k so that row t holds the return realised AFTER t.  Every
    feature at row t uses only data up to t, so there is no lookahead.
    """
    lm = np.log(bars["mid"])
    return pd.DataFrame({f"fwd_{k}": lm.shift(-k) - lm for k in horizons},
                        index=bars.index)


def incremental_ic(df, target, candidate, control):
    """Partial Spearman: does `candidate` predict `target` beyond `control`?

    Rank-transform all three, regress candidate and target on control, then
    correlate the residuals.  Necessary here because order-flow imbalance and
    short-horizon momentum are close to the same quantity measured two ways --
    a raw IC for OFI mostly re-reports the momentum effect.
    """
    from scipy.stats import rankdata
    d = df[[target, candidate, control]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 200:
        return np.nan
    R = {c: rankdata(d[c]) for c in d.columns}
    c0 = R[control] - R[control].mean()
    def resid(v):
        v = v - v.mean()
        return v - c0 * (v @ c0) / (c0 @ c0)
    a, b = resid(R[target]), resid(R[candidate])
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))
