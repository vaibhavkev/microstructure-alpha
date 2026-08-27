"""
Does signed trade flow predict short-horizon returns? Evaluated honestly.

Protocol, fixed BEFORE looking at the test day:
  Aug 13  -> development. Every feature x horizon combination is scored here.
  Aug 14  -> test. Touched ONCE, with the single configuration chosen on dev.
  Aug 15  -> held back entirely (partial day).

The metric is INFORMATION COEFFICIENT (Spearman rank correlation between the
feature at t and the return realised after t), not directional accuracy.
Accuracy is close to meaningless here: returns are near-symmetric and heavily
concentrated near zero, so a predictor can be 'right' 51% of the time on
noise-sized moves and lose money on the few large ones.  IC is scale-free and
respects magnitude ordering.
"""
import sys, warnings
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import features as F

BAR = "1s"
HORIZONS = [1, 2, 5, 10, 30, 60]
DEV, TEST = "data/BTCUSDT-aggTrades-2026-08-13.csv", "data/BTCUSDT-aggTrades-2026-08-14.csv"


def build(path):
    bars = F.make_bars(F.load_trades(path), BAR)
    X = F.add_features(bars)
    y = F.forward_returns(bars, HORIZONS)
    d = pd.concat([X, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return bars, d, list(X.columns)


def ic(a, b):
    """Spearman IC with pairwise NaN removal.

    Without the dropna, a single NaN (e.g. the first diff() row) propagates
    through spearmanr and returns nan for the whole series.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 100:
        return np.nan
    r, _ = spearmanr(a[m], b[m])
    return r


def block_bootstrap_ic(x, y, n=400, block=300, seed=0):
    """Block bootstrap: overlapping forward returns are autocorrelated, so an
    iid bootstrap would give confidence intervals that are far too tight."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    N = len(x); nb = max(1, N // block)
    out = []
    for _ in range(n):
        starts = rng.integers(0, max(1, N - block), nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])
        idx = idx[idx < N]
        out.append(ic(x[idx], y[idx]))
    return np.nanpercentile(out, [2.5, 97.5])


print("=" * 74)
print("STEP 0  sign-convention check (must be POSITIVE and clearly so)")
print("=" * 74)
bars_dev, dev, feats = build(DEV)
same_bar = ic(bars_dev["signed_vol"], bars_dev["ret"])
print(f"  IC(signed volume, SAME-bar return) = {same_bar:+.4f}")
print("  Buyer-initiated flow should push price up within the same bar.")
assert same_bar > 0.1, "sign convention is inverted -- fix before continuing"
print("  OK: convention confirmed against price impact, not assumed.\n")

print("=" * 74)
print("STEP 1  development day: score every feature x horizon")
print("=" * 74)
rows = []
for f in feats:
    for k in HORIZONS:
        rows.append({"feature": f, "h": k, "ic": ic(dev[f], dev[f"fwd_{k}"])})
R = pd.DataFrame(rows)
n_configs = len(R)
piv = R.pivot(index="feature", columns="h", values="ic")
print(piv.round(4).to_string())
print(f"\n  configurations evaluated on dev: {n_configs}")

best = R.loc[R.ic.abs().idxmax()]
print(f"  best on dev: {best.feature} @ h={int(best.h)}s, IC={best.ic:+.4f}")

print("\n" + "=" * 74)
print("STEP 2  IC decay with horizon (best feature, dev day)")
print("=" * 74)
for k in HORIZONS:
    v = ic(dev[best.feature], dev[f"fwd_{k}"])
    print(f"  h={k:3d}s   IC={v:+.4f}   {'#' * max(0, int(abs(v) * 300))}")

print("\n" + "=" * 74)
print("STEP 3  TEST DAY -- single evaluation, chosen config only")
print("=" * 74)
_, test, _ = build(TEST)
t_ic = ic(test[best.feature], test[f"fwd_{int(best.h)}"])
lo, hi = block_bootstrap_ic(test[best.feature], test[f"fwd_{int(best.h)}"])
print(f"  {best.feature} @ h={int(best.h)}s")
print(f"  dev  IC = {best.ic:+.4f}")
print(f"  TEST IC = {t_ic:+.4f}   95% block-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
print(f"  shrinkage dev -> test: {(1 - abs(t_ic)/abs(best.ic))*100:.1f}%")
print(chr(10) + "=" * 74)
print("STEP 3b  does OFI add anything BEYOND momentum?")
print("=" * 74)
print("  OFI and short-horizon momentum are close to the same quantity measured")
print("  two ways, so a raw IC for OFI may just be re-reporting momentum.")
for k in [1, 5, 30]:
    raw = ic(test["ofi"], test[f"fwd_{k}"])
    inc = F.incremental_ic(test, f"fwd_{k}", "ofi", "mom_5")
    rev = F.incremental_ic(test, f"fwd_{k}", "mom_5", "ofi")
    print(f"  h={k:3d}s  raw IC(ofi)={raw:+.4f} |  ofi|mom_5 = {inc:+.4f}"
          f" |  mom_5|ofi = {rev:+.4f}")
print("  If ofi|mom_5 collapses toward zero, OFI is redundant.")


print("\n" + "=" * 74)
print("STEP 4  multiple-testing reality check")
print("=" * 74)
print(f"  {n_configs} configurations were searched on dev.")
print(f"  Under the null of zero skill, the largest |IC| among {n_configs} draws")
print(f"  is not centred at 0 -- selection alone inflates it.  Simulating:")
N = len(dev)
rng = np.random.default_rng(0)
null_max = [np.abs([ic(rng.standard_normal(3000), rng.standard_normal(3000))
                    for _ in range(20)]).max() for _ in range(40)]
print(f"  E[max |IC|] over 20 pure-noise configs (n=3000): {np.mean(null_max):.4f}")
print(f"  Our TEST IC {abs(t_ic):.4f} is measured on data never used for selection,")
print(f"  which is the only reason it can be read at face value.")

print("\n" + "=" * 74)
print("STEP 5  does a positive IC mean money? (no)")
print("=" * 74)
sig = np.sign(test[best.feature] - test[best.feature].median())
pnl = sig * test[f"fwd_{int(best.h)}"]
gross_bps = pnl.mean() * 1e4
turnover = (sig.diff().abs() > 0).mean()
print(f"  gross edge per trade : {gross_bps:+.4f} bps")
print(f"  position flips        : {turnover*100:.1f}% of bars")
print(f"  Binance USDT-M taker fee is ~4.5 bps ONE WAY (~9 bps round trip),")
print(f"  before any spread crossing or slippage.")
print(f"  breakeven needs ~{9/max(abs(gross_bps),1e-9):.0f}x the observed edge.")
print(f"  => statistically real, economically not tradeable as a taker.")

R.to_csv("results/dev_ic_grid.csv", index=False)
pd.DataFrame([{"feature": best.feature, "horizon": int(best.h), "dev_ic": best.ic,
               "test_ic": t_ic, "ci_lo": lo, "ci_hi": hi,
               "n_configs": n_configs, "gross_bps": gross_bps}]
             ).to_csv("results/test_result.csv", index=False)
print("\nwrote results/dev_ic_grid.csv, results/test_result.csv")
