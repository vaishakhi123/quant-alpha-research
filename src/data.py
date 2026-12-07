"""Download and cache daily prices (yfinance) and Fama-French factors (Ken French library)."""
import io
import time
import urllib.request
import zipfile

import pandas as pd
import yfinance as yf

from .config import BENCHMARK, DATA_DIR, END, START, TICKERS

PRICES_FILE = DATA_DIR / "prices.parquet"
FF_FILE = DATA_DIR / "ff5_mom_daily.parquet"
FF_URLS = {
    "ff5": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
}


def _download_one(ticker: str, retries: int = 3) -> pd.DataFrame | None:
    for attempt in range(retries):
        try:
            df = yf.download(ticker, start=START, end=END, auto_adjust=True,
                             progress=False, threads=False)
            if not df.empty:
                df.columns = df.columns.get_level_values(0)
                return df[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:  # network hiccups / rate limits
            print(f"  {ticker}: {e}")
        time.sleep(1 + attempt)
    return None


def load_prices(refresh: bool = False) -> pd.DataFrame:
    """Long-format OHLCV: index (date, ticker)."""
    if PRICES_FILE.exists() and not refresh:
        return pd.read_parquet(PRICES_FILE)
    DATA_DIR.mkdir(exist_ok=True)
    frames = {}
    for i, t in enumerate(TICKERS + [BENCHMARK]):
        df = _download_one(t)
        if df is None:
            print(f"  skipped {t}")
            continue
        frames[t] = df
        if (i + 1) % 20 == 0:
            print(f"  downloaded {i + 1} tickers")
    px = pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()
    px.to_parquet(PRICES_FILE)
    return px


def _read_french_zip(url: str) -> pd.DataFrame:
    raw = urllib.request.urlopen(url, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip()[:8].isdigit())
    header = lines[start - 1]
    body = [header]
    for l in lines[start:]:
        if not l.strip()[:8].isdigit():
            break
        body.append(l)
    df = pd.read_csv(io.StringIO("\n".join(body)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    return df / 100.0


def load_factors(refresh: bool = False) -> pd.DataFrame | None:
    """Daily Fama-French 5 factors + momentum (decimal returns). None if offline."""
    if FF_FILE.exists() and not refresh:
        return pd.read_parquet(FF_FILE)
    try:
        ff = _read_french_zip(FF_URLS["ff5"]).join(_read_french_zip(FF_URLS["mom"]), how="inner")
        ff.columns = [c if c != "Mom" else "MOM" for c in ff.columns]
        ff.to_parquet(FF_FILE)
        return ff
    except Exception as e:
        print(f"  Fama-French download failed ({e}); factor attribution will be skipped.")
        return None
