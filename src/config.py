"""Central configuration for the research pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

START = "2008-01-01"
END = None  # up to today

# ~100 liquid US large caps across all 11 GICS sectors.
# NOTE: chosen with today's knowledge -> survivorship bias. See README "Limitations".
UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "ADBE", "CRM", "INTC", "AMD", "QCOM",
                   "TXN", "IBM", "AMAT", "MU", "ADI", "INTU"],
    "Communication": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "EA"],
    "ConsumerDisc": ["AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TJX", "BKNG", "F", "GM", "ROST"],
    "ConsumerStaples": ["PG", "KO", "PEP", "WMT", "COST", "MO", "PM", "CL", "MDLZ", "KMB", "GIS"],
    "Healthcare": ["JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "BMY", "AMGN", "GILD",
                   "MDT", "CVS"],
    "Financials": ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "AXP", "SCHW", "USB", "PNC", "MET",
                   "AIG", "TRV"],
    "Industrials": ["CAT", "DE", "HON", "UPS", "BA", "GE", "LMT", "RTX", "MMM", "UNP", "FDX", "EMR"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "OXY", "PSX", "VLO"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP", "EXC"],
    "RealEstate": ["AMT", "PLD", "SPG", "O", "PSA"],
    "Materials": ["LIN", "APD", "SHW", "NEM", "FCX", "DD"],
}
TICKERS = [t for ts in UNIVERSE.values() for t in ts]
SECTOR_OF = {t: s for s, ts in UNIVERSE.items() for t in ts}
BENCHMARK = "SPY"

# Research design
HORIZON = 5               # forecast horizon in trading days (weekly rebalance)
MIN_TRAIN_YEARS = 4       # first out-of-sample prediction after this much history
RETRAIN_EVERY = 26        # retrain models every N rebalance dates (~6 months)
EMBARGO = 1               # extra rebalance periods purged between train and test
QUANTILE = 0.2            # long top 20%, short bottom 20%
COST_BPS = 5.0            # one-way transaction cost in basis points
SEED = 42
