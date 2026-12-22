"""Local, read-only web page for the V28 paper account.

Serves http://localhost:8765 to this computer only. It reads the files that the
paper pipeline writes. It never runs the pipeline, changes data or places orders.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from v28_config import (
    PAPER_ACCOUNT_FILE,
    PAPER_EQUITY_FILE,
    PAPER_TRADES_FILE,
    SPY_FILE,
    TRAIN_END,
)


HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PAGE_FILE = Path(__file__).with_name("dashboard.html")


def completed_trades(trades: pd.DataFrame) -> list[dict]:
    """Pair each simulated buy with the sell that closed it."""
    completed = []
    entry = None
    for trade in trades.itertuples(index=False):
        if trade.side == "BUY":
            entry = trade
        elif trade.side == "SELL" and entry is not None:
            cost = entry.notional + entry.transaction_cost
            completed.append({
                "bought": entry.date,
                "sold": trade.date,
                "buy_price": float(entry.price),
                "sell_price": float(trade.price),
                "return": float(trade.realized_pnl / cost),
            })
            entry = None
    return completed


def load_state(
    account_file: Path = PAPER_ACCOUNT_FILE,
    equity_file: Path = PAPER_EQUITY_FILE,
    trades_file: Path = PAPER_TRADES_FILE,
    spy_file: Path = SPY_FILE,
) -> dict:
    account = json.loads(account_file.read_text(encoding="utf-8"))
    equity = pd.read_csv(equity_file, usecols=["date", "current_equity", "position"])
    spy = pd.read_csv(spy_file, usecols=["Date", "Close"]).set_index("Date")["Close"]
    prices = equity["date"].map(spy)
    if prices.isna().any():
        raise RuntimeError("SPY.csv has no price for some paper account dates.")
    trades = pd.read_csv(trades_file) if trades_file.exists() else pd.DataFrame()

    return {
        "as_of": account["last_processed_date"],
        "position": account["position"],
        "equity": account["current_equity"],
        "starting_capital": account["starting_capital"],
        "entry_date": account["entry_date"],
        "entry_price": account["entry_price"],
        "last_price": account["last_market_price"],
        "training_end": TRAIN_END,
        "dates": equity["date"].tolist(),
        "account": equity["current_equity"].tolist(),
        "spy": prices.tolist(),
        "held": equity["position"].tolist(),
        "trades": completed_trades(trades),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        # Refuse other host names so that a website cannot reach this page by
        # pointing its own domain at 127.0.0.1.
        port = self.server.server_address[1]
        if self.headers.get("Host") not in {f"localhost:{port}", f"{HOST}:{port}"}:
            self.send_error(403)
            return

        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE_FILE.read_bytes())
        elif self.path == "/api/state":
            try:
                status, state = 200, load_state()
            except Exception as error:
                # The pipeline may be rewriting a file; the page retries.
                self.log_error("Could not read the paper account: %s", error)
                status, state = 503, {"error": str(error)}
            body = json.dumps(state, allow_nan=False).encode("utf-8")
            self.reply(status, "application/json", body)
        else:
            self.send_error(404)

    def reply(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code="-", size="-") -> None:
        """Keep the console quiet; errors are still logged."""


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let two servers share the port.
    allow_reuse_address = sys.platform != "win32"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = parser.parse_args()

    try:
        server = DashboardServer((HOST, args.port), DashboardHandler)
    except OSError as error:
        sys.exit(
            f"Could not use port {args.port}: {error}\n"
            "The dashboard may already be open. Otherwise choose another port with --port."
        )

    url = f"http://localhost:{args.port}"
    print(f"AI-Trader dashboard: {url}", flush=True)
    print("Only this computer can open it. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
