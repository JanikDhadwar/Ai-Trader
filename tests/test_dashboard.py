import http.client
import json
import sys
import threading
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dashboard


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = dashboard.DashboardServer((dashboard.HOST, 0), dashboard.DashboardHandler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, method="GET", host=None):
        connection = http.client.HTTPConnection(dashboard.HOST, self.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, headers={"Host": host or f"localhost:{self.port}"})
        response = connection.getresponse()
        return response.status, response.read()

    def test_only_this_computer_can_connect(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page_and_state_match_the_paper_account(self):
        self.assertEqual(self.request("/")[0], 200)
        status, body = self.request("/api/state")
        self.assertEqual(status, 200)
        state = json.loads(body)
        account = json.loads(dashboard.PAPER_ACCOUNT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(state["as_of"], account["last_processed_date"])
        self.assertEqual(state["dates"][-1], account["last_processed_date"])
        self.assertEqual(state["equity"], account["current_equity"])
        self.assertEqual(len(state["dates"]), len(state["spy"]))
        self.assertEqual(len(state["trades"]), account["winning_trades"] + account["losing_trades"])

    def test_other_hosts_paths_and_methods_are_refused(self):
        self.assertEqual(self.request("/api/state", host="example.com")[0], 403)
        self.assertEqual(self.request("/../data/SPY.csv")[0], 404)
        self.assertEqual(self.request("/api/state", method="POST")[0], 501)

    def test_completed_trades_pairs_buys_with_sells(self):
        trades = pd.DataFrame([
            {"date": "2026-01-02", "side": "BUY", "price": 10.0, "notional": 99.0, "transaction_cost": 1.0, "realized_pnl": 0.0},
            {"date": "2026-01-05", "side": "SELL", "price": 11.0, "notional": 108.9, "transaction_cost": 1.0, "realized_pnl": 7.9},
            {"date": "2026-01-06", "side": "BUY", "price": 11.0, "notional": 106.0, "transaction_cost": 1.0, "realized_pnl": 0.0},
        ])
        completed = dashboard.completed_trades(trades)
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["sold"], "2026-01-05")
        self.assertAlmostEqual(completed[0]["return"], 0.079)


if __name__ == "__main__":
    unittest.main()
