import http.client
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import fastapi  # noqa: F401
    import uvicorn
except ImportError:
    raise unittest.SkipTest("The browser platform is not installed.")


BACKEND = Path(__file__).resolve().parents[1] / "v28-platform" / "backend"


class PlatformAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # An empty repo, so that no test can touch the real paper account.
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        sys.path.insert(0, str(BACKEND))
        cls.addClassCleanup(sys.path.remove, str(BACKEND))
        with mock.patch.dict(os.environ, {"AI_TRADER_REPO": cls.temp.name}):
            from app import main, scheduler, trainer
        cls.scheduler, cls.trainer = scheduler, trainer

        cls.server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=0, log_level="error"))
        thread = threading.Thread(target=cls.server.run)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(setattr, cls.server, "should_exit", True)
        cls.addClassCleanup(scheduler.stop)
        while not cls.server.started:
            if not thread.is_alive():
                raise RuntimeError("The platform did not start.")
            time.sleep(0.05)
        cls.port = cls.server.servers[0].sockets[0].getsockname()[1]

    def request(self, method, path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        self.addCleanup(connection.close)
        connection.request(method, path, headers=headers)
        return connection.getresponse()

    def test_only_local_host_names_are_served(self):
        self.assertEqual(self.request("GET", "/").status, 200)
        self.assertEqual(self.request("GET", "/", Host=f"localhost:{self.port}").status, 200)
        self.assertEqual(self.request("GET", "/", Host="example.com").status, 403)

    def test_other_websites_cannot_change_state(self):
        path = "/api/auto-update/enable"
        for origin in ("https://example.com", "null", "http://localhost:3000"):
            self.assertEqual(self.request("POST", path, Origin=origin).status, 403)
        self.assertFalse(self.scheduler.is_auto_update_enabled())

        own = f"http://127.0.0.1:{self.port}"
        self.assertEqual(self.request("POST", path, Origin=own).status, 200)
        self.assertTrue(self.scheduler.is_auto_update_enabled())
        self.assertEqual(self.request("POST", "/api/auto-update/disable", Origin=own).status, 200)

    def test_other_websites_cannot_read_responses(self):
        response = self.request("GET", "/api/status", Origin="https://example.com")
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
        self.assertEqual(response.getheader("X-Frame-Options"), "DENY")

    def test_nothing_runs_by_itself_by_default(self):
        state = self.scheduler._read_state()
        self.assertFalse(state["auto_update"])
        self.assertFalse(state["closed_market_training_enabled"])
        self.assertFalse(state["day_trading_enabled"])
        self.assertFalse(state["enabled"])

    def test_training_does_not_start_without_a_verified_repo_or_twice(self):
        with mock.patch.object(self.trainer, "train_async") as train:
            self.assertEqual(self.request("POST", "/api/models/train").status, 503)
            with mock.patch("app.repo_bridge.is_connected", return_value=(True, None)), \
                    mock.patch.object(self.trainer, "get_status", return_value={"state": "training"}):
                self.assertEqual(self.request("POST", "/api/models/train").status, 409)
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
