"""Exercise the container's first login without a platform account or host database."""
import json
import threading
import time
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alpha_garden.web import ConsoleServer
from execution.console import ConsolePaths, ConsoleReader
from persistence.database import read_database
from persistence.submitted_sync import require_submitted_baseline
from tests.execution.test_initialization import FakeCatalogClient
from worldquant.alphas import UserAlphaPage
from worldquant.client import WorldQuantRequestError

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = {"email": "research@example.invalid", "password": "synthetic=$secret#123"}


@pytest.fixture
def console(tmp_path):
    paths = ConsolePaths(tmp_path / "test.sqlite3", ROOT / "config/backtest.default.json",
                         ROOT / "config/run.default.json", tmp_path / "test.env")
    server = ConsoleServer(0, ConsoleReader(paths), container=True)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    headers = {"Content-Type": "application/json"}

    def request(path, data=None, **extra):
        with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as client:
            client.request("GET" if data is None else "POST", "/api/" + path,
                           None if data is None else json.dumps(data), {**headers, **extra})
            response = client.getresponse()
            if cookie := response.getheader("Set-Cookie"):
                headers["Cookie"] = cookie.split(";", 1)[0]
            raw = response.read().decode()
            assert ACCOUNT["password"] not in raw and ACCOUNT["email"] not in raw
            return response.status, json.loads(raw)

    def login():
        assert request("login", {"username": "admin", "password": "123123"})[0] == 200
        headers["Idempotency-Key"] = "first-run-synthetic"
        headers["X-Console-Token"] = request("session")[1]["csrf_token"]

    try:
        yield SimpleNamespace(paths=paths, request=request, login=login)
    finally:
        server.shutdown()
        thread.join()
        server.jobs.close()
        server.server_close()


def settled(console):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        _, jobs = console.request("jobs")
        if not jobs["busy"]:
            return jobs["setup"]
        time.sleep(.025)
    pytest.fail("First-run job did not finish")


def test_setup_is_protected_and_starts_no_work_on_page_load(console):
    with patch("worldquant.client.WorldQuantClient.authenticate") as auth:
        assert console.request("setup", ACCOUNT)[0] == 401
        console.login()
        assert console.request("session")[1]["setup_required"]
        for header in ({"Host": "attacker.invalid"}, {"Origin": "http://localhost:5173"},
                       {"X-Console-Token": "wrong"}):
            assert console.request("setup", ACCOUNT, **header)[0] == 403
        assert console.request("jobs", {"kind": "run", "cycles": 1, "mode": "normal"})[0] == 409
        assert console.request("setup", {**ACCOUNT, "password": "test\nWQB_BASE_URL=x"})[0] == 400
        assert console.request("setup", {**ACCOUNT, "endpoint": "http://example.invalid"})[0] == 400
        auth.assert_not_called()
        assert not console.paths.database.exists()
        assert not console.paths.environment.exists()


def test_failed_login_and_incomplete_sync_can_retry_without_overwriting_credentials(console, caplog):
    console.login()
    rejected = WorldQuantRequestError("worldquant_authentication_rejected", status_code=401,
                                     retryable=False, outcome_unknown=False)
    client = FakeCatalogClient(authentication_error=rejected)
    with patch("execution.catalog_sync._default_client_factory", return_value=client), \
            patch("execution.submitted_sync.WorldQuantClient") as provider:
        assert console.request("setup", ACCOUNT)[0] == 202
        assert settled(console)["error"] == "worldquant_authentication_rejected"
        assert not console.paths.environment.exists()
        provider.assert_not_called()

        client.authentication_error = None
        with patch("execution.console_setup.sync_submitted_alphas", return_value=SimpleNamespace(completed=False)):
            assert console.request("setup", ACCOUNT, **{"Idempotency-Key": "second-run-synthetic"})[0] == 202
            assert settled(console)["error"] == "console_setup_pending"
        assert not console.paths.environment.exists()
        assert console.request("session")[1]["setup_required"]

        provider.return_value.fetch_user_alpha_page.return_value = UserAlphaPage(0, (), False)
        assert console.request("setup", ACCOUNT, **{"Idempotency-Key": "third-run-synthetic"})[0] == 202
        assert settled(console)["status"] == "completed"
        session = console.request("session")[1]
        assert session["ready"] and not session["setup_required"]
        with read_database(console.paths.database) as db:
            require_submitted_baseline(db, account_scope=session["account_scope"])
            for table in ("automated_runs", "backtest_tasks", "formal_submission_attempts"):
                assert not db.execute(f"SELECT 1 FROM {table}").fetchone()
        saved = console.paths.environment.read_bytes()
        assert ACCOUNT["password"].encode() in saved
        assert console.request("setup", {**ACCOUNT, "password": "new"})[0] == 403
        assert console.paths.environment.read_bytes() == saved
        assert ACCOUNT["password"] not in caplog.text and ACCOUNT["email"] not in caplog.text
        assert console.request("dashboard/activity")[0] == 200
