from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from execution.cycles import plan_automated_cycle
from execution.logic_library import library_page, preview_logic, save_logic
from execution.logic_reports import import_report
from execution.runs import start_automated_run
from generation.financial_logic import parse_logic
from persistence.database import read_database
from persistence.formula_ideas import list_formula_ideas
from persistence.logic_library import library_path, read_library
from tests.execution import test_idea_planning as fixture

SCOPE = fixture.ACCOUNT


@pytest.fixture
def research(monkeypatch):
    run = fixture.IdeaRunAndBatchTests()
    run.setUp()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    run.paths = SimpleNamespace(database=run.database_path, settings=run.settings_path,
                                environment=run.settings_path.parent / "sample.env")
    run.paths.environment.write_text("WQB_ACCOUNT_SCOPE=" + SCOPE + "\nWQB_SESSION_TOKEN=example\n", encoding="utf8")
    fixture.write_profiles(run.database_path, [dict(p, metric=p["field_id"]) for p in fixture._ALL_REVIEWED])
    yield run
    run.doCleanups()


def claim(**changes):
    return {"name": "周度反转", "hypothesis": "上周涨幅越大，本周相对收益倾向越低。",
            "claim": {"concept": "股价", "behavior": "return", "horizon": 5,
                      "reference": "cross_section", "direction": "negative", "forecast": 5,
                      "condition": None, **changes}}


def test_local_storage_scopes_and_logical_identity(research):
    paths = research.paths
    page = library_page(paths, SCOPE)
    assert len(page["items"]) == 27 and not library_path(paths.database).exists()
    original = paths.database.read_bytes()
    result = save_logic(paths, SCOPE, claim())
    assert result["enabled"]
    with pytest.raises(ValueError, match="logic_duplicate"):
        save_logic(paths, SCOPE, {**claim(concept="收盘价"), "name": "换一个名字"})
    assert not save_logic(paths, SCOPE, claim(concept="客户违约压力"))["enabled"]
    unknown = parse_logic(claim(concept="客户违约压力")).template_id
    assert preview_logic(paths, SCOPE, unknown)["status"] == "unmapped"
    with pytest.raises(ValueError, match="logic_unmapped"):
        save_logic(paths, SCOPE, {"id": unknown, "enabled": True})
    assert not read_library(paths.database, "another-account")
    assert original == paths.database.read_bytes()


def test_frozen_plan_keeps_claim_and_next_pool_uses_switches(research):
    paths = research.paths
    for row in library_page(paths, SCOPE)["items"]:
        save_logic(paths, SCOPE, {"id": row["template_id"], "enabled": False})
    key = save_logic(paths, SCOPE, claim())["id"]
    preview = preview_logic(paths, SCOPE, key)
    assert preview["examples"]
    run = research._prepare_run(100)
    start_automated_run(paths.database, run.run_id, started_at="2026-10-19T00:02:00+00:00")
    def plan():
        return plan_automated_cycle(paths.database, run_id=run.run_id, created_at="2026-10-19T00:03:00+00:00")
    first = plan()
    with read_database(paths.database) as c:
        idea, = list_formula_ideas(c)
        assert idea.template_id == key
        assert idea.field_ids == ("close",)
        assert idea.hypothesis == claim()["hypothesis"]
        assert {s.task.formula for s in first.backtests if s.task.task_id == idea.task_id} == {
            preview["examples"][0]["formula"]}
    save_logic(paths, SCOPE, {"id": key, "enabled": False})
    assert not research._pool().variants
    assert {b.task.task_id for b in plan().backtests} == {b.task.task_id for b in first.backtests}
    save_logic(paths, SCOPE, {"id": key, "enabled": True})
    assert set(research._pool().by_template()) == {key}


def test_target_is_never_an_input_and_invalid_payloads_fail_closed(research):
    first = save_logic(research.paths, SCOPE, claim(forecast=5))["id"]
    second = save_logic(research.paths, SCOPE, claim(forecast=120))["id"]
    assert first != second
    assert preview_logic(research.paths, SCOPE, first) == preview_logic(research.paths, SCOPE, second)
    for bad in (claim(horizon=-5), claim(behavior="price_formula"), claim(direction="other"),
                claim(condition={"field_id": "close"}), claim(forecast=True), claim(expression="rank(close)")):
        with pytest.raises(ValueError, match="console_logic"):
            save_logic(research.paths, SCOPE, bad)
    assert asdict(parse_logic(claim()).claim) == claim()["claim"]


def test_report_import_is_deduplicated_and_does_not_send_local_fields(research, monkeypatch):
    requests = []
    def post(path, key, kind, body):
        assert key == "synthetic-test-key"
        requests.append(path)
        if path == "/files":
            assert body.index(b'name="purpose"') < body.index(b'name="file"')
            assert b"text_recognition" in body and b"3600" in body
            return {"id": "file-api-test"}
        assert path == "/chat/completions" and b"file-api-test" in body
        assert b"WQB_" not in body and b"synthetic-test-key" not in body
        item = {**claim(), "evidence": "test excerpt"}
        items = [item, item, {**claim(concept="新指标"), "evidence": "test"}, {**item, "formula": "bad"}]
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"items": items})}}]}
    monkeypatch.setattr("execution.logic_reports._post", post)
    result = import_report(research.paths, SCOPE, "pdf", b"test")
    assert result == {"added": 2, "unmapped": 1, "invalid": 1, "duplicate": 1}
    with pytest.raises(ValueError, match="report_duplicate"):
        import_report(research.paths, SCOPE, "pdf", b"test", retry=True)
    assert len(requests) == 2
    assert parse_logic(claim()).template_id in research._pool().by_template()


def test_report_failure_no_automatic_repeat(research, monkeypatch):
    calls = []
    def interrupted(*args):
        calls.append(1)
        raise TimeoutError("do not expose this")
    monkeypatch.setattr("execution.logic_reports._post", interrupted)
    for error in ("report_failed", "report_retry_required"):
        with pytest.raises(ValueError, match=error):
            import_report(research.paths, SCOPE, "txt", b"text")
    assert calls == [1] and not read_library(research.paths.database, SCOPE)


def test_later_catalog_mapping_keeps_identity_and_requires_explicit_enable(research, monkeypatch):
    paths = research.paths
    entry = claim(concept="库存周转率", behavior="level", horizon=0)
    added = save_logic(paths, SCOPE, entry)
    key = added["id"]
    assert not added["enabled"]
    assert preview_logic(paths, SCOPE, key)["status"] == "unmapped"
    from persistence.database import open_database
    with open_database(paths.database) as db:
        fixture.install_catalog(db, fields=(*fixture._FIELDS, "inventory_a"))
    fixture.write_profiles(paths.database, [dict(
        fixture.profile_entry("inventory_a", kind="fundamental", scale="ratio"),
        cadence="quarterly", metric="inventory turnover")])
    page = library_page(paths, SCOPE)
    row = next(r for r in page["items"] if r["template_id"] == key)
    assert row["available"] and not row["enabled"]
    assert key not in research._pool().by_template()
    save_logic(paths, SCOPE, {"id": key, "enabled": True})
    assert preview_logic(paths, SCOPE, key)["examples"][0]["fields"] == ["inventory_a"]
    assert research._pool().by_template()[key][0].field_ids == ("inventory_a",)
    synonyms = claim(concept="Inventory Turnover", behavior="level", horizon=0)
    with pytest.raises(ValueError, match="logic_duplicate"):
        save_logic(paths, SCOPE, synonyms)
    monkeypatch.setattr("execution.logic_reports._extract", lambda *_: [{**synonyms, "evidence": "来源一"}])
    assert import_report(paths, SCOPE, "txt", b"synthetic")["duplicate"] == 1
    assert list(read_library(paths.database, SCOPE)) == [key]
    assert library_page(paths, SCOPE)["items"][0]["evidence"] == ["来源一"]


def test_logic_library_works_on_cold_start_without_profile_file(research):
    paths = research.paths
    fixture.field_profiles_path(paths.database).unlink()
    page = library_page(paths, SCOPE)
    reversal = next(item for item in page["items"] if item["template_id"] == "reversal")
    assert reversal["available"]
    assert page["concepts"]
    preview = preview_logic(paths, SCOPE, "reversal")
    assert preview["status"] == "ready"
    assert preview["examples"]
