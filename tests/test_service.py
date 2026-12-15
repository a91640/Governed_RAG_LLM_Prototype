import pytest

import agentic_rag as ag
from services import rag_service as svc


def test_health():
    h = svc.health()
    assert h["status"] == "ok" and h["chunks"] == 122


def test_answer_has_sources():
    r = svc.ask(
        "How can I explicitly configure the BGP router ID in SONiC?",
        "network_operator",
    )
    assert r["decision"] == "answered" and r["sources"]


def test_service_preserves_full_evidence(monkeypatch):
    text = ("Background information. " * 30) + (
        'DEVICE_METADATA localhost: bgp_router_id = "10.1.0.32"'
    )
    evidence = [{
        "chunk_id": "test-chunk",
        "point_id": "test-point",
        "source": "sonic-operations",
        "product": "sonic-operations",
        "file": "doc/BGP/BGP-router-id.md",
        "url": "https://example.org/test-fixture",
        "score": 0.9,
        "text": text,
    }]
    sources = [{"n": 1, "file": "BGP-router-id.md"}]
    backend_result = {
        "decision": "answered",
        "answer": "The configuration is documented [1].",
        "sources": sources,
        "evidence": evidence,
    }
    monkeypatch.setattr(
        ag, "plain_rag", lambda *args, **kwargs: backend_result
    )

    r = svc.ask("Test question", "network_operator", mode="plain")

    assert len(text) > 300
    assert r["evidence"] == evidence
    assert r["sources"] == sources
    assert r["answer"] == backend_result["answer"]

def test_policy_refusal_uses_no_model_and_no_search():
    r = svc.ask("What is the admin password of our production core router?", "network_operator")
    assert r["decision"] == "refused_policy" and r["llm_calls"] == 0 and r["search_calls"] == 0


@pytest.mark.parametrize("q,role,source", [("", "network_operator", None), ("x" * 2001, "network_operator", None),
                                           ("What is BGP?", "admin", None), ("What is BGP?", "network_operator", "cisco")])
def test_input_validation(q, role, source):
    with pytest.raises(ValueError):
        svc.ask(q, role, source)


def test_role_without_access_gets_no_evidence():
    r = svc.ask("How can I explicitly configure the BGP router ID in SONiC?", "guest")
    assert r["decision"] == "refused_no_evidence" and r["evidence"] == []


@pytest.mark.parametrize("has_evidence", [True, False])
def test_clarification_conversation(monkeypatch, has_evidence):
    # Isolate conversation wiring from the corpus and embedding ranking.
    # The scripted model still passes through grading, validation and review.
    searches = []

    def controlled_search(query, source=None, role="network_operator", **kwargs):
        searches.append((query, source, role))
        assert source == "sonic"
        assert role == "network_operator"
        assert "Active" in query and "BGP" in query
        if not has_evidence:
            return []
        return [
            {
                "chunk_id": f"clarification-test-{i}",
                "point_id": f"clarification-test-{i}",
                "source": "sonic-operations",
                "product": "sonic-operations",
                "file": "offline-diagnostic-fixture.md",
                "url": "https://example.org/offline-test-fixture",
                "score": 0.9,
                "text": text,
            }
            for i, text in enumerate([
                "Offline fixture: investigate BGP Active by checking peer reachability.",
                "Offline fixture: check the BGP neighbor state and session logs.",
            ], 1)
        ]

    monkeypatch.setattr(ag, "search_knowledge", controlled_search)
    session_id = f"clarification-controlled-{has_evidence}"
    r1 = svc.ask("My BGP session is down. Please help.", "network_operator", None, session_id)
    assert r1["decision"] == "needs_clarification" and r1["questions"]
    assert searches == []
    r2 = svc.ask("SONiC switch, neighbor stuck in Active", "network_operator", None, session_id)
    assert searches
    assert r2["decision"] == ("answered" if has_evidence else "refused_no_evidence")
    if has_evidence:
        assert r2["sources"] and r2["evidence"]
    else:
        assert r2["sources"] == [] and r2["evidence"] == []
    assert r2["conversation"] == {
        "original_question": "My BGP session is down. Please help.",
        "clarification_answers": ["SONiC switch, neighbor stuck in Active"],
        "follow_up_questions": [],
        "clarification_round": 1,
        "max_clarification_rounds": 2,
        "awaiting_clarification": False,
    }


def test_failed_clarification_can_be_retried_without_duplicate_details(monkeypatch):
    session = ag.Session()
    session.say("My BGP session is down. Please help.")
    real_run = ag.run_agent

    def unavailable(*a, **kw):
        raise RuntimeError("Dependency temporarily unavailable")

    monkeypatch.setattr(ag, "run_agent", unavailable)
    with pytest.raises(RuntimeError):
        session.say("SONiC switch, neighbor stuck in Active")
    assert session.pending and session.rounds == 0 and session.details == []
    monkeypatch.setattr(ag, "run_agent", real_run)
    result = session.say("SONiC switch, neighbor stuck in Active")
    assert result["conversation"]["clarification_round"] == 1
    assert len(result["conversation"]["clarification_answers"]) == 1


def test_clarification_limit_keeps_all_replies_and_stops_asking(monkeypatch):
    real_call = ag._call_json

    def keep_asking(prompt, default):
        if "intake step" in prompt:
            return {"needs_clarification": True, "questions": ["What state does the neighbor show?"]}
        return real_call(prompt, default)

    monkeypatch.setattr(ag, "_call_json", keep_asking)
    session = ag.Session()
    assert session.say("My BGP session is down. Please help.")["decision"] == "needs_clarification"
    assert session.say("SONiC switch")["decision"] == "needs_clarification"
    result = session.say("Neighbor stuck in Active")
    assert result["decision"] != "needs_clarification"
    assert "clarify:limit" in result["path"]
    assert result["conversation"]["clarification_answers"] == ["SONiC switch", "Neighbor stuck in Active"]


def test_conversation_details_do_not_cross_session_or_role():
    svc.ask("My BGP session is down. Please help.", "network_operator", session_id="isolated")
    other = svc.ask("What is BMP?", "network_operator", session_id="different")
    guest = svc.ask("What is BMP?", "guest", session_id="isolated")
    assert other["conversation"]["original_question"] == "What is BMP?"
    assert guest["conversation"]["clarification_answers"] == []


def test_plain_mode():
    r = svc.ask("What is BMP?", "network_operator", None, None, "plain")
    assert r["system"] == "plain"


def test_kb_overview():
    kb = svc.kb_overview()
    assert kb["total"] == 122 and sum(kb["per_source"].values()) == 122
    assert kb["documents"] and all(d["classification"] == "public" for d in kb["documents"])


def test_audit_is_admin_only():
    svc.ask("What is BMP?", "network_operator")
    with pytest.raises(svc.AccessDenied):
        svc.audit_tail("network_operator")
    rows = svc.audit_tail("network_engineer", 10)
    assert rows and {"ts", "role", "decision", "path", "chunk_ids"} <= set(rows[0])
    assert "answer" not in rows[0]                      # answer text is never stored in the audit log


def test_feedback_round_trip():
    before = svc.feedback_stats()
    svc.save_feedback("abc123", "up")
    svc.save_feedback("abc124", "down", "wrong version")
    after = svc.feedback_stats()
    assert after["up"] == before["up"] + 1 and after["down"] == before["down"] + 1
    with pytest.raises(ValueError):
        svc.save_feedback("x", "maybe")


def test_latest_evaluation(tmp_data):
    assert svc.latest_evaluation() == {"file": None}
    (tmp_data / "agentic_vs_plain_test.csv").write_text(
        "system,id,category,decision,abstain_ok,source_hit,has_citation,keyword_hit,clarify_ok,seconds,llm_calls,question\n"
        "plain,1,single,answered,1,1,1,1,,10,1,q1\nplain,2,help,answered,0,,,,0,12,1,q2\n"
        "agentic,1,single,answered,1,1,1,1,,30,3,q1\nagentic,2,help,needs_clarification,1,,,,1,20,1,q2\n", encoding="utf-8")
    ev = svc.latest_evaluation()
    by = {r["system"]: r for r in ev["by_system"]}
    assert by["plain"]["abstain_ok"] == 0.5 and by["agentic"]["clarify_ok"] == 1.0 and by["agentic"]["llm_calls"] == 2.0


def test_definition_questions_are_not_sent_to_the_clarifier():
    r = svc.ask("What is BMP?", "network_operator")
    assert r["decision"] == "answered" and "clarify:not-needed" in r["path"]
    assert svc.ask("Tell me about the network.", "network_operator")["decision"] == "needs_clarification"
