"""Offline test of pause/resume and the retry limit. No API keys needed."""
from types import SimpleNamespace

from langgraph.types import Command
import pytest
from pydantic import ValidationError

from agent import nodes, schemas
from agent.graph import build_graph


def test_pause_resume_and_retry_limit(monkeypatch):
    fake = {
        schemas.Clarity: schemas.Clarity(is_clear=False, questions=["Which kind?"]),
        schemas.SearchPlan: schemas.SearchPlan(titles=["Engineer"], location="Austin", country="us"),
        schemas.BatchTags: schemas.BatchTags(jobs=[schemas.JobTags(id="0", relevant=True, skills=["Postgres"])]),
        schemas.Narrative: schemas.Narrative(summary="s", suggested_title="t",
                                             outlook="Competitive", outlook_reason="r"),
    }
    job = {"id": "1", "title": "Engineer", "company": "A", "location": "Austin", "description": "",
           "salary_min": 100000, "salary_max": 120000, "salary_currency": "USD",
           "salary_period": "YEAR", "predicted": False, "created": "2026-12-01"}
    llm = SimpleNamespace(bind_tools=lambda tools: SimpleNamespace(invoke=lambda p: SimpleNamespace(tool_calls=[])))
    monkeypatch.setattr(nodes, "ask", lambda schema, prompt: fake[schema])
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda args: [job]))

    graph, config = build_graph(), {"configurable": {"thread_id": "t"}}
    assert "__interrupt__" in graph.invoke({"request": "Engineer, Texas"}, config)
    result = graph.invoke(Command(resume="software, Austin"), config)
    assert result["retries"] == 2
    assert len(result["postings"]) == 1
    assert result["brief"]["top_skills"] == ["postgresql"]
    assert "USD 110,000 - 110,000 a year (median 110,000)" == result["brief"]["salary_band"]


def test_annual_salary_converts_periods_and_skips_predicted_values():
    hourly = {"salary_min": 50, "salary_max": 50, "salary_period": "HOUR", "predicted": False}
    monthly = {"salary_min": 5000, "salary_max": 5000, "salary_period": "MONTH", "predicted": False}
    predicted = {**monthly, "predicted": True}

    assert nodes.annual_salary(hourly) == 104000
    assert nodes.annual_salary(monthly) == 60000
    assert nodes.annual_salary(predicted) is None
    assert nodes.annual_salary({"salary_min": float("nan"), "salary_max": 50000,
                                "salary_period": "year"}) is None


def test_empty_search_writes_zero_posting_brief(monkeypatch):
    fake = {
        schemas.Clarity: schemas.Clarity(is_clear=True),
        schemas.SearchPlan: schemas.SearchPlan(titles=["Engineer"], location="Austin", country="us"),
    }
    llm = SimpleNamespace(bind_tools=lambda tools: SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(tool_calls=[])))
    monkeypatch.setattr(nodes, "ask", lambda schema, prompt: fake[schema])
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda args: []))

    graph, config = build_graph(), {"configurable": {"thread_id": "empty"}}
    result = graph.invoke({"request": "Engineer, Austin"}, config)

    assert result["brief"]["salary_disclosure_rate"] == 0
    assert result["brief"]["salary_median"] is None
    assert result["brief"]["questions_asked"] == []


def test_currency_mismatch_never_mixes_or_converts_pay():
    job = {
        "id": "1", "title": "Engineer", "company": "A", "location": "Austin",
        "salary_min": 100000, "salary_max": 120000, "salary_currency": "USD",
        "salary_period": "YEAR", "salary_text": "$100k-$120k", "predicted": False,
    }
    state = {
        "postings": [job],
        "plan": {"titles": ["Engineer"], "country": "us", "currency": "GBP"},
        "analysis_tags": {"0": {"id": "0", "relevant": True, "skills": []}},
    }

    stats = nodes.analyse(state)["stats"]

    assert stats["currency_supported"] is False
    assert stats["salaried"] == 0
    assert stats["disclosed"] == 1
    assert stats["disclosure_rate"] == 1


def test_missing_salary_is_not_counted_as_disclosed_pay():
    job = {"id": "1", "title": "Engineer", "company": "A", "location": "Austin"}
    state = {
        "postings": [job],
        "plan": {"titles": ["Engineer"], "country": "us", "currency": ""},
        "analysis_tags": {"0": {"id": "0", "relevant": True, "skills": []}},
    }

    stats = nodes.analyse(state)["stats"]

    assert stats["disclosed"] == 0
    assert stats["disclosure_rate"] == 0
    assert stats["quartiles"] == []


def test_fetch_preserves_plan_search_controls_and_catches_planning_failure(monkeypatch):
    plan = {
        "titles": ["Engineer"], "location": "Austin", "country": "us",
        "seniority": "Senior", "work_mode": "onsite", "max_days_old": 7,
    }
    captured = []

    class FailingLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            raise RuntimeError("planner unavailable")

    monkeypatch.setattr(nodes, "get_llm", lambda: FailingLLM())
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(
        invoke=lambda args: captured.append(args) or []
    ))

    result = nodes.fetch({"plan": plan, "retries": 0, "postings": [], "errors": []})

    assert result["postings"] == []
    assert "planner unavailable" in result["errors"][0]


def test_fetch_tool_call_only_overrides_title(monkeypatch):
    plan = {
        "titles": ["Engineer"], "location": "Austin", "country": "us",
        "seniority": "Senior", "work_mode": "onsite", "max_days_old": 7,
    }
    captured = []

    class PlanningLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            return SimpleNamespace(tool_calls=[{
                "args": {
                    "title": "Software Engineer",
                    "location": "Seattle",
                    "country": "gb",
                    "seniority": "",
                    "work_mode": "remote",
                    "max_days_old": 30,
                }
            }])

    monkeypatch.setattr(nodes, "get_llm", lambda: PlanningLLM())
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(
        invoke=lambda args: captured.append(args) or []
    ))

    nodes.fetch({"plan": plan, "retries": 0, "postings": [], "errors": []})

    assert captured == [{
        "title": "Software Engineer",
        "location": "Austin",
        "country": "us",
        "seniority": "Senior",
        "work_mode": "onsite",
        "max_days_old": 7,
    }]


def test_fetch_keeps_postings_beyond_200(monkeypatch):
    llm = SimpleNamespace(bind_tools=lambda tools: SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(tool_calls=[])))
    jobs = [{
        "id": str(i), "title": f"Engineer {i}", "company": "A", "location": "Austin",
        "description": "",
    } for i in range(225)]
    plan = {"titles": ["Engineer"], "location": "Austin", "country": "us", "seniority": "",
            "work_mode": "any", "max_days_old": 30}
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda args: jobs))

    result = nodes.fetch({"plan": plan, "retries": 0, "postings": [], "errors": []})

    assert len(result["postings"]) == 225
    assert result["errors"] == []


def test_search_plan_target_defaults_to_30_and_controls_relevant_threshold():
    plan = schemas.SearchPlan(titles=["Engineer"], location="Austin", country="us")
    assert plan.target_postings == 30

    state = {
        "plan": schemas.SearchPlan(
            titles=["Engineer"], location="Austin", country="us", target_postings=3
        ).model_dump(),
        "postings": [{}] * 20,
        "analysis_tags": {
            "0": {"id": "0", "relevant": True, "skills": []},
            "1": {"id": "1", "relevant": True, "skills": []},
            "2": {"id": "2", "relevant": True, "skills": []},
            "3": {"id": "3", "relevant": False, "skills": []},
        },
        "retries": 0,
    }

    assert nodes.enough({**state, "analysis_tags": {
        **state["analysis_tags"],
        "2": {"id": "2", "relevant": False, "skills": []},
    }}) == "broaden"
    assert nodes.enough(state) == "analyse"
    assert nodes.enough({**state, "retries": nodes.MAX_RETRIES}) == "analyse"


def test_send_batches_cap_description_text():
    postings = [{
        "id": str(i), "title": "Engineer", "description": "x" * (nodes.MAX_DESCRIPTION_CHARS + 10)
    } for i in range(nodes.BATCH + 1)]
    sends = nodes.dispatch_batches({"postings": postings, "plan": {"titles": ["Engineer"]}})

    assert len(sends) == 2
    assert all(len(job["text"]) <= nodes.MAX_DESCRIPTION_CHARS
               for send in sends for job in send.arg["batch"])


def test_ask_retries_malformed_structured_output(monkeypatch):
    calls = []

    def invoke(prompt):
        calls.append(prompt)
        return {"unexpected": "shape"}

    llm = SimpleNamespace(with_structured_output=lambda schema: SimpleNamespace(invoke=invoke))
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)

    with pytest.raises(ValidationError):
        nodes.ask(schemas.Clarity, "test")
    assert len(calls) == 3


def test_vague_request_without_llm_questions_gets_fallback_prompt(monkeypatch):
    monkeypatch.setattr(nodes, "ask", lambda schema, prompt: schemas.Clarity(
        is_clear=False, questions=[]))

    result = nodes.check_clarity({"request": "Engineer"})

    assert result["questions"] == ["What role and location should I search for?"]


def test_vague_answer_is_forwarded_to_search_planner(monkeypatch):
    plan = schemas.SearchPlan(
        titles=["Engineer"], location="Austin", country="us", assumptions=["Assumed software engineer"]
    )
    prompts = []

    def fake_ask(schema, prompt):
        prompts.append(prompt)
        return plan

    monkeypatch.setattr(nodes, "ask", fake_ask)
    result = nodes.make_plan({
        "request": "Engineer, Texas",
        "questions": ["Which kind of engineer?"],
        "answers": "whatever",
    })

    assert "whatever" in prompts[0]
    assert result["plan"]["assumptions"] == ["Assumed software engineer"]


def test_parallel_tag_batches_join_before_analysis(monkeypatch):
    batch_calls = []
    tagged_ids = []
    jobs = [{
        "id": str(i), "title": "Engineer", "company": f"Company {i}", "location": "Austin",
        "description": "Python and SQL",
    } for i in range(225)]
    plan = schemas.SearchPlan(
        titles=["Engineer"], location="Austin", country="us", target_postings=len(jobs)
    )
    narrative = schemas.Narrative(summary="Market summary", suggested_title="Engineer",
                                  outlook="Competitive", outlook_reason="Many postings")

    def fake_ask(schema, prompt):
        if schema is schemas.Clarity:
            return schemas.Clarity(is_clear=True)
        if schema is schemas.SearchPlan:
            return plan
        if schema is schemas.BatchTags:
            import json
            batch_calls.append(1)
            rows = json.loads(prompt.split("Jobs: ", 1)[1])
            tagged_ids.extend(row["id"] for row in rows)
            return schemas.BatchTags(jobs=[
                schemas.JobTags(id=row["id"], relevant=True, skills=["Python"]) for row in rows
            ])
        return narrative

    llm = SimpleNamespace(bind_tools=lambda tools: SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(tool_calls=[])))
    monkeypatch.setattr(nodes, "ask", fake_ask)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda args: jobs))

    result = build_graph().invoke(
        {"request": "Engineer, Austin"},
        {"configurable": {"thread_id": "parallel-batches"}},
    )

    assert len(batch_calls) == 12
    assert len(tagged_ids) == len(set(tagged_ids)) == len(jobs)
    assert len(result["postings"]) == len(jobs)
    assert result["stats"]["relevant"] == len(jobs)
    assert result["brief"]["top_skills"] == ["python"]
    assert result["brief"]["insights"][0]["postings"] == len(jobs)


def test_broadening_tags_only_new_postings(monkeypatch):
    jobs = [{
        "id": str(i), "title": "Engineer", "company": f"Company {i}", "location": "Austin",
        "description": "Python",
    } for i in range(3)]
    search_calls = []
    tagged_ids = []
    plan = schemas.SearchPlan(
        titles=["Engineer"], location="Austin", country="us", target_postings=3
    )
    narrative = schemas.Narrative(summary="Market summary", suggested_title="Engineer",
                                  outlook="Competitive", outlook_reason="Many postings")

    def fake_ask(schema, prompt):
        if schema is schemas.Clarity:
            return schemas.Clarity(is_clear=True)
        if schema is schemas.SearchPlan:
            return plan
        if schema is schemas.BatchTags:
            import json
            rows = json.loads(prompt.split("Jobs: ", 1)[1])
            tagged_ids.extend(row["id"] for row in rows)
            return schemas.BatchTags(jobs=[
                schemas.JobTags(id=row["id"], relevant=True, skills=["Python"]) for row in rows
            ])
        return narrative

    llm = SimpleNamespace(bind_tools=lambda tools: SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(tool_calls=[])))

    def search(args):
        search_calls.append(args)
        return jobs[:2] if len(search_calls) == 1 else jobs

    monkeypatch.setattr(nodes, "ask", fake_ask)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=search))

    result = build_graph().invoke(
        {"request": "Engineer, Austin"},
        {"configurable": {"thread_id": "new-postings-only"}},
    )

    assert len(search_calls) == 2
    assert len(tagged_ids) == len(set(tagged_ids)) == 3
    assert result["retries"] == 1
    assert result["stats"]["relevant"] == 3
