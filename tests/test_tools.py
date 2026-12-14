from types import SimpleNamespace

import hashlib
import json
import pytest
import requests

from agent import tools


def test_search_jobs_maps_documented_search_v2_results(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    request = {}

    def fake_get(url, *, headers, params, timeout):
        request.update(url=url, headers=headers, params=params, timeout=timeout)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "status": "OK",
                "data": {
                    "jobs": [{
                        "job_id": "job-1",
                        "job_title": "Data Analyst",
                        "employer_name": "Example Co",
                        "job_location": "Bangalore, India",
                        "job_country": "in",
                        "job_description": "SQL and Python",
                        "job_min_salary": 1000000,
                        "job_max_salary": 1200000,
                        "job_salary": "₹10,00,000 - ₹12,00,000 per year",
                        "job_salary_period": "YEAR",
                        "job_is_remote": True,
                        "job_posted_at_datetime_utc": "2026-12-01T10:00:00Z",
                    }]
                },
            },
        )

    monkeypatch.setattr(tools.requests, "get", fake_get)
    jobs = tools.search_jobs.invoke({
        "title": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "seniority": "Senior",
        "work_mode": "remote",
        "max_days_old": 7,
    })

    assert request["url"] == "https://api.openwebninja.com/jsearch/search-v2"
    assert request["headers"]["x-api-key"] == "test-key"
    assert request["params"] == {
        "query": "Senior Data Analyst jobs in Bangalore",
        "num_pages": 1,
        "country": "in",
        "date_posted": "week",
        "work_from_home": True,
    }
    assert jobs == [{
        "id": "job-1",
        "title": "Data Analyst",
        "company": "Example Co",
        "location": "Bangalore, India",
        "description": "SQL and Python",
        "salary_min": 1000000,
        "salary_max": 1200000,
        "salary_currency": "INR",
        "salary_period": "YEAR",
        "salary_text": "₹10,00,000 - ₹12,00,000 per year",
        "predicted": False,
        "created": "2026-12-01",
        "is_remote": True,
        "job_country": "in",
    }]


def test_search_jobs_caches_raw_response(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    calls = []

    def fake_get(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(status_code=200, json=lambda: {"data": {"jobs": []}})

    monkeypatch.setattr(tools.requests, "get", fake_get)
    assert tools._get({"query": "engineer", "num_pages": 1}, "test-key") == {"data": {"jobs": []}}
    assert tools._get({"query": "engineer", "num_pages": 1}, "test-key") == {"data": {"jobs": []}}
    assert len(calls) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_malformed_cache_is_removed_and_response_is_refetched(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    params = {"query": "engineer", "num_pages": 1}
    cache_key = hashlib.sha256(
        json.dumps(params, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cache_path = tmp_path / f"{cache_key}.json"
    cache_path.write_text("{broken", encoding="utf-8")
    calls = []

    monkeypatch.setattr(
        tools.requests,
        "get",
        lambda *args, **kwargs: calls.append(1) or SimpleNamespace(
            status_code=200,
            json=lambda: {"data": {"jobs": []}},
        ),
    )

    assert tools._get(params, "test-key") == {"data": {"jobs": []}}
    assert len(calls) == 1


def test_search_jobs_requires_openwebninja_api_key(monkeypatch):
    monkeypatch.delenv("OPENWEBNINJA_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENWEBNINJA_API_KEY"):
        tools.search_jobs.invoke({
            "title": "Engineer",
            "location": "Austin",
            "country": "us",
        })


def test_jsearch_retries_rate_limit_and_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tools.time, "sleep", lambda _: None)
    responses = [
        SimpleNamespace(status_code=429, json=lambda: {}),
        requests.Timeout(),
        SimpleNamespace(status_code=200, json=lambda: {"data": {"jobs": []}}),
    ]
    calls = []

    def fake_get(*args, **kwargs):
        calls.append(1)
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(tools.requests, "get", fake_get)
    result = tools._get({"query": "engineer", "num_pages": 1}, "test-key")
    assert result == {"data": {"jobs": []}}
    assert len(calls) == 3


def test_search_jobs_rejects_malformed_response(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        tools.requests, "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: {"data": []}),
    )

    with pytest.raises(RuntimeError, match="data.jobs"):
        tools.search_jobs.invoke({"title": "Engineer", "location": "Austin", "country": "us"})


def test_onsite_search_drops_remote_and_unknown_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        tools.requests, "get",
        lambda *args, **kwargs: SimpleNamespace(
            status_code=200,
            json=lambda: {"data": {"jobs": [
                {"job_id": "onsite", "job_title": "Engineer", "employer_name": "A",
                 "job_country": "us", "job_is_remote": False},
                {"job_id": "remote", "job_title": "Engineer", "employer_name": "B",
                 "job_country": "us", "job_is_remote": True},
                {"job_id": "unknown", "job_title": "Engineer", "employer_name": "C",
                 "job_country": "us"},
            ]}},
        ),
    )

    jobs = tools.search_jobs.invoke({
        "title": "Engineer", "location": "Austin", "country": "us", "work_mode": "onsite"
    })

    assert [job["id"] for job in jobs] == ["onsite"]
