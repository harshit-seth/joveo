import hashlib
import json
import os
import time
from pathlib import Path

import requests
from langchain_core.tools import tool

SEARCH_URL = "https://api.openwebninja.com/jsearch/search-v2"
CACHE_DIR = Path(".cache/jsearch")
CACHE_TTL_SECONDS = 24 * 60 * 60
COUNTRY_CURRENCY = {
    "au": "AUD", "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR",
    "fr": "EUR", "gb": "GBP", "ie": "EUR", "in": "INR", "jp": "JPY",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}


def require_jsearch_api_key() -> str:
    key = os.getenv("OPENWEBNINJA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENWEBNINJA_API_KEY is missing. Add it to your local .env file.")
    return key


@tool
def search_jobs(
    title: str,
    location: str,
    country: str,
    seniority: str = "",
    work_mode: str = "any",
    max_days_old: int = 30,
) -> list[dict]:
    """Search JSearch job postings. location is a city/state, or empty for the whole country."""
    api_key = require_jsearch_api_key()

    if work_mode not in {"any", "remote", "onsite"}:
        raise ValueError("work_mode must be any, remote, or onsite.")
    role = " ".join(part for part in (seniority.strip(), title.strip()) if part)
    query = f"{role} jobs in {location or country}"
    params = {
        "query": query,
        "num_pages": 1,
        "country": country.lower(),
        "date_posted": _date_posted(max_days_old),
    }
    if work_mode == "remote":
        params["work_from_home"] = True
    response = _get(params, api_key)
    data = response.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise RuntimeError("JSearch returned an unexpected response: missing data.jobs.")

    jobs = []
    for row in data["jobs"]:
        if not isinstance(row, dict):
            continue
        title_value = row.get("job_title") or ""
        company = row.get("employer_name") or "Unknown"
        job_location = row.get("job_location") or ", ".join(
            part for part in (row.get("job_city"), row.get("job_state"), row.get("job_country")) if part
        )
        is_remote = row.get("job_is_remote")
        if work_mode == "remote" and is_remote is not True:
            continue
        if work_mode == "onsite" and is_remote is not False:
            continue
        posted = row.get("job_posted_at_datetime_utc") or ""
        currency = COUNTRY_CURRENCY.get((row.get("job_country") or country).lower())
        jobs.append({
            "id": str(row.get("job_id") or f"{title_value}|{company}|{job_location}|{posted}"),
            "title": title_value,
            "company": company,
            "location": job_location,
            "description": row.get("job_description") or "",
            "salary_min": row.get("job_min_salary"),
            "salary_max": row.get("job_max_salary"),
            "salary_currency": currency,
            "salary_period": (row.get("job_salary_period") or "").upper(),
            "salary_text": row.get("job_salary") or row.get("job_salary_string"),
            "predicted": False,
            "created": posted[:10],
            "is_remote": is_remote,
            "job_country": (row.get("job_country") or country).lower(),
        })
    return jobs


def _date_posted(max_days_old: int) -> str:
    if max_days_old <= 1:
        return "today"
    if max_days_old <= 3:
        return "3days"
    if max_days_old <= 7:
        return "week"
    if max_days_old <= 30:
        return "month"
    return "all"


def _get(params: dict, api_key: str) -> dict:
    """GET with backoff on rate limits, server errors and timeouts."""
    cache_key = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()
    cache_path = CACHE_DIR / f"{cache_key}.json"
    if cache_path.exists() and time.time() - cache_path.stat().st_mtime < CACHE_TTL_SECONDS:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                raise ValueError("Cached JSearch response is not an object.")
            return cached
        except (OSError, json.JSONDecodeError, ValueError):
            try:
                cache_path.unlink()
            except OSError:
                pass

    headers = {
        "x-api-key": api_key,
    }
    error = "unknown error"
    for attempt in range(3):
        try:
            res = requests.get(
                SEARCH_URL,
                headers=headers,
                params=params,
                timeout=20,
            )
            if res.status_code == 200:
                body = res.json()
                if not isinstance(body, dict):
                    raise ValueError("unexpected response format")
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(body), encoding="utf-8")
                return body
            else:
                error = f"HTTP {res.status_code}"
                if res.status_code != 429 and res.status_code < 500:
                    break
        except (requests.RequestException, ValueError) as exc:
            error = type(exc).__name__  # Avoid leaking the API key in error output.
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"JSearch failed: {error}")
