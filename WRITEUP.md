# Talent Market Scout

## Architecture

The agent uses a typed LangGraph `StateGraph` to move from request clarity, through
optional clarification, search planning, retrieval, analysis, and brief writing.
The graph uses a checkpointer so an interrupted run can resume with
`Command(resume=...)` without repeating the clarity check. JSearch is exposed to
the planning model as a LangChain `@tool`; requests use one result page at a time
and successful responses are cached locally during development.

Job descriptions are sent to parallel analysis workers with LangGraph `Send`.
Each batch has bounded description text. Pydantic models validate the search plan,
skill tags, and narrative. The LLM does not calculate market statistics: Python
deduplicates postings, counts jobs and employers, computes the salary median,
middle 50%, and pay-disclosure share, and annualizes supported pay periods.

## Human in the loop

If role or location is unclear, the graph pauses and asks targeted questions.
The user's answer is stored in graph state and used to create the search plan.
Optional seniority, remote/on-site preference, and currency are carried into
search and reporting. When a preference cannot be applied, the run notes disclose
that limitation rather than silently changing the request.

## Failure modes and limitations

Missing OpenWeb Ninja credentials fail before the CLI starts a model run. HTTP
timeouts and rate limits receive bounded retries; API errors are recorded in the
brief. Malformed structured model output is retried and then raised. Empty or
small search results are reported with low confidence, and analysis is capped at
200 postings. Salary analysis uses only structured pay fields from job listings,
never the estimated-salary endpoint. Unknown periods/currencies and mismatched
requested currencies are omitted; no currency conversion is performed. Hourly,
weekly, and monthly figures use fixed annualization assumptions. On-site results
without an explicit location mode are excluded. Hiring outlook is a demand-only
heuristic and does not measure candidate supply.

## Next

After configuring valid API keys, capture a sanitized live JSearch response as a
test fixture and retain the two requested real sample runs. Then record a short
demo and publish only after checking that no credentials or assessment documents
are included.
