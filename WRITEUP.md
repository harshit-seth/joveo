# Talent Market Scout

Talent Market Scout turns a hiring request into a brief from JSearch job postings.
The LangGraph flow checks clarity, pauses for answers when needed, plans a search,
fetches postings, tags descriptions, computes market statistics in Python, and
writes a short narrative.

## Search and analysis

`SearchPlan.target_postings` defaults to 30. After each fetch, the graph uses
merged relevance tags to decide whether it has enough relevant jobs; total fetched
jobs do not satisfy the target. If the target is missed, the search broadens at
most twice. Job listings are deduplicated and there is no 200-posting cap.

LangGraph `Send` analyzes untagged postings in parallel batches of 20, with each
description limited to 4,000 characters. Successfully tagged IDs are retained
across fetch rounds so repeated listings are not analyzed twice. Python computes
counts, employers, pay disclosure, salary statistics, and annualization. The LLM
classifies relevance and skills and writes qualitative narrative.

## Human review and limits

When role or location is unclear, the graph asks up to three questions and resumes
through a checkpointer without repeating the clarity check. Search uses one result
page per request, at most four title searches per round, and two broaden retries.
This permits up to 12 page requests and unbounded analysis size, so large result
sets can use more API quota, tokens, and time. Successful API responses are cached
locally for 24 hours.

The existing live briefs found 11 relevant postings among 12 fetched for Software
Engineer in Austin, and 12 relevant among 20 fetched for Data Analyst in
Bangalore. Neither brief had usable salary data; both reported skills and asked
no clarification questions. These are small, demand-only snapshots, not evidence
of candidate supply. Salary calculations use employer-provided numeric fields
only, omit unsupported or mismatched currencies, and do not convert currencies.
Hourly, weekly, and monthly figures use fixed annualization assumptions. On-site
search excludes listings whose work arrangement is unknown.

Offline tests mock API and model calls. Live runs require both Google and OpenWeb
Ninja credentials; model/API failures and unsuccessful analysis batches are
reported in the final run notes.
