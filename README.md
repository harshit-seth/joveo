# Talent Market Scout Agent

A LangGraph agent that turns a hiring request into a market brief built from JSearch postings.

    check_clarity -> [clarify] -> make_plan -> fetch -> tag new postings -> enough relevant?
                                                    ^                    | no
                                                    +---- broaden (max 2) +
                                                                         | yes / retries done
                                                                         v
                                                               analyse -> write_brief

## Setup

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env           # add your Gemini and OpenWeb Ninja keys
    python main.py "Data Analyst, Bangalore"

On Windows, use `copy .env.example .env`. Set `GOOGLE_API_KEY` and `OPENWEBNINJA_API_KEY`
in `.env`; do not commit that file. The CLI checks the JSearch key before starting.

The Streamlit interface is available with `streamlit run app.py`. CLI briefs are
saved as JSON and Markdown in `samples/`. Offline tests: `python -m pytest`.
After setting both keys, create the requested samples with:

    python main.py "Data Analyst, Bangalore"
    python main.py "Engineer, Texas"

## Design

- OpenWeb Ninja JSearch `/search-v2` is exposed as a LangChain tool. One page is requested per
  call; successful responses are cached locally for 24 hours in ignored `.cache/`.
- `SearchPlan.target_postings` defaults to 30. After each fetch, the graph counts tagged relevant
  postings (not total results) and broadens the search at most twice if the target is not met.
- Fetched postings are deduplicated and have no fixed count cap. LangGraph `Send` analyzes new,
  not-yet-tagged postings in parallel batches of 20; descriptions are limited to 4,000 characters.
  Batch tags merge into graph state before the relevant-posting check.
- Counts, median, middle 50%, disclosure share and salary annualization are
  computed in Python; the LLM only classifies relevance/skills and writes narrative.
- The pause has its own node, so resuming does not repeat the clarity LLM call.
- Both JSON and Markdown include questions asked, salary statistics, assumptions,
  and run notes.
- Confidence: High for 30+ postings, Medium for 10-29, Low under 10.

## Known limitations

- Only structured employer-posted salary fields are analyzed; estimated-salary endpoints
  are not used. Hourly, weekly and monthly amounts use fixed annualization multipliers.
- No FX conversion. Results with unsupported or mismatched currencies are excluded
  from salary summaries, and the report says when a requested currency cannot be honored.
- Remote listings use JSearch's remote filter. On-site listings require an explicit
  non-remote flag; listings with unknown status are excluded.
- Each page consumes a request credit. A fetch round makes at most four title searches; the initial
  round plus two broaden retries can therefore make up to 12 page requests. Larger result sets use
  more analysis calls and tokens. Cache entries expire after 24 hours.
- Gemini free-tier quotas apply per model. The live run hit the `gemini-3.8-flash` daily limit
  (20 requests/day) and succeeded with `gemini-3.5-flash-lite` for the requested runs. To override
  the model for one PowerShell run without editing `.env`:

      $env:MODEL = "google_genai:gemini-3.5-flash-lite"
      python main.py "Data Analyst, Bangalore"
- Job postings show demand, not talent supply; hiring outlook is a heuristic.
- Live sample runs require valid API keys; offline tests use mocked responses and do not generate
  or verify live market data.

Create an OpenWeb Ninja JSearch subscription and set its key in
`OPENWEBNINJA_API_KEY` in `.env`.
