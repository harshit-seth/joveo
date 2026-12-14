import json
import pathlib
import re
import sys
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph
from agent.tools import require_jsearch_api_key


def to_markdown(b):
    rows = "\n".join(f"- {i['finding']} [{i['confidence']}, n={i['postings']}]" for i in b["insights"])
    notes = "\n".join(f"- {x}" for x in b["run_notes"])
    questions = "\n".join(f"- {question}" for question in b["questions_asked"]) or "- None"
    return (f"# Talent Market Brief\n\n{b['summary']}\n\n## Insights\n{rows}\n\n## Recommendations\n"
            f"- Title: {b['suggested_title']}\n- Salary: {b['salary_band']}\n"
            f"- Salary currency: {b['salary_currency'] or 'not available'}\n"
            f"- Median: {b['salary_median']}\n"
            f"- Middle 50%: {b['salary_middle_50']}\n"
            f"- Share disclosing pay: {b['salary_disclosure_rate']:.0%}\n"
            f"- Top skills: {', '.join(b['top_skills'])}\n\n## Hiring outlook\n"
            f"{b['outlook']}: {b['outlook_reason']}\n\n## Questions asked\n{questions}"
            f"\n\n## Run notes\n{notes}\n")


def main():
    load_dotenv()
    require_jsearch_api_key()
    request = " ".join(sys.argv[1:]) or input("Hiring request: ")
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"request": request}, config)
    while "__interrupt__" in result:
        for q in result["__interrupt__"][0].value["questions"]:
            print("?", q)
        result = graph.invoke(Command(resume=input("Your answer: ")), config)
    out = pathlib.Path("samples")
    out.mkdir(exist_ok=True)
    name = re.sub(r"\W+", "-", request.lower()).strip("-")[:40]
    md = to_markdown(result["brief"])
    (out / f"{name}.json").write_text(json.dumps(result["brief"], indent=2), encoding="utf-8")
    (out / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()