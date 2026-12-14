import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field


def merge_analysis_tags(left: dict[str, dict], right: dict[str, dict]) -> dict[str, dict]:
    return {**left, **right}


class ScoutState(TypedDict, total=False):
    request: str            # raw hiring request
    questions: list[str]    # clarifying questions asked (empty if clear)
    answers: str            # user's reply to them
    plan: dict              # SearchPlan as a dict
    postings: list[dict]    # deduplicated postings
    retries: int            # broadened searches so far (max 2)
    errors: list[str]       # API problems, reported in run notes
    analysis_tags: Annotated[dict[str, dict], merge_analysis_tags]
    tagged_ids: Annotated[set[str], operator.or_]
    failed_batches: Annotated[int, operator.add]
    stats: dict             # numbers computed in Python
    brief: dict             # final Brief


class Clarity(BaseModel):
    is_clear: bool
    questions: list[str] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    titles: list[str] = Field(description="1-3 job title variants")
    location: str = Field(description="City or state. Empty for a whole country")
    country: str = Field(description="ISO 3166-1 alpha-2 country code, lowercase, e.g. in, us, gb")
    target_postings: int = Field(default=30, ge=1, description="Target number of relevant postings")
    seniority: str = Field(default="", description="Requested seniority, or empty if unspecified")
    work_mode: Literal["any", "remote", "onsite"] = Field(
        default="any", description="Requested work arrangement"
    )
    currency: str = Field(default="", description="Requested salary currency code, or empty if unspecified")
    max_days_old: int = 30
    assumptions: list[str] = Field(default_factory=list)


class JobTags(BaseModel):
    id: str
    relevant: bool
    skills: list[str] = Field(default_factory=list, description="Only skills stated in the text")


class BatchTags(BaseModel):
    jobs: list[JobTags]


class Narrative(BaseModel):
    summary: str = Field(description="2-3 sentences")
    suggested_title: str
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line")


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings: int


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    suggested_title: str
    salary_band: str
    salary_currency: str | None
    salary_median: int | None
    salary_middle_50: list[int] | None
    salary_disclosure_rate: float
    top_skills: list[str]
    outlook: str
    outlook_reason: str
    questions_asked: list[str]
    run_notes: list[str]
