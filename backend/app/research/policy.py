"""Configurable evidence-based research policy classifying user query requirements."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.settings import ResearchMode

ResearchCategory = Literal[
    "stable_general_knowledge",
    "current_affairs_news",
    "current_facts_and_developments",
    "policy_finance_politics",
    "numerical_factual",
]

NEWS_RE = re.compile(
    r"\b(news|headlines?|breaking|today|yesterday|this week|this morning|latest|"
    r"happened|happening|recent developments|current affairs|update|updates)\b",
    re.IGNORECASE,
)
POLICY_FINANCE_RE = re.compile(
    r"\b(policy|government|parliament|ministry|cabinet|bill|act|election|minister|"
    r"prime minister|president|rbi|reserve bank|sebi|budget|gdp|inflation|repo rate|"
    r"supreme court|treaty|sanctions|regulatory|gazette|official announcement)\b",
    re.IGNORECASE,
)
CURRENT_FACT_RE = re.compile(
    r"\b(current|currently|now|incumbent|who is the|present|as of|2025|2026|2027|"
    r"price|rate|score|winner|ceo|chief minister|governor)\b",
    re.IGNORECASE,
)
WEATHER_RE = re.compile(
    r"\b(weather|temperature|forecast|humidity|rain|raining|monsoon|thunderstorm|heatwave|wind speed)\b",
    re.IGNORECASE,
)
NUMERICAL_RE = re.compile(
    r"\b(how many|how much|percentage|percent|crore|billion|million|trillion|"
    r"amount|outlay|capacity|figures?|statistics?|count|total|gdp|rate)\b",
    re.IGNORECASE,
)
EXPLICIT_CALC_ONLY_RE = re.compile(
    r"^\s*(calculate|compute|what is \d+|divide|multiply|add|subtract)\b",
    re.IGNORECASE,
)
STABLE_EXPLAIN_RE = re.compile(
    r"^\s*(what is|define|explain|how does|why does|describe|compare)\b",
    re.IGNORECASE,
)


class ResearchPolicyConfig(BaseModel):
    """Configurable thresholds for evidence requirements."""

    min_full_text_broad: int = Field(default=2, ge=1, le=4)
    min_full_text_narrow: int = Field(default=1, ge=1, le=4)


class ResearchPlan(BaseModel):
    """Execution policy decision for a single user query."""

    category: ResearchCategory
    requires_research: bool
    preferred_search_tool: Literal["none", "search_news", "search_web", "get_weather"] = "none"
    min_full_text_sources: int = 0
    prefer_official_sources: bool = False
    requires_numeric_verification: bool = False
    rationale: str


class ResearchPolicyEngine:
    """Determines required search and full-text evidence depth for user requests."""

    def __init__(self, config: ResearchPolicyConfig | None = None) -> None:
        self.config = config or ResearchPolicyConfig()

    def evaluate_query(
        self,
        query: str,
        research_mode: ResearchMode = "auto",
    ) -> ResearchPlan:
        """Classify query intent into a transparent evidence-gathering policy."""
        text = query.strip()
        base_plan = self._evaluate_base_intent(text)

        if research_mode == "local_only":
            return ResearchPlan(
                category=base_plan.category,
                requires_research=False,
                preferred_search_tool="none",
                min_full_text_sources=0,
                prefer_official_sources=False,
                requires_numeric_verification=base_plan.requires_numeric_verification,
                rationale=(
                    "Local Only mode disables all internet search and webpage retrieval; "
                    "only local reasoning and local tools are allowed."
                ),
            )

        if research_mode == "always_research":
            if base_plan.requires_research:
                return base_plan
            has_news = bool(NEWS_RE.search(text))
            return ResearchPlan(
                category="current_affairs_news" if has_news else "current_facts_and_developments",
                requires_research=True,
                preferred_search_tool="search_news" if has_news else "search_web",
                min_full_text_sources=self.config.min_full_text_narrow,
                prefer_official_sources=bool(POLICY_FINANCE_RE.search(text)),
                requires_numeric_verification=bool(NUMERICAL_RE.search(text)),
                rationale=(
                    "Always Research mode requires live search and source verification "
                    "for every user question."
                ),
            )

        return base_plan

    def _evaluate_base_intent(self, text: str) -> ResearchPlan:
        if EXPLICIT_CALC_ONLY_RE.search(text) and not NEWS_RE.search(text):
            return ResearchPlan(
                category="stable_general_knowledge",
                requires_research=False,
                preferred_search_tool="none",
                min_full_text_sources=0,
                rationale="Arithmetic/local calculation request does not require web search.",
            )

        has_news = bool(NEWS_RE.search(text))
        has_policy = bool(POLICY_FINANCE_RE.search(text))
        has_current = bool(CURRENT_FACT_RE.search(text))
        has_numeric = bool(NUMERICAL_RE.search(text))

        if WEATHER_RE.search(text) and not has_news:
            return ResearchPlan(
                category="current_facts_and_developments",
                requires_research=True,
                preferred_search_tool="get_weather",
                min_full_text_sources=1,
                prefer_official_sources=True,
                requires_numeric_verification=True,
                rationale="Live local weather query requires querying real-time meteorological telemetry.",
            )

        if has_news:
            return ResearchPlan(
                category="current_affairs_news",
                requires_research=True,
                preferred_search_tool="search_news",
                min_full_text_sources=self.config.min_full_text_broad,
                prefer_official_sources=has_policy,
                requires_numeric_verification=has_numeric,
                rationale=(
                    "Current-affairs or breaking news query requires news search and "
                    "multiple independently published full-text articles when available."
                ),
            )

        if has_policy and (has_current or has_numeric or not STABLE_EXPLAIN_RE.search(text)):
            return ResearchPlan(
                category="policy_finance_politics",
                requires_research=True,
                preferred_search_tool="search_web",
                min_full_text_sources=self.config.min_full_text_broad,
                prefer_official_sources=True,
                requires_numeric_verification=has_numeric,
                rationale=(
                    "Political, financial, or policy query prioritizes official documents "
                    "and independent reporting with full-text verification."
                ),
            )

        if has_current:
            return ResearchPlan(
                category="current_facts_and_developments",
                requires_research=True,
                preferred_search_tool="search_web",
                min_full_text_sources=self.config.min_full_text_narrow,
                prefer_official_sources=has_policy,
                requires_numeric_verification=has_numeric,
                rationale="Dynamic or current factual query requires web verification and source reading.",
            )

        if has_numeric and not STABLE_EXPLAIN_RE.search(text):
            return ResearchPlan(
                category="numerical_factual",
                requires_research=True,
                preferred_search_tool="search_web",
                min_full_text_sources=self.config.min_full_text_narrow,
                prefer_official_sources=True,
                requires_numeric_verification=True,
                rationale="Specific numerical question requires retrieving the source containing verified figures.",
            )

        return ResearchPlan(
            category="stable_general_knowledge",
            requires_research=False,
            preferred_search_tool="none",
            min_full_text_sources=0,
            rationale="Stable general-knowledge query can be answered directly without mandatory browsing.",
        )

    def required_full_text_for_executed_tools(
        self,
        initial_plan: ResearchPlan,
        used_news_search: bool,
        used_web_search: bool,
    ) -> int:
        """Adjust full-text requirement dynamically if Qwen chose to browse."""
        if used_news_search:
            return max(initial_plan.min_full_text_sources, self.config.min_full_text_broad)
        if used_web_search:
            return max(initial_plan.min_full_text_sources, self.config.min_full_text_narrow)
        return initial_plan.min_full_text_sources
