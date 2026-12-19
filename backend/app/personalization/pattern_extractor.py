"""Post-turn Pattern Extractor powered by local Qwen via OllamaService."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.core.identity import ASSISTANT_SELF_NAMES
from app.personalization.bias_classifier import BiasClassificationEngine
from app.personalization.schemas import (
    CandidateInsight,
    CandidateKnowledge,
    CandidateObservation,
)
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_FIRST_PERSON_STATEMENT_RE = re.compile(
    r"\b(i am|i'm|i have|i've|i prefer|i always|i usually|i tend to|i work|i live|"
    r"i build|i develop|i design|i use|i trade|i invest|i run|i manage|i created|my |we )\b",
    re.IGNORECASE,
)
_QUESTION_OR_PROMPT_START_RE = re.compile(
    r"^\s*(?:what|who|where|when|why|how|explain|write|create|build|show|give|put|list|summarize|tell)\b",
    re.IGNORECASE,
)
_ASSISTANT_CONTAMINATION_RE = re.compile(
    r"\b(identifies as (?:ruru|local news ai|meridian)|personal cognitive digital twin|assistant identity|ai assistant)\b",
    re.IGNORECASE,
)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def is_pure_question_without_self_disclosure(user_text: str) -> bool:
    """Return True if text is solely an informational question/request with no first-person claim."""
    cleaned = user_text.strip()
    if not cleaned:
        return True
    if _FIRST_PERSON_STATEMENT_RE.search(cleaned):
        return False
    return cleaned.endswith("?") or bool(_QUESTION_OR_PROMPT_START_RE.search(cleaned))


def _excerpt_is_assistant_only(excerpt: str, user_text: str, assistant_text: str) -> bool:
    norm_ex = _norm_ws(excerpt)
    if len(norm_ex) < 16:
        return False
    norm_user = _norm_ws(user_text)
    norm_asst = _norm_ws(assistant_text)
    if norm_ex in norm_user:
        return False
    if norm_asst and norm_ex in norm_asst:
        return True
    return False


@dataclass
class ExtractionResult:
    """Validated candidate observations, knowledge, and historical insights from user turns."""

    observations: list[CandidateObservation] = field(default_factory=list)
    personal_knowledge: list[CandidateKnowledge] = field(default_factory=list)
    insights: list[CandidateInsight] = field(default_factory=list)
    raw_valid: bool = True


_EXTRACTION_SYSTEM_PROMPT = """You are a careful Personal Cognitive Intelligence analyst extracting ONLY well-evidenced signals about the user from the USER's own statements.

CRITICAL PROVENANCE RULES:
1. Return strictly valid JSON with keys: "observations", "personal_knowledge", and "insights". No prose outside JSON.
2. PROVENANCE ISOLATION: Extract traits, facts, projects, problems, decisions, and insights ONLY from the USER MESSAGE. The ASSISTANT CONTEXT is read-only background to understand what the user was responding to — NEVER extract assistant explanations, news headlines, topics the AI discussed, or the assistant's self-identity (Ruru / Local News AI / Meridian) as user traits or knowledge.
3. QUESTIONS ARE NOT EXPERTISE: If the user asks "explain React" or "what is semiconductor manufacturing?", do NOT record domain expertise, personal knowledge, or biases from the question alone.
4. Distinguish clearly among the categories:
   - identity, domain_experience, domain_expertise, domain_preference (factual attributes — NEVER classify years of experience, technical skills, risk tolerance, persistence, or strategy preferences like swing trading as cognitive biases)
   - communication_preference, learning_preference, reasoning_pattern, behavioral_pattern
   - cognitive_bias, decision_bias (ONLY when an explicit bias pattern such as confirmation bias, anchoring, framing, loss aversion, disposition effect / holding losing positions to avoid realizing loss, or sunk-cost thinking genuinely appears in the user's reasoning — NEVER use bare category names like "identity" or "decision_bias" as slugs)
5. Use hedged, respectful wording ("possible tendency toward...", "prefers..."). Never state definitive psychological diagnoses.
6. Check the list of existing observation slugs. ONLY reuse an existing slug when the observation truly matches that exact same cognitive concept (otherwise ALWAYS invent a new descriptive snake_case slug matching your new label — NEVER reuse an unrelated slug).
7. Extract substantive historical "insights" (projects, decisions, problems, solutions, goals, experiences, preferences) ONLY when explicitly stated by the user.
8. If no clear user-origin signal exists, return empty lists: {"observations": [], "personal_knowledge": [], "insights": []}.
9. Extract at most 3 observations, 2 personal_knowledge items, and 3 insights. Do not invent facts.

JSON schema:
{
  "observations": [
    {
      "slug": "descriptive_snake_case_identifier",
      "category": "identity|domain_experience|domain_expertise|domain_preference|behavioral_pattern|reasoning_pattern|cognitive_bias|decision_bias|communication_preference|learning_preference",
      "label": "Short neutral title",
      "description": "Concise hedged description",
      "domains": ["general"],
      "signal_type": "supporting|contradicting",
      "excerpt": "Short verbatim quote from USER MESSAGE <= 250 chars",
      "rationale": "Why the USER MESSAGE provides supporting or contradicting evidence"
    }
  ],
  "personal_knowledge": [
    {
      "key": "domain.category.fact_key",
      "category": "identity|domain_experience|domain_expertise|domain_preference|communication_preference|learning_preference|domain_knowledge",
      "domain": "trading|finance|technology|software_engineering|ai_ml|business|entrepreneurship|education|learning|communication|personal_decision_making|general",
      "title": "Short title",
      "value": "Concise literal value",
      "content": "Concise factual statement about user's identity, experience, skill, or explicit preference",
      "scope": "global|domain"
    }
  ],
  "insights": [
    {
      "insight_type": "project|decision|problem|solution|goal|experience|preference",
      "domain": "general|technology|software_engineering|trading|finance|business|learning|...",
      "title": "Short title of user project/decision/problem/solution/goal",
      "summary": "Concise summary grounded in USER MESSAGE",
      "source_excerpt": "Short verbatim quote from USER MESSAGE <= 250 chars",
      "confidence": 0.75
    }
  ]
}"""


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    text = _CODE_FENCE_RE.sub("", raw_text.strip())
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class PatternExtractor:
    """Calls local Qwen via OllamaService to propose candidate observations & personal facts."""

    def __init__(self, ollama_service: OllamaService) -> None:
        self.ollama = ollama_service

    async def extract(
        self,
        *,
        user_message: str,
        assistant_message: str,
        domain: str,
        existing_slugs: list[str],
        source_role: str = "user",
    ) -> ExtractionResult:
        """Analyze one user-origin conversation turn and return strictly schema-validated candidates."""
        if source_role.strip().lower() != "user":
            return ExtractionResult(raw_valid=True)

        trimmed_user = user_message.strip()[:2500]
        trimmed_assistant = assistant_message.strip()[:1200]
        if not trimmed_user or len(trimmed_user) < 6:
            return ExtractionResult()

        pure_question = is_pure_question_without_self_disclosure(trimmed_user)
        slug_hint = ", ".join(existing_slugs[:25]) if existing_slugs else "none"
        context_block = (
            f"READ-ONLY ASSISTANT CONTEXT (do NOT extract facts from this):\n{trimmed_assistant}\n\n"
            if trimmed_assistant
            else ""
        )
        messages = [
            {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Domain: {domain}\n"
                    f"Existing observation slugs: {slug_hint}\n\n"
                    f"USER MESSAGE (PRIMARY SOURCE):\n{trimmed_user}\n\n"
                    f"{context_block}"
                    "Extract strictly JSON candidates from USER MESSAGE only:"
                ),
            },
        ]

        # Let Ollama connection/model errors propagate to LearningManager for durable retry
        response = await self.ollama.chat_step(
            messages=messages,
            tools=None,
            temperature=0.1,
            timeout_override=150.0,
        )
        raw_content = str(response.get("message", {}).get("content", "") or "")
        parsed = _parse_json_object(raw_content)
        if parsed is None:
            logger.warning("PatternExtractor received non-JSON output; ignoring turn safely.")
            return ExtractionResult(raw_valid=False)

        observations: list[CandidateObservation] = []
        raw_obs = parsed.get("observations", [])
        if isinstance(raw_obs, list):
            for entry in raw_obs[:3]:
                if not isinstance(entry, dict):
                    continue
                try:
                    obs = CandidateObservation.model_validate(entry)
                    if BiasClassificationEngine.is_bare_category_slug(obs.slug):
                        continue
                    obs_text = f"{obs.slug} {obs.label} {obs.description} {obs.excerpt}"
                    if _ASSISTANT_CONTAMINATION_RE.search(obs_text):
                        continue
                    if obs.excerpt and _excerpt_is_assistant_only(
                        obs.excerpt, trimmed_user, trimmed_assistant
                    ):
                        continue
                    if pure_question and obs.category in (
                        "identity",
                        "domain_expertise",
                        "domain_experience",
                        "cognitive_bias",
                        "decision_bias",
                    ):
                        continue
                    observations.append(obs)
                except ValidationError:
                    continue

        knowledge_items: list[CandidateKnowledge] = []
        raw_know = parsed.get("personal_knowledge", [])
        if isinstance(raw_know, list):
            for entry in raw_know[:2]:
                if not isinstance(entry, dict):
                    continue
                try:
                    item = CandidateKnowledge.model_validate(entry)
                    if pure_question and item.category in (
                        "identity",
                        "domain_expertise",
                        "domain_experience",
                    ):
                        continue
                    val_lower = (item.value or item.content).strip().lower()
                    if item.category == "identity" and any(
                        name in val_lower for name in ASSISTANT_SELF_NAMES
                    ):
                        continue
                    if item.key.strip().lower() == "identity.name":
                        # Never create a duplicate identity.name alongside canonical user.name
                        continue
                    if _excerpt_is_assistant_only(
                        item.content, trimmed_user, trimmed_assistant
                    ):
                        continue
                    knowledge_items.append(item)
                except ValidationError:
                    continue

        insights: list[CandidateInsight] = []
        raw_insights = parsed.get("insights", [])
        if isinstance(raw_insights, list) and not pure_question:
            for entry in raw_insights[:3]:
                if not isinstance(entry, dict):
                    continue
                try:
                    ins = CandidateInsight.model_validate({**entry, "source_role": "user"})
                    if _ASSISTANT_CONTAMINATION_RE.search(
                        f"{ins.title} {ins.summary} {ins.source_excerpt}"
                    ):
                        continue
                    if ins.source_excerpt and _excerpt_is_assistant_only(
                        ins.source_excerpt, trimmed_user, trimmed_assistant
                    ):
                        continue
                    insights.append(ins)
                except ValidationError:
                    continue

        return ExtractionResult(
            observations=observations,
            personal_knowledge=knowledge_items,
            insights=insights,
            raw_valid=True,
        )
