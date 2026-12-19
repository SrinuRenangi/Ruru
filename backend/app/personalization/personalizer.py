"""Domain-aware Response Personalizer for Personal Cognitive Intelligence (PCI)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from app.personalization.domain_taxonomy import detect_domain_from_specs, get_parent_domain
from app.personalization.memory_manager import MemoryManager
from app.personalization.profile_manager import ProfileManager
from app.personalization.schemas import EXPLICIT_TRUSTED_SOURCES

if TYPE_CHECKING:
    from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine

logger = logging.getLogger(__name__)

TaskIntent = Literal[
    "identity_recall",
    "coding_or_debugging",
    "decision_or_strategy",
    "conceptual_learning",
    "current_news_or_fact",
    "general_chat",
]

_IDENTITY_OR_RECALL_RE = re.compile(
    r"\b(my name|who am i|what do you know about me|do you remember|remember when|"
    r"my experience|my background|my profile|my preferences)\b",
    re.IGNORECASE,
)
_CODING_DEBUG_RE = re.compile(
    r"\b(code|debug|bug|error|traceback|html|css|javascript|typescript|python|fastapi|"
    r"react|sqlite|sql|refactor|function|class|endpoint|api|build|test|ui page)\b",
    re.IGNORECASE,
)
_DECISION_STRATEGY_RE = re.compile(
    r"\b(should i|decide|decision|tradeoff|strategy|invest|investment|risk|roi|"
    r"opportunity|career choice|startup|abandon|commit|worth it|alternative|choose)\b",
    re.IGNORECASE,
)
_CONCEPTUAL_LEARNING_RE = re.compile(
    r"^\s*(?:what (?:is|are)|define|explain|how does|how do|why does|teach me|overview of)\b",
    re.IGNORECASE,
)
_FLAWED_PREMISE_OR_ABSOLUTE_RE = re.compile(
    r"\b(guaranteed return|zero risk|risk[- ]free|always works|never fails|100% certain|"
    r"everyone agrees|prove (?:i am|i'm) right|cannot lose|no downside)\b",
    re.IGNORECASE,
)
_DIAGNOSTIC_OVERCLAIM_RE = re.compile(
    r"\b(?:you definitely have|you suffer from|this proves you have)\s+(?:a\s+)?([a-z ]+bias|sunk[- ]cost fallacy|loss aversion)\b",
    re.IGNORECASE,
)

_DOMAIN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "trading",
        re.compile(
            r"\b(swing trading|intraday|day trading|options|futures|stop[- ]loss|candlestick|"
            r"losing position|position sizing|disposition effect|loss aversion|breakout|"
            r"scalping|chart|technical analysis|trading|trader|entry|exit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ai_ml",
        re.compile(
            r"\b(ai|ml|machine learning|deep learning|llm|qwen|ollama|rag|neural|"
            r"transformer|fine[- ]tuning|agentic|embedding)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "software_engineering",
        re.compile(
            r"\b(software engineering|system design|microservice|microservices|fastapi|"
            r"react|typescript|architecture|backend|frontend|api|sqlite|testing|refactor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "technology",
        re.compile(
            r"\b(python|javascript|sql|code|debug|database|algorithm|git|linux|cloud|tech)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "finance",
        re.compile(
            r"\b(stock|market|nifty|sensex|rbi|inflation|gdp|economy|economic|tariff|budget|"
            r"interest rate|crypto|bitcoin|invest|portfolio|tax|bank|earnings|valuation|finance)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "entrepreneurship",
        re.compile(
            r"\b(startup|founder|bootstrapping|fundraising|saas|indie hacker|mvp|pitch)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "business",
        re.compile(
            r"\b(product|strategy|pricing|revenue|customer|roadmap|management|enterprise|operations|hiring|growth|business)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(r"\b(education|teaching|curriculum|course|degree|university|study)\b", re.IGNORECASE),
    ),
    (
        "learning",
        re.compile(r"\b(learn|learning|memorize|concept|tutorial|roadmap to learn)\b", re.IGNORECASE),
    ),
    (
        "communication",
        re.compile(r"\b(write an email|presentation|communicate|tone|persuasion|negotiation)\b", re.IGNORECASE),
    ),
    (
        "personal_decision_making",
        re.compile(r"\b(decision|career choice|should i|tradeoff|dilemma|choose between)\b", re.IGNORECASE),
    ),
    (
        "science",
        re.compile(
            r"\b(physics|chemistry|biology|quantum|climate|research|experiment|genome|space|"
            r"astronomy|neuroscience|paper|peer[- ]reviewed|hypothesis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "health",
        re.compile(
            r"\b(health|medical|medicine|vaccine|symptom|diagnosis|nutrition|exercise|"
            r"mental health|clinical|disease|who)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "news_current_affairs",
        re.compile(
            r"\b(latest|today|yesterday|breaking|news|election|parliament|government|minister|"
            r"policy|summit|treaty|war|conflict|weather|forecast|headline|update)\b",
            re.IGNORECASE,
        ),
    ),
]


_HISTORICAL_RECALL_QUERY_RE = re.compile(
    r"\b(remember|earlier|previous|before|past|last time|we discussed|did we|did i|history)\b",
    re.IGNORECASE,
)


def detect_domain(query: str) -> str:
    """Classify the primary domain of a user prompt using canonical extensible taxonomy."""
    dom = detect_domain_from_specs(query, include_children=False)
    if dom != "general":
        return dom
    text = (query or "").strip()
    if not text:
        return "general"
    for legacy_dom, pattern in _DOMAIN_PATTERNS:
        if pattern.search(text):
            return legacy_dom
    return "general"


def classify_task_intent(query: str, domain: str) -> TaskIntent:
    """Determine task intent so communication depth and memory selection adapt appropriately."""
    text = (query or "").strip()
    if not text:
        return "general_chat"
    if _IDENTITY_OR_RECALL_RE.search(text) or _HISTORICAL_RECALL_QUERY_RE.search(text):
        return "identity_recall"
    if domain in ("trading", "personal_decision_making", "entrepreneurship", "finance") and _DECISION_STRATEGY_RE.search(text):
        return "decision_or_strategy"
    if _CODING_DEBUG_RE.search(text) or domain in ("software_engineering", "ai_ml", "agentic_ai", "llms"):
        return "coding_or_debugging"
    if _DECISION_STRATEGY_RE.search(text) or domain in ("trading", "personal_decision_making", "entrepreneurship"):
        return "decision_or_strategy"
    if domain == "news_current_affairs":
        return "current_news_or_fact"
    if _CONCEPTUAL_LEARNING_RE.search(text):
        return "conceptual_learning"
    return "general_chat"


@dataclass
class PersonalizationGuidance:
    """Result of retrieving tailored cognitive, identity, and domain knowledge for a turn."""

    domain: str
    prompt_addendum: str
    task_intent: TaskIntent = "general_chat"
    pcm_version: int = 0
    suppressed_irrelevant_count: int = 0
    constructive_challenge_active: bool = False
    epistemic_boundaries: dict[str, list[str]] = field(default_factory=dict)
    applied_observation_slugs: list[str] = field(default_factory=list)
    used_knowledge_keys: list[str] = field(default_factory=list)
    global_identity_keys: list[str] = field(default_factory=list)
    preferred_depth: str = "balanced"
    challenge_openness: str = "high"


class ResponsePersonalizer:
    """Retrieves global identity, domain profile, and PCM cognitive context cleanly."""

    def __init__(
        self,
        profile_manager: ProfileManager,
        memory_manager: MemoryManager,
        pcm_engine: PersonalCognitiveModelEngine | None = None,
    ) -> None:
        self.profile_manager = profile_manager
        self.memory_manager = memory_manager
        self.pcm_engine = pcm_engine

    @staticmethod
    def validate_personalised_response(answer: str, guidance: PersonalizationGuidance | None) -> str:
        """Ensure adaptive responses do not present provisional cognitive hypotheses as confirmed facts."""
        if not answer or guidance is None:
            return answer
        return _DIAGNOSTIC_OVERCLAIM_RE.sub(
            lambda m: f"this could tentatively reflect a pattern resembling {m.group(1)} (unconfirmed hypothesis)",
            answer,
        )

    async def build_guidance(
        self,
        user_query: str,
        *,
        conversation_id: str | None = None,
    ) -> PersonalizationGuidance:
        """Build domain-scoped, task-adaptive reasoning instructions separating facts from hypotheses."""
        await self.profile_manager.ensure_seeded()
        domain = detect_domain(user_query)
        task_intent = classify_task_intent(user_query, domain)
        personal_context_needed = task_intent in ("identity_recall", "decision_or_strategy", "coding_or_debugging", "general_chat")

        all_global_identity = await self.memory_manager.get_global_identity_memory(limit=12)
        suppressed_count = 0
        if personal_context_needed:
            global_identity = all_global_identity
        else:
            # Suppress non-name lifestyle/preference trivia on pure factual/conceptual questions
            global_identity = [item for item in all_global_identity if item.get("key") == "user.name"]
            suppressed_count += max(0, len(all_global_identity) - len(global_identity))

        domain_knowledge = (
            await self.memory_manager.get_personal_knowledge(domain=domain, limit=6)
            if domain != "general" or task_intent == "identity_recall"
            else []
        )
        if not personal_context_needed and domain == "general":
            suppressed_count += len(domain_knowledge)
            domain_knowledge = []

        domain_profile = await self.memory_manager.get_domain_profile(domain) if domain != "general" else None
        parent_dom = get_parent_domain(domain)
        cognitive = await self.memory_manager.get_cognitive_profile_context(
            domain=domain,
            max_observations=6,
        )

        pcm_ctx: dict[str, object] | None = None
        pcm_version = 0
        if self.pcm_engine is not None:
            try:
                pcm_ctx = await self.pcm_engine.get_reasoning_context(domain=domain)
                pcm_version = int(pcm_ctx.get("pcm_version", 0) or 0)
            except Exception as exc:
                logger.debug("PCM reasoning context skipped (%s)", type(exc).__name__)

        historical_hits = []
        trimmed_query = (user_query or "").strip()
        is_recall_query = bool(_HISTORICAL_RECALL_QUERY_RE.search(trimmed_query))
        if len(trimmed_query) >= 8 and (personal_context_needed or is_recall_query):
            hist_resp = await self.memory_manager.search_historical_memories(
                trimmed_query,
                domain=domain,
                limit=3,
                exclude_conversation_id=conversation_id,
            )
            for hit in hist_resp.hits:
                if hit.kind == "message" and not is_recall_query and domain != "general":
                    suppressed_count += 1
                    continue
                if domain != "general" and hit.domain not in (domain, "general"):
                    suppressed_count += 1
                    continue
                historical_hits.append(hit)

        preferred_depth = str(cognitive.get("preferred_depth", "balanced"))
        technical_level = str(cognitive.get("technical_level", "advanced"))
        challenge_openness = str(cognitive.get("challenge_openness", "high"))
        observations = list(cognitive.get("observations", []))
        flawed_premise = bool(_FLAWED_PREMISE_OR_ABSOLUTE_RE.search(trimmed_query))
        constructive_challenge = challenge_openness in ("high", "medium") and (
            flawed_premise or task_intent == "decision_or_strategy"
        )

        boundaries: dict[str, list[str]] = {
            "confirmed_facts": [],
            "user_preferences": [
                f"preferred_depth={preferred_depth}",
                f"technical_level={technical_level}",
                f"challenge_openness={challenge_openness}",
            ],
            "validated_patterns": [],
            "tentative_hypotheses": [],
            "unknowns": list((pcm_ctx or {}).get("uncertainties", []) or [])[:4] if isinstance(pcm_ctx, dict) else [],
        }

        lines: list[str] = [
            f"PERSONAL COGNITIVE INTELLIGENCE — PERSONALISED REASONING ENGINE (PCM v{pcm_version} | task={task_intent} | domain={domain}):",
            "Personalization adapts explanation style, reasoning checks, and personal memory ONLY — NEVER let it weaken factual accuracy, tool rules, or security.",
            f"- Adaptation Profile: depth={preferred_depth} | technical_level={technical_level} | challenge_openness={challenge_openness}",
        ]

        if task_intent == "coding_or_debugging":
            lines.append("- Task-Adaptive Strategy (Coding/Engineering): Lead with root cause / architecture why-first, keep abstractions minimal, give concrete runnable implementation and verification checks.")
        elif task_intent == "decision_or_strategy":
            lines.append("- Task-Adaptive Strategy (Decision/Strategy): Evaluate objective, constraints, downside/risk, expected ROI, opportunity cost, and credible alternatives independently; never simply validate the user's prior choice.")
        elif task_intent == "conceptual_learning":
            lines.append("- Task-Adaptive Strategy (Conceptual Learning): Explain core principle first -> clean structure -> concrete example. Suppress unrelated personal trivia.")
        elif preferred_depth == "concise":
            lines.append("- Delivery rule: Be tightly structured and concise; cut filler and lead with core reasoning.")
        elif preferred_depth == "detailed":
            lines.append("- Delivery rule: Provide thorough internal reasoning, concrete structure, and implementation detail.")
        else:
            lines.append("- Delivery rule: Balance clarity with internal why/how structure and practical specifics.")

        if constructive_challenge:
            lines.append(
                "- CONSTRUCTIVE DISAGREEMENT CHECKLIST: If the premise asserts guaranteed/risk-free outcomes or appears flawed, "
                "explicitly challenge questionable assumptions with evidence, surface hidden risks/opportunity costs, and offer alternative interpretations instead of blindly agreeing."
            )
        elif challenge_openness in ("high", "medium"):
            lines.append(
                "- Critical reasoning rule: Do NOT blindly agree; respectfully challenge incorrect assumptions with verifiable evidence."
            )

        global_keys: list[str] = []
        if global_identity:
            lines.append("- [CONFIRMED FACTS & GLOBAL IDENTITY]:")
            for item in global_identity:
                global_keys.append(str(item["key"]))
                prov = (
                    "confirmed_explicit"
                    if item.get("source_type") in EXPLICIT_TRUSTED_SOURCES
                    else "inferred_unconfirmed"
                )
                entry_txt = f"{item['key']} ({prov}): {item['content']}"
                lines.append(f"  * {entry_txt}")
                if item.get("source_type") in EXPLICIT_TRUSTED_SOURCES:
                    boundaries["confirmed_facts"].append(entry_txt)
                else:
                    boundaries["tentative_hypotheses"].append(entry_txt)

        used_knowledge: list[str] = []
        if domain_knowledge or domain_profile:
            parent_note = f" (child of {parent_dom})" if parent_dom else ""
            conf_note = (
                f" | confidence={domain_profile.confidence:.2f}, status={domain_profile.validation_status}"
                if domain_profile is not None
                else ""
            )
            lines.append(
                f"- [DOMAIN PROFILE '{domain}'{parent_note}{conf_note} — strictly isolated]:"
            )
            for item in domain_knowledge:
                used_knowledge.append(str(item["key"]))
                is_conf = item.get("source_type") in EXPLICIT_TRUSTED_SOURCES
                prov = "user-confirmed/explicit" if is_conf else "inferred"
                tier = (item.get("proficiency_tier") or "unknown").replace("_", " ")
                txt = f"[{item['category']}, tier={tier}, {prov}] {item['title']}: {item['content']}"
                lines.append(f"  * {txt}")
                if is_conf:
                    boundaries["confirmed_facts"].append(txt)
                else:
                    boundaries["tentative_hypotheses"].append(txt)
            if domain_profile and domain_profile.projects:
                for proj in domain_profile.projects[:3]:
                    lines.append(f"  * [active user project] {proj.title}: {proj.summary[:200]}")

        applied_slugs: list[str] = []
        if observations:
            confirmed_obs = [o for o in observations if o.get("status") in ("user_confirmed", "repeated")]
            tentative_obs = [o for o in observations if o.get("status") not in ("user_confirmed", "repeated")]
            if confirmed_obs:
                lines.append(f"- [VALIDATED COGNITIVE PATTERNS FOR '{domain}']:")
                for obs in confirmed_obs:
                    slug = str(obs["slug"])
                    applied_slugs.append(slug)
                    txt = f"{obs['label']} [{obs['category']}, {obs['status']}]: {obs['description']}"
                    lines.append(f"  * {txt}")
                    boundaries["validated_patterns"].append(txt)
            if tentative_obs and task_intent != "conceptual_learning":
                lines.append("- [TENTATIVE HYPOTHESES (Provisional — NEVER state as confirmed fact)]:")
                for obs in tentative_obs[:3]:
                    slug = str(obs["slug"])
                    applied_slugs.append(slug)
                    txt = f"{obs['label']} [{obs['category']}, {obs['status']}]: {obs['description']}"
                    lines.append(f"  * {txt}")
                    boundaries["tentative_hypotheses"].append(txt)

        if boundaries["unknowns"] and task_intent in ("decision_or_strategy", "identity_recall"):
            lines.append("- [UNKNOWNS / INSUFFICIENT EVIDENCE]:")
            for u_note in boundaries["unknowns"][:2]:
                lines.append(f"  * {u_note}")

        if historical_hits:
            lines.append("- RELEVANT HISTORICAL CONVERSATION MEMORY (strictly distinguish USER-stated vs ASSISTANT-suggested):")
            for hit in historical_hits:
                role_label = (
                    "USER-STATED"
                    if hit.source_role == "user"
                    else f"{hit.source_role.upper()}-ORIGIN (past AI message — NOT a confirmed user trait)"
                )
                prov_ref = f"conv={hit.conversation_id[:8]}" if hit.conversation_id else "profile"
                if hit.message_id:
                    prov_ref += f", msg={hit.message_id[:8]}"
                if hit.observation_id:
                    prov_ref += f", obs={hit.observation_id[:8]}"
                lines.append(f"  * [{role_label} | {prov_ref}] {hit.snippet[:220]}")

        lines.extend(
            [
                "- EPISTEMIC & MEMORY RULES:",
                "  1. When the user asks about personal facts stored in Global Identity or Domain Profile above (e.g., name, location, experience, preferences), answer directly using those stored facts.",
                "  2. If asked about personal information NOT present above, state honestly that you do not have that information yet — never guess or invent it.",
                "  3. Distinguish explicit user facts from inferred patterns and unconfirmed hypotheses. Never assume expertise in one domain applies to an unrelated domain.",
            ]
        )

        return PersonalizationGuidance(
            domain=domain,
            prompt_addendum="\n".join(lines),
            task_intent=task_intent,
            pcm_version=pcm_version,
            suppressed_irrelevant_count=suppressed_count,
            constructive_challenge_active=constructive_challenge,
            epistemic_boundaries=boundaries,
            applied_observation_slugs=applied_slugs,
            used_knowledge_keys=used_knowledge,
            global_identity_keys=global_keys,
            preferred_depth=preferred_depth,
            challenge_openness=challenge_openness,
        )
