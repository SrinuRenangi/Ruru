"""Deterministic explicit personal-fact extractor (synchronous & high precision)."""

from __future__ import annotations

import re

from app.core.identity import ASSISTANT_SELF_NAMES
from app.personalization.domain_taxonomy import (
    classify_proficiency_tier,
    detect_domain_from_specs,
)
from app.personalization.schemas import CandidateKnowledge

_HYPOTHETICAL_OR_QUESTION_RE = re.compile(
    r"^\s*(?:what|who|where|when|why|how|do you|did i|can you|could you|if |suppose |for example|e\.g\.)",
    re.IGNORECASE,
)

_THIRD_PERSON_CONTEXT_RE = re.compile(
    r"\b(?:his|her|their|someone|my friend|my colleague|my brother|my sister|my boss|"
    r"my partner|my wife|my husband|my dad|my mom|john|alice|bob)\b",
    re.IGNORECASE,
)

_NAME_PATTERNS = [
    re.compile(
        r"(?:^|[.!?,;\n]\s*)(?:actually[, ]+|no[, ]+|correction[: ]+|update(?: my name to)?[: ]+)?"
        r"(?:my name is|call me|you can call me|update my name to)\s+"
        r"(?:actually\s+)?([A-Za-z][A-Za-z0-9'.-]*(?:\s+[A-Za-z][A-Za-z0-9'.-]*){0,3})",
        re.IGNORECASE,
    ),
]

_NON_NAME_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "sure",
        "here",
        "there",
        "ready",
        "asking",
        "looking",
        "testing",
        "confused",
        "curious",
        "sorry",
        "fine",
        "good",
        "great",
        "new",
        "an",
        "a",
        "the",
        "your",
        "using",
        "trying",
        "happy",
        "interested",
    }
)

_LOCATION_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i live in|i reside in|i am based in|i'm based in|i am from|i'm from)\s+"
    r"([A-Za-z][A-Za-z0-9 .,'-]{1,60}?)(?=$|[.!?\n]|,?\s+(?:and|but|so)\b)",
    re.IGNORECASE,
)

_EXPERIENCE_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i have|i've got|i possess)\s+"
    r"((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|a few)\+?\s+"
    r"(?:years?|yrs?|months?)\s+(?:of\s+)?([A-Za-z][A-Za-z0-9 /&+-]{2,50}?)\s+experience)"
    r"(?=$|[.!?\n,])",
    re.IGNORECASE,
)

_EXPERIENCE_ALT_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i have been|i've been)\s+([A-Za-z][A-Za-z0-9 /&+-]{2,40}?)\s+"
    r"for\s+((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|a few)\+?\s+(?:years?|yrs?|months?))"
    r"(?=$|[.!?\n,])",
    re.IGNORECASE,
)

_WORK_WITH_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i work with|i primarily use|my primary stack is|i specialize in|i code in)\s+"
    r"([A-Za-z0-9][A-Za-z0-9 ,./&+#-]{1,70}?)(?=$|[.!?\n])",
    re.IGNORECASE,
)

_ROLE_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i work as a|i work as an|i am a|i'm a)\s+"
    r"([A-Za-z][A-Za-z0-9 /&-]{2,45}?)(?=$|[.!?\n,])",
    re.IGNORECASE,
)

_PREFER_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i prefer|i always prefer|my preference is)\s+"
    r"([A-Za-z0-9][A-Za-z0-9 ,./&+-]{2,90}?)(?=$|[.!?\n])",
    re.IGNORECASE,
)

_INTEREST_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i am interested in|i'm interested in|i am curious about|i'm curious about|"
    r"i would love to explore|interested in)\s+"
    r"([A-Za-z0-9][A-Za-z0-9 ,./&+-]{2,80}?)(?=$|[.!?\n])",
    re.IGNORECASE,
)

_LEARNING_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i am learning|i'm learning|i am currently learning|i'm currently learning|"
    r"i am studying|i'm studying|i am practicing)\s+"
    r"([A-Za-z0-9][A-Za-z0-9 ,./&+-]{2,80}?)(?=$|[.!?\n])",
    re.IGNORECASE,
)

_THEORETICAL_PATTERN = re.compile(
    r"(?:^|[.!?,;\n]\s*)(?:i understand|i know the concepts of|i know the theory of|i studied the principles of)\s+"
    r"([A-Za-z0-9][A-Za-z0-9 ,./&+-]{2,80}?)(?=$|[.!?\n])",
    re.IGNORECASE,
)

_DOMAIN_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "trading",
        re.compile(
            r"\b(swing trading|intraday|day trading|options|futures|forex|candlestick|"
            r"stop[- ]loss|position sizing|breakout|scalping|chart|technical analysis|trading|trader)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ai_ml",
        re.compile(
            r"\b(ai|ml|machine learning|deep learning|llm|ollama|qwen|rag|neural|transformer|agentic)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "software_engineering",
        re.compile(
            r"\b(software engineering|system design|microservices|architecture|backend|frontend|"
            r"api|fastapi|react|typescript|sql|sqlite|docker|git|testing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "technology",
        re.compile(
            r"\b(python|javascript|java|c\+\+|rust|go|programming|coding|cloud|linux|database|tech)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "finance",
        re.compile(
            r"\b(finance|investing|investment|equity|stock market|portfolio|rbi|mutual fund|macro|valuation|tax)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "entrepreneurship",
        re.compile(
            r"\b(entrepreneurship|startup|founder|bootstrapping|saas|indie hacker|fundraising)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "business",
        re.compile(
            r"\b(business|strategy|management|operations|marketing|pricing|sales|enterprise)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(r"\b(education|teaching|curriculum|course|degree|university|school)\b", re.IGNORECASE),
    ),
]

_WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def _slug(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9.]+", "_", raw.strip().lower()).strip("_.")
    return cleaned[:100] or "fact"


def infer_fact_domain(text: str) -> str:
    """Classify the explicit fact into the canonical extensible domain taxonomy."""
    dom = detect_domain_from_specs(text, include_children=False)
    if dom != "general":
        return dom
    for dom_legacy, pat in _DOMAIN_KEYWORDS:
        if pat.search(text):
            return dom_legacy
    return "general"


def _normalize_number_words(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        w = match.group(0).lower()
        return _WORD_NUMBERS.get(w, match.group(0))

    return re.sub(
        r"\b(" + "|".join(_WORD_NUMBERS.keys()) + r")\b",
        _repl,
        text,
        flags=re.IGNORECASE,
    )


def _split_clauses(message: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<=[.!?\n])\s+|\n+", message) if c.strip()]


def extract_explicit_personal_facts(message: str) -> list[CandidateKnowledge]:
    """Extract unambiguous, user-scoped explicit facts while ignoring third-person or hypothetical text."""
    text = (message or "").strip()
    if len(text) < 4:
        return []

    results: list[CandidateKnowledge] = []
    seen_keys: set[str] = set()

    for clause in _split_clauses(text):
        if _HYPOTHETICAL_OR_QUESTION_RE.search(clause) or "?" in clause:
            continue
        if _THIRD_PERSON_CONTEXT_RE.search(clause):
            continue

        # 1. User Identity: Name
        for pat in _NAME_PATTERNS:
            m = pat.search(clause)
            if m:
                raw_name = m.group(1).strip(" .,!?;:\"'")
                # Trim trailing filler words like "and I live in..."
                raw_name = re.split(r"\s+(?:and|from|living|based|who)\b", raw_name, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                tokens = raw_name.split()
                if (
                    raw_name
                    and raw_name.lower() not in ASSISTANT_SELF_NAMES
                    and 1 <= len(tokens) <= 4
                    and all(t.lower() not in _NON_NAME_WORDS for t in tokens)
                    and "user.name" not in seen_keys
                ):
                    seen_keys.add("user.name")
                    results.append(
                        CandidateKnowledge(
                            key="user.name",
                            category="identity",
                            domain="general",
                            title="User Name",
                            value=raw_name,
                            content=f"The user's name is {raw_name}.",
                            scope="global",
                        )
                    )
                break

        # 2. User Identity: Location
        loc_m = _LOCATION_PATTERN.search(clause)
        if loc_m:
            raw_loc = loc_m.group(1).strip(" .,!?;:\"'")
            if raw_loc and len(raw_loc) >= 2 and "user.location" not in seen_keys:
                seen_keys.add("user.location")
                results.append(
                    CandidateKnowledge(
                        key="user.location",
                        category="identity",
                        domain="general",
                        title="User Location",
                        value=raw_loc,
                        content=f"The user lives in / is based in {raw_loc}.",
                        scope="global",
                    )
                )

        # 3. Domain Experience (explicit years/months of experience — NEVER cognitive bias)
        exp_m = _EXPERIENCE_PATTERN.search(clause)
        if exp_m:
            full_phrase = _normalize_number_words(exp_m.group(1).strip())
            subject = exp_m.group(2).strip(" .,")
            dom = infer_fact_domain(subject)
            if dom == "general":
                dom = infer_fact_domain(clause)
            fact_key = f"{dom}.experience" if dom != "general" else f"experience.{_slug(subject)}"
            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                results.append(
                    CandidateKnowledge(
                        key=fact_key,
                        category="domain_experience",
                        domain=dom,
                        title=f"{dom.replace('_', ' ').title()} Experience",
                        value=full_phrase,
                        content=f"User has {full_phrase}.",
                        scope="domain" if dom != "general" else "global",
                        proficiency_tier=classify_proficiency_tier(
                            category="domain_experience",
                            text=clause,
                            source_type="explicit_user_statement",
                            evidence_count=1,
                        ),
                    )
                )
        else:
            exp_alt = _EXPERIENCE_ALT_PATTERN.search(clause)
            if exp_alt:
                subject = exp_alt.group(1).strip(" .,")
                duration = _normalize_number_words(exp_alt.group(2).strip())
                dom = infer_fact_domain(f"{subject} {clause}")
                fact_key = f"{dom}.experience" if dom != "general" else f"experience.{_slug(subject)}"
                if fact_key not in seen_keys:
                    seen_keys.add(fact_key)
                    results.append(
                        CandidateKnowledge(
                            key=fact_key,
                            category="domain_experience",
                            domain=dom,
                            title=f"{dom.replace('_', ' ').title()} Experience",
                            value=f"{duration} in {subject}",
                            content=f"User has been {subject} for {duration}.",
                            scope="domain" if dom != "general" else "global",
                            proficiency_tier=classify_proficiency_tier(
                                category="domain_experience",
                                text=clause,
                                source_type="explicit_user_statement",
                                evidence_count=1,
                            ),
                        )
                    )

        # 4. Domain Expertise / Skills ("I work with Python", "I specialize in ...")
        work_m = _WORK_WITH_PATTERN.search(clause)
        if work_m:
            skill = work_m.group(1).strip(" .,")
            dom = infer_fact_domain(skill)
            if dom == "general":
                dom = infer_fact_domain(clause)
            fact_key = f"{dom}.expertise.{_slug(skill)[:40]}"
            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                results.append(
                    CandidateKnowledge(
                        key=fact_key,
                        category="domain_expertise",
                        domain=dom,
                        title=f"{dom.replace('_', ' ').title()} Skill: {skill[:60]}",
                        value=skill,
                        content=f"User works with / specializes in {skill}.",
                        scope="domain" if dom != "general" else "global",
                        proficiency_tier=classify_proficiency_tier(
                            category="domain_expertise",
                            text=clause,
                            source_type="explicit_user_statement",
                            evidence_count=1,
                        ),
                    )
                )

        # 5. User Role / Occupation ("I work as a ...", "I am a quant trader")
        role_m = _ROLE_PATTERN.search(clause)
        if role_m:
            role_val = role_m.group(1).strip(" .,")
            # Guard against generic non-role adjectives like "I am a bit tired"
            if (
                role_val
                and not role_val.lower().startswith(("bit ", "little ", "fan ", "beginner", "human"))
                and len(role_val.split()) <= 5
                and "user.role" not in seen_keys
            ):
                seen_keys.add("user.role")
                dom = infer_fact_domain(role_val)
                results.append(
                    CandidateKnowledge(
                        key="user.role",
                        category="identity",
                        domain=dom,
                        title="User Role / Profession",
                        value=role_val,
                        content=f"User works as / identifies professionally as: {role_val}.",
                        scope="global",
                    )
                )

        # 6. Domain Preferences vs Communication / Learning Preferences
        pref_m = _PREFER_PATTERN.search(clause)
        if pref_m:
            pref_val = pref_m.group(1).strip(" .,")
            lower_pref = pref_val.lower()
            is_comm_pref = any(
                kw in lower_pref
                for kw in (
                    "concise",
                    "detailed",
                    "brief",
                    "technical explanation",
                    "step-by-step",
                    "step by step",
                    "why-first",
                    "direct answer",
                    "practical example",
                )
            )
            if is_comm_pref:
                fact_key = f"communication.pref.{_slug(pref_val)[:48]}"
                if fact_key not in seen_keys:
                    seen_keys.add(fact_key)
                    results.append(
                        CandidateKnowledge(
                            key=fact_key,
                            category="communication_preference",
                            domain="communication",
                            title="Communication Preference",
                            value=pref_val,
                            content=f"User explicitly prefers {pref_val}.",
                            scope="global",
                        )
                    )
            else:
                dom = infer_fact_domain(f"{pref_val} {clause}")
                fact_key = f"{dom}.preference.{_slug(pref_val)[:48]}"
                if fact_key not in seen_keys:
                    seen_keys.add(fact_key)
                    results.append(
                        CandidateKnowledge(
                            key=fact_key,
                            category="domain_preference",
                            domain=dom,
                            title=f"{dom.replace('_', ' ').title()} Preference",
                            value=pref_val,
                            content=f"User explicitly prefers {pref_val}.",
                            scope="domain" if dom != "general" else "global",
                            proficiency_tier="preference",
                        )
                    )

        # 7. Distinct Interest vs Active Learning vs Theoretical Knowledge
        int_m = _INTEREST_PATTERN.search(clause)
        if int_m:
            topic = int_m.group(1).strip(" .,")
            dom = infer_fact_domain(f"{topic} {clause}")
            fact_key = f"{dom}.interest.{_slug(topic)[:45]}"
            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                results.append(
                    CandidateKnowledge(
                        key=fact_key,
                        category="domain_interest",
                        domain=dom,
                        title=f"{dom.replace('_', ' ').title()} Interest: {topic[:60]}",
                        value=topic,
                        content=f"User expressed interest in {topic}.",
                        scope="domain" if dom != "general" else "global",
                        proficiency_tier="interest",
                    )
                )

        learn_m = _LEARNING_PATTERN.search(clause)
        if learn_m:
            subject = learn_m.group(1).strip(" .,")
            dom = infer_fact_domain(f"{subject} {clause}")
            fact_key = f"{dom}.learning.{_slug(subject)[:45]}"
            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                results.append(
                    CandidateKnowledge(
                        key=fact_key,
                        category="domain_learning",
                        domain=dom,
                        title=f"Learning {subject[:60]}",
                        value=subject,
                        content=f"User is actively learning {subject}.",
                        scope="domain" if dom != "general" else "global",
                        proficiency_tier="learning",
                    )
                )

        theo_m = _THEORETICAL_PATTERN.search(clause)
        if theo_m:
            concept = theo_m.group(1).strip(" .,")
            dom = infer_fact_domain(f"{concept} {clause}")
            fact_key = f"{dom}.knowledge.{_slug(concept)[:45]}"
            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                results.append(
                    CandidateKnowledge(
                        key=fact_key,
                        category="domain_knowledge",
                        domain=dom,
                        title=f"Conceptual Knowledge: {concept[:60]}",
                        value=concept,
                        content=f"User understands concepts of {concept}.",
                        scope="domain" if dom != "general" else "global",
                        proficiency_tier="theoretical_knowledge",
                    )
                )

    return results
