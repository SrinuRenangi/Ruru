"""Canonical extensible domain hierarchy, parent-child taxonomy, and proficiency tier separation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.personalization.schemas import ProficiencyTier


@dataclass(frozen=True)
class DomainSpec:
    """Metadata specification for a canonical cognitive/knowledge domain."""

    domain: str
    display_name: str
    parent_domain: str | None
    description: str
    related_subjects: tuple[str, ...]
    keywords_pattern: re.Pattern[str]


CANONICAL_DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    # Finance hierarchy (checked child-before-parent where specific, with parent lookup intact)
    DomainSpec(
        domain="trading_strategies",
        display_name="Trading Strategies",
        parent_domain="trading",
        description="Entry/exit frameworks, swing/intraday execution, breakout setups, and strategy backtesting.",
        related_subjects=("swing trading", "breakout", "intraday", "scalping", "backtesting", "momentum"),
        keywords_pattern=re.compile(
            r"\b(swing trading|intraday|day trading|scalping|breakout strateg|mean reversion|backtest)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="risk_management",
        display_name="Risk Management",
        parent_domain="finance",
        description="Position sizing, stop-loss discipline, drawdown limits, and portfolio risk budgeting.",
        related_subjects=("stop-loss", "position sizing", "drawdown", "kelly", "risk-reward", "hedging"),
        keywords_pattern=re.compile(
            r"\b(stop[- ]loss|position sizing|drawdown|risk management|risk[- ]reward|kelly criterion)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="portfolio_management",
        display_name="Portfolio Management",
        parent_domain="finance",
        description="Asset allocation, diversification, rebalancing, and multi-asset return management.",
        related_subjects=("asset allocation", "rebalancing", "diversification", "portfolio", "mutual fund"),
        keywords_pattern=re.compile(
            r"\b(portfolio management|asset allocation|rebalanc|diversification|index fund|etf portfolio)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="stock_market",
        display_name="Stock Market",
        parent_domain="finance",
        description="Equities, market indices, earnings analysis, and exchange microstructure.",
        related_subjects=("equities", "nifty", "sensex", "earnings", "ipo", "market cap"),
        keywords_pattern=re.compile(
            r"\b(stock market|nifty|sensex|equities|ipo|share price|quarterly earnings)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="trading",
        display_name="Trading & Financial Markets",
        parent_domain="finance",
        description="Active market participation, order execution, technical analysis, and trading psychology.",
        related_subjects=("trading", "technical analysis", "candlestick", "options", "futures", "price action"),
        keywords_pattern=re.compile(
            r"\b(swing trading|intraday|day trading|options|futures|stop[- ]loss|candlestick|"
            r"losing position|position sizing|disposition effect|loss aversion|breakout|"
            r"scalping|chart|technical analysis|trading|trader|forex|price action)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="finance",
        display_name="Finance & Macroeconomics",
        parent_domain=None,
        description="Investing, macroeconomic policy, banking, valuation, corporate finance, and personal wealth.",
        related_subjects=("investing", "macroeconomics", "rbi", "inflation", "valuation", "tax", "banking"),
        keywords_pattern=re.compile(
            r"\b(stock|market|nifty|sensex|rbi|inflation|gdp|economy|economic|tariff|budget|"
            r"interest rate|crypto|bitcoin|invest|investing|portfolio|tax|bank|earnings|valuation|finance)\b",
            re.IGNORECASE,
        ),
    ),
    # Artificial Intelligence & Machine Learning hierarchy
    DomainSpec(
        domain="agentic_ai",
        display_name="Agentic AI",
        parent_domain="ai_ml",
        description="Autonomous tool-calling agents, multi-step planning, memory, verification, and cognitive twins.",
        related_subjects=("tool calling", "orchestrator", "cognitive twin", "agentic", "memory", "rag"),
        keywords_pattern=re.compile(
            r"\b(agentic ai|agent orchestrat|tool calling|cognitive twin|multi[- ]agent|autonomous agent|ruru)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="llms",
        display_name="Large Language Models",
        parent_domain="ai_ml",
        description="Local and frontier language models, Ollama inference, prompt design, and token budgeting.",
        related_subjects=("llm", "qwen", "ollama", "prompt engineering", "context window", "quantization"),
        keywords_pattern=re.compile(
            r"\b(llm|large language model|qwen|ollama|token budget|quantization|fine[- ]tuning|lora)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="ai_application_development",
        display_name="AI Application Development",
        parent_domain="ai_ml",
        description="End-to-end engineering of local-first AI products, streaming UX, and grounding pipelines.",
        related_subjects=("ai app", "streaming", "citations", "grounding", "evaluation"),
        keywords_pattern=re.compile(
            r"\b(ai application|ai assistant|rag pipeline|grounding|citation validation)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="machine_learning",
        display_name="Machine Learning",
        parent_domain="ai_ml",
        description="Statistical learning, neural networks, feature engineering, and model training.",
        related_subjects=("supervised learning", "neural networks", "pytorch", "embeddings", "scikit-learn"),
        keywords_pattern=re.compile(
            r"\b(machine learning|deep learning|neural network|pytorch|tensorflow|scikit[- ]learn|gradient)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="ai_ml",
        display_name="Artificial Intelligence & Machine Learning",
        parent_domain="technology",
        description="Broad AI/ML architecture, local LLM workflows, agentic systems, and applied intelligence.",
        related_subjects=("agentic ai", "llms", "machine learning", "ai application development", "embeddings"),
        keywords_pattern=re.compile(
            r"\b(ai|ml|machine learning|deep learning|llm|qwen|ollama|rag|neural|"
            r"transformer|fine[- ]tuning|agentic|embedding|artificial intelligence)\b",
            re.IGNORECASE,
        ),
    ),
    # Software Engineering & Technology hierarchy
    DomainSpec(
        domain="software_engineering",
        display_name="Software Engineering & Development",
        parent_domain="technology",
        description="Full-stack architecture, API design, database schemas, testing, and maintainable systems.",
        related_subjects=("fastapi", "react", "typescript", "sqlite", "testing", "system design", "api"),
        keywords_pattern=re.compile(
            r"\b(software engineering|system design|microservice|microservices|fastapi|"
            r"react|typescript|architecture|backend|frontend|api|sqlite|testing|refactor|pydantic)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="technology",
        display_name="Technology & Automation",
        parent_domain=None,
        description="Programming languages, automation tooling, databases, developer workflows, and computing.",
        related_subjects=("python", "javascript", "sql", "automation", "linux", "cloud", "databases"),
        keywords_pattern=re.compile(
            r"\b(python|javascript|java|c\+\+|rust|go|sql|code|debug|database|algorithm|git|linux|cloud|automation|tech)\b",
            re.IGNORECASE,
        ),
    ),
    # Business, Entrepreneurship, Marketing
    DomainSpec(
        domain="entrepreneurship",
        display_name="Entrepreneurship & Startups",
        parent_domain="business",
        description="Company building, indie SaaS products, MVPs, bootstrapping, and venture strategy.",
        related_subjects=("startup", "founder", "bootstrapping", "mvp", "indie saas", "fundraising"),
        keywords_pattern=re.compile(
            r"\b(entrepreneurship|startup|founder|bootstrapping|fundraising|saas|indie hacker|mvp|pitch)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="digital_marketing",
        display_name="Digital Marketing",
        parent_domain="business",
        description="Audience growth, SEO, content funnels, conversion optimization, and paid acquisition.",
        related_subjects=("seo", "digital marketing", "content marketing", "funnel", "conversion", "ads"),
        keywords_pattern=re.compile(
            r"\b(digital marketing|seo|content marketing|conversion rate|ad campaign|social media growth|email funnel)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="business",
        display_name="Business & Strategy",
        parent_domain=None,
        description="Business strategy, pricing, operations, customer discovery, and organizational execution.",
        related_subjects=("strategy", "pricing", "revenue", "operations", "marketing", "product management"),
        keywords_pattern=re.compile(
            r"\b(product|strategy|pricing|revenue|customer|roadmap|management|enterprise|operations|hiring|growth|business)\b",
            re.IGNORECASE,
        ),
    ),
    # Education, Learning, Design, Communication, Decision-Making
    DomainSpec(
        domain="learning",
        display_name="Learning & Skill Acquisition",
        parent_domain="education",
        description="How Srivan studies new subjects, internalizes internals, and structures skill progression.",
        related_subjects=("study", "first principles", "mental models", "curriculum", "practice"),
        keywords_pattern=re.compile(
            r"\b(learn|learning|memorize|concept|tutorial|roadmap to learn|studying)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="education",
        display_name="Education",
        parent_domain=None,
        description="Formal study, coursework, teaching, and academic foundations.",
        related_subjects=("curriculum", "course", "degree", "university", "teaching"),
        keywords_pattern=re.compile(
            r"\b(education|teaching|curriculum|course|degree|university|school)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="creative_design",
        display_name="Creative Work & Design",
        parent_domain=None,
        description="Visual UI craft, animation, motion design, interactive web previews, and creative writing.",
        related_subjects=("ui design", "css animation", "visual design", "typography", "interactive canvas"),
        keywords_pattern=re.compile(
            r"\b(ui design|ux design|css animation|visual design|creative|illustration|figma|motion|canvas)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="communication",
        display_name="Communication & Writing",
        parent_domain=None,
        description="Technical explanations, persuasive writing, presentations, and collaboration style.",
        related_subjects=("writing", "presentation", "clarity", "negotiation", "tone"),
        keywords_pattern=re.compile(
            r"\b(write an email|presentation|communicate|tone|persuasion|negotiation|writing)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="personal_decision_making",
        display_name="Personal Decision-Making",
        parent_domain=None,
        description="Evaluative tradeoffs, career choices, long-term priorities, and cognitive debiasing.",
        related_subjects=("tradeoffs", "priorities", "career decisions", "risk tolerance", "goals"),
        keywords_pattern=re.compile(
            r"\b(decision|career choice|should i|tradeoff|dilemma|choose between|life goal)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="science",
        display_name="Science & Research",
        parent_domain=None,
        description="Scientific inquiry, peer-reviewed research, physics, biology, and empirical methodology.",
        related_subjects=("research", "experiment", "physics", "biology", "peer-reviewed"),
        keywords_pattern=re.compile(
            r"\b(physics|chemistry|biology|quantum|climate|research|experiment|genome|space|astronomy|neuroscience|paper|peer[- ]reviewed|hypothesis)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="health",
        display_name="Health & Wellness",
        parent_domain=None,
        description="Medical news, nutrition, fitness, and personal well-being.",
        related_subjects=("health", "nutrition", "exercise", "medical", "sleep"),
        keywords_pattern=re.compile(
            r"\b(health|medical|medicine|vaccine|symptom|diagnosis|nutrition|exercise|mental health|clinical|disease|who)\b",
            re.IGNORECASE,
        ),
    ),
    DomainSpec(
        domain="news_current_affairs",
        display_name="News & Current Affairs",
        parent_domain=None,
        description="Real-time current events, policy developments, and verified world reporting.",
        related_subjects=("world news", "policy", "elections", "geopolitics", "weather"),
        keywords_pattern=re.compile(
            r"\b(latest|today|yesterday|breaking|news|election|parliament|government|minister|policy|summit|treaty|war|conflict|weather|forecast|headline|update)\b",
            re.IGNORECASE,
        ),
    ),
)

DOMAIN_SPEC_MAP: dict[str, DomainSpec] = {spec.domain: spec for spec in CANONICAL_DOMAIN_SPECS}

DEFAULT_PROFILE_DOMAINS: tuple[str, ...] = (
    "trading",
    "finance",
    "technology",
    "software_engineering",
    "ai_ml",
    "business",
    "entrepreneurship",
    "digital_marketing",
    "education",
    "learning",
    "creative_design",
    "communication",
    "personal_decision_making",
)

# Text cues strictly separating interest -> learning -> theoretical -> practical -> professional -> expertise
_INTEREST_CUE_RE = re.compile(
    r"\b(interested in|curious about|fascinated by|would love to explore|intrigued by)\b",
    re.IGNORECASE,
)
_LEARNING_CUE_RE = re.compile(
    r"\b(am learning|currently learning|studying|taking a course|practicing|trying to learn|beginner in|new to)\b",
    re.IGNORECASE,
)
_THEORETICAL_CUE_RE = re.compile(
    r"\b(understand(?:s)? the theory|know(?:s)? the concepts|read about|theoretical|studied principles)\b",
    re.IGNORECASE,
)
_PROFESSIONAL_CUE_RE = re.compile(
    r"\b(work professionally|work as a|worked as a|full[- ]time|production career|client work|professionally)\b",
    re.IGNORECASE,
)
_PRACTICAL_CUE_RE = re.compile(
    r"\b(built|implemented|developed|created|tested|deployed|traded|work with|works with|"
    r"primarily use|specialize in|code in|experience|years?|months?)\b",
    re.IGNORECASE,
)
_YEARS_RE = re.compile(r"\b(\d+)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


def resolve_domain_spec(domain_slug: str) -> DomainSpec | None:
    return DOMAIN_SPEC_MAP.get((domain_slug or "").strip().lower())


def get_parent_domain(domain_slug: str) -> str | None:
    spec = resolve_domain_spec(domain_slug)
    return spec.parent_domain if spec is not None else None


def get_child_domains(parent_slug: str, known_domains: dict[str, str | None] | None = None) -> list[str]:
    norm_parent = (parent_slug or "").strip().lower()
    children: list[str] = []
    for spec in CANONICAL_DOMAIN_SPECS:
        if spec.parent_domain == norm_parent and spec.domain not in children:
            children.append(spec.domain)
    if known_domains:
        for dom, par in known_domains.items():
            if par == norm_parent and dom not in children:
                children.append(dom)
    return children


def detect_domain_from_specs(text: str, *, include_children: bool = False) -> str:
    """Detect the best-matching canonical domain, keeping high-level domain focus unless child is specific."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "general"

    # Match child specializations only when requested; otherwise match core domains in specificity order
    for spec in CANONICAL_DOMAIN_SPECS:
        if not include_children and spec.domain in (
            "trading_strategies",
            "risk_management",
            "portfolio_management",
            "stock_market",
            "agentic_ai",
            "llms",
            "ai_application_development",
            "machine_learning",
        ):
            continue
        if spec.keywords_pattern.search(cleaned):
            return spec.domain
    return "general"


def classify_proficiency_tier(
    *,
    category: str,
    text: str,
    source_type: str = "inferred",
    evidence_count: int = 1,
    explicit_tier: str | None = None,
) -> ProficiencyTier:
    """Strictly separate interest, learning, theoretical knowledge, practical, professional, and expertise."""
    valid_tiers: frozenset[str] = frozenset(
        {
            "interest",
            "learning",
            "theoretical_knowledge",
            "practical_experience",
            "professional_experience",
            "expertise",
            "preference",
            "unknown",
        }
    )
    if explicit_tier and explicit_tier in valid_tiers and explicit_tier != "unknown":
        # Even if caller passes "expertise", require real evidence thresholds before granting expertise
        if explicit_tier == "expertise":
            years_m = _YEARS_RE.search(text or "")
            years_val = int(years_m.group(1)) if years_m else 0
            if evidence_count >= 2 or (years_val >= 3 and source_type != "inferred" and evidence_count >= 2):
                return "expertise"
            if _PROFESSIONAL_CUE_RE.search(text or "") or years_val >= 1:
                return "professional_experience"
            return "practical_experience"
        return explicit_tier  # type: ignore[return-value]

    blob = (text or "").strip()
    if category in ("domain_preference", "communication_preference", "learning_preference"):
        return "preference"
    if category == "domain_interest" or (_INTEREST_CUE_RE.search(blob) and not _PRACTICAL_CUE_RE.search(blob)):
        return "interest"
    if category == "domain_learning" or _LEARNING_CUE_RE.search(blob):
        return "learning"
    if category == "domain_project":
        return "practical_experience"
    if _THEORETICAL_CUE_RE.search(blob) and not _PRACTICAL_CUE_RE.search(blob):
        return "theoretical_knowledge"

    years_m = _YEARS_RE.search(blob)
    years_val = int(years_m.group(1)) if years_m else 0

    if category == "domain_expertise":
        # NEVER assign full "expertise" from 1 single statement or uncorroborated single claim
        if evidence_count >= 2 and (years_val >= 3 or _PROFESSIONAL_CUE_RE.search(blob) or source_type != "inferred"):
            return "expertise"
        if _PROFESSIONAL_CUE_RE.search(blob) or years_val >= 2:
            return "professional_experience"
        if _PRACTICAL_CUE_RE.search(blob):
            return "practical_experience"
        return "theoretical_knowledge" if category == "domain_expertise" else "unknown"

    if category == "domain_experience":
        if evidence_count >= 3 and years_val >= 3 and _PROFESSIONAL_CUE_RE.search(blob):
            return "expertise"
        if _PROFESSIONAL_CUE_RE.search(blob):
            return "professional_experience"
        if _PRACTICAL_CUE_RE.search(blob) or years_val >= 1:
            return "practical_experience"
        return "practical_experience"

    if category == "domain_knowledge":
        if _LEARNING_CUE_RE.search(blob):
            return "learning"
        if _INTEREST_CUE_RE.search(blob):
            return "interest"
        if _PRACTICAL_CUE_RE.search(blob):
            return "practical_experience"
        if blob:
            return "theoretical_knowledge"
        return "unknown"

    return "unknown"
