"""FastAPI dependency providers."""

from functools import lru_cache
from pathlib import Path

from fastapi import Depends

from app.agent.execution_context import SessionContextManager
from app.agent.orchestrator import AgentOrchestrator
from app.agent.tool_executor import ToolExecutor
from app.agent.tool_registry import ToolRegistry, create_default_tool_registry
from app.companion.service import WindowsLocalCompanion
from app.config import Settings, get_settings
from app.db.database import DatabaseManager
from app.db.repository import ConversationRepository
from app.db.settings_repository import SettingsRepository
from app.personalization.cleanup import NonDestructiveCleanupService
from app.personalization.cognitive_twin import CognitiveTwinEngine
from app.personalization.discovery_engine import GuidedDiscoveryEngine
from app.personalization.domain_consolidator import DomainConsolidationEngine
from app.personalization.historical_ingestion import HistoricalIngestionService
from app.personalization.learning_manager import LearningManager
from app.personalization.memory_manager import MemoryManager
from app.personalization.pattern_extractor import PatternExtractor
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine
from app.personalization.personalizer import ResponsePersonalizer
from app.personalization.profile_manager import ProfileManager
from app.research.brave_search import BraveSearchProvider
from app.research.browser_reader import BrowserReader
from app.research.free_search import FreeSearchProvider
from app.research.webpage_reader import WebpageReader
from app.schemas.settings import EffectiveResearchSettings
from app.services.ollama_service import OllamaService
from app.skills.governance import SkillGovernanceEngine, build_full_skill_registry


def get_ollama_service(settings: Settings = Depends(get_settings)) -> OllamaService:
    """Provide an OllamaService instance configured from environment settings."""
    return OllamaService(
        base_url=settings.normalized_ollama_url,
        default_model=settings.ollama_model,
        timeout=settings.ollama_request_timeout,
        fallback_model=settings.ollama_fallback_model,
        enable_thinking=settings.ollama_enable_thinking,
    )


@lru_cache
def _cached_database_manager(
    db_path: str,
    busy_timeout_ms: int,
    enable_wal: bool,
) -> DatabaseManager:
    return DatabaseManager(
        database_path=Path(db_path),
        busy_timeout_ms=busy_timeout_ms,
        enable_wal=enable_wal,
    )


def get_database_manager(
    settings: Settings = Depends(get_settings),
) -> DatabaseManager:
    """Provide the shared SQLite DatabaseManager instance."""
    return _cached_database_manager(
        db_path=str(settings.resolved_database_path),
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
        enable_wal=settings.sqlite_enable_wal,
    )


def get_conversation_repository(
    db: DatabaseManager = Depends(get_database_manager),
) -> ConversationRepository:
    """Provide a ConversationRepository bound to the shared DatabaseManager."""
    return ConversationRepository(db)


def get_settings_repository(
    settings: Settings = Depends(get_settings),
    db: DatabaseManager = Depends(get_database_manager),
) -> SettingsRepository:
    """Provide a SettingsRepository seeded with backend defaults and server caps."""
    defaults = EffectiveResearchSettings(
        research_mode="auto",
        default_country=settings.brave_country.strip().upper(),
        search_language=settings.brave_search_lang.strip().lower(),
        ui_language=settings.brave_ui_lang.strip(),
        timezone=settings.default_timezone.strip(),
        default_news_freshness="auto",
        default_search_results=min(5, settings.research_max_results_per_search),
        enable_browser_fallback=settings.browser_enabled,
    )
    return SettingsRepository(
        db=db,
        defaults=defaults,
        max_search_results_cap=settings.research_max_results_per_search,
    )


@lru_cache
def _cached_search_provider(
    api_key: str,
    country: str,
    search_lang: str,
    ui_lang: str,
    timeout: float,
    max_results_per_search: int,
) -> BraveSearchProvider:
    return BraveSearchProvider(
        api_key=api_key,
        country=country,
        search_lang=search_lang,
        ui_lang=ui_lang,
        timeout=timeout,
        max_results_per_search=max_results_per_search,
    )


@lru_cache
def _cached_free_search_provider(
    country: str,
    search_lang: str,
    ui_lang: str,
    timeout: float,
    max_results_per_search: int,
) -> FreeSearchProvider:
    return FreeSearchProvider(
        country=country,
        search_lang=search_lang,
        ui_lang=ui_lang,
        timeout=timeout,
        max_results_per_search=max_results_per_search,
    )


def get_search_provider(
    settings: Settings = Depends(get_settings),
) -> FreeSearchProvider | BraveSearchProvider:
    """Provide the configured search provider (free DDGS+RSS by default, or optional Brave)."""
    if settings.search_provider == "brave":
        return _cached_search_provider(
            api_key=settings.brave_search_api_key,
            country=settings.brave_country,
            search_lang=settings.brave_search_lang,
            ui_lang=settings.brave_ui_lang,
            timeout=settings.brave_search_timeout,
            max_results_per_search=settings.research_max_results_per_search,
        )
    return _cached_free_search_provider(
        country=settings.brave_country,
        search_lang=settings.brave_search_lang,
        ui_lang=settings.brave_ui_lang,
        timeout=settings.brave_search_timeout,
        max_results_per_search=settings.research_max_results_per_search,
    )


def get_webpage_reader(
    settings: Settings = Depends(get_settings),
) -> WebpageReader:
    """Provide a configured safe WebpageReader instance."""
    return WebpageReader(
        timeout=settings.research_webpage_timeout,
        max_response_bytes=settings.research_max_response_bytes,
        max_extracted_chars=settings.research_max_extracted_chars,
        max_redirects=settings.research_max_redirects,
    )


@lru_cache
def _cached_browser_reader(
    enabled: bool,
    navigation_timeout_ms: int,
    max_content_chars: int,
    max_redirects: int,
    render_wait_ms: int,
    max_subresources: int,
) -> BrowserReader:
    return BrowserReader(
        enabled=enabled,
        navigation_timeout_ms=navigation_timeout_ms,
        max_content_chars=max_content_chars,
        max_redirects=max_redirects,
        render_wait_ms=render_wait_ms,
        max_subresources=max_subresources,
    )


def get_browser_reader(
    settings: Settings = Depends(get_settings),
) -> BrowserReader:
    """Provide the shared managed Playwright BrowserReader instance."""
    return _cached_browser_reader(
        enabled=settings.browser_enabled,
        navigation_timeout_ms=settings.browser_navigation_timeout,
        max_content_chars=settings.browser_max_content_chars,
        max_redirects=settings.browser_max_redirects,
        render_wait_ms=settings.browser_render_wait_ms,
        max_subresources=settings.browser_max_subresources,
    )


@lru_cache
def _cached_session_manager(db_path: str) -> SessionContextManager:
    # Cache key binds to configured database path so tests with overridden paths stay isolated
    db_mgr = _cached_database_manager(
        db_path=db_path,
        busy_timeout_ms=get_settings().sqlite_busy_timeout_ms,
        enable_wal=get_settings().sqlite_enable_wal,
    )
    return SessionContextManager(repository=ConversationRepository(db_mgr))


def get_session_manager(
    settings: Settings = Depends(get_settings),
) -> SessionContextManager:
    """Return the persistent SQLite-backed SessionContextManager."""
    return _cached_session_manager(str(settings.resolved_database_path))


def get_profile_manager(
    db: DatabaseManager = Depends(get_database_manager),
) -> ProfileManager:
    """Provide the persistent Personal Cognitive Intelligence ProfileManager."""
    return ProfileManager(db=db)


def get_cleanup_service(
    settings: Settings = Depends(get_settings),
    db: DatabaseManager = Depends(get_database_manager),
) -> NonDestructiveCleanupService:
    """Provide the non-destructive reversible memory cleanup service."""
    return NonDestructiveCleanupService(
        db=db,
        db_file_path=settings.resolved_database_path,
    )


def get_domain_consolidator(
    db: DatabaseManager = Depends(get_database_manager),
) -> DomainConsolidationEngine:
    """Provide the domain intelligence consolidation engine."""
    return DomainConsolidationEngine(db=db)


def get_historical_ingestion_service(
    settings: Settings = Depends(get_settings),
    db: DatabaseManager = Depends(get_database_manager),
    profile_manager: ProfileManager = Depends(get_profile_manager),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> HistoricalIngestionService:
    """Provide the resumable batch historical conversation ingestion service."""
    return HistoricalIngestionService(
        db=db,
        profile_manager=profile_manager,
        pattern_extractor=PatternExtractor(ollama_service=ollama_service),
    )


def get_memory_manager(
    db: DatabaseManager = Depends(get_database_manager),
    repo: ConversationRepository = Depends(get_conversation_repository),
) -> MemoryManager:
    """Provide the three-layer MemoryManager separating conversation, knowledge, and cognitive profile."""
    return MemoryManager(db=db, conversation_repo=repo)


@lru_cache
def _cached_pcm_engine(
    db_path: str,
    ollama_url: str,
    ollama_model: str,
    ollama_timeout: float,
) -> PersonalCognitiveModelEngine:
    app_settings = get_settings()
    db_mgr = _cached_database_manager(
        db_path=db_path,
        busy_timeout_ms=app_settings.sqlite_busy_timeout_ms,
        enable_wal=app_settings.sqlite_enable_wal,
    )
    ollama_svc = OllamaService(
        base_url=ollama_url,
        default_model=ollama_model,
        timeout=ollama_timeout,
        fallback_model=app_settings.ollama_fallback_model,
        enable_thinking=app_settings.ollama_enable_thinking,
    )
    profile_mgr = ProfileManager(db=db_mgr)
    mem_mgr = MemoryManager(db=db_mgr, conversation_repo=ConversationRepository(db_mgr))
    return PersonalCognitiveModelEngine(
        db=db_mgr,
        profile_manager=profile_mgr,
        memory_manager=mem_mgr,
        ollama_service=ollama_svc,
    )


def get_pcm_engine(
    settings: Settings = Depends(get_settings),
) -> PersonalCognitiveModelEngine:
    """Provide the shared Personal Cognitive Model consolidation engine."""
    return _cached_pcm_engine(
        db_path=str(settings.resolved_database_path),
        ollama_url=settings.normalized_ollama_url,
        ollama_model=settings.ollama_model,
        ollama_timeout=settings.ollama_request_timeout,
    )


def get_discovery_engine(
    db: DatabaseManager = Depends(get_database_manager),
    profile_manager: ProfileManager = Depends(get_profile_manager),
    memory_manager: MemoryManager = Depends(get_memory_manager),
    ollama_service: OllamaService = Depends(get_ollama_service),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> GuidedDiscoveryEngine:
    """Provide the Guided Cognitive Discovery engine integrated with PCI."""
    return GuidedDiscoveryEngine(
        db=db,
        profile_manager=profile_manager,
        memory_manager=memory_manager,
        ollama_service=ollama_service,
        pcm_engine=pcm_engine,
    )


def get_response_personalizer(
    profile_manager: ProfileManager = Depends(get_profile_manager),
    memory_manager: MemoryManager = Depends(get_memory_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
) -> ResponsePersonalizer:
    """Provide the PCM-integrated, domain-aware ResponsePersonalizer."""
    return ResponsePersonalizer(
        profile_manager=profile_manager,
        memory_manager=memory_manager,
        pcm_engine=pcm_engine,
    )


def get_cognitive_twin_engine(
    db: DatabaseManager = Depends(get_database_manager),
    profile_manager: ProfileManager = Depends(get_profile_manager),
    memory_manager: MemoryManager = Depends(get_memory_manager),
    pcm_engine: PersonalCognitiveModelEngine = Depends(get_pcm_engine),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> CognitiveTwinEngine:
    """Provide the Cognitive Twin & Decision Prediction engine."""
    return CognitiveTwinEngine(
        db=db,
        profile_manager=profile_manager,
        memory_manager=memory_manager,
        pcm_engine=pcm_engine,
        ollama_service=ollama_service,
    )


@lru_cache
def _cached_learning_manager(
    db_path: str,
    ollama_url: str,
    ollama_model: str,
    ollama_timeout: float,
) -> LearningManager:
    app_settings = get_settings()
    db_mgr = _cached_database_manager(
        db_path=db_path,
        busy_timeout_ms=app_settings.sqlite_busy_timeout_ms,
        enable_wal=app_settings.sqlite_enable_wal,
    )
    ollama_svc = OllamaService(
        base_url=ollama_url,
        default_model=ollama_model,
        timeout=ollama_timeout,
        fallback_model=app_settings.ollama_fallback_model,
        enable_thinking=app_settings.ollama_enable_thinking,
    )
    profile_mgr = ProfileManager(db=db_mgr)
    extractor = PatternExtractor(ollama_service=ollama_svc)
    hist_svc = HistoricalIngestionService(
        db=db_mgr,
        profile_manager=profile_mgr,
        pattern_extractor=extractor,
    )
    pcm_eng = _cached_pcm_engine(
        db_path=db_path,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        ollama_timeout=ollama_timeout,
    )
    return LearningManager(
        db=db_mgr,
        profile_manager=profile_mgr,
        pattern_extractor=extractor,
        historical_ingestion=hist_svc,
        pcm_engine=pcm_eng,
    )


def get_learning_manager(
    settings: Settings = Depends(get_settings),
) -> LearningManager:
    """Provide the shared persistent LearningManager instance bound to configured DB/Ollama."""
    return _cached_learning_manager(
        db_path=str(settings.resolved_database_path),
        ollama_url=settings.normalized_ollama_url,
        ollama_model=settings.ollama_model,
        ollama_timeout=settings.ollama_request_timeout,
    )


def get_tool_registry(
    search_provider: BraveSearchProvider = Depends(get_search_provider),
    webpage_reader: WebpageReader = Depends(get_webpage_reader),
    browser_reader: BrowserReader = Depends(get_browser_reader),
) -> ToolRegistry:
    """Provide the explicit allowlist registry of local and research tools."""
    return create_default_tool_registry(
        search_provider=search_provider,
        webpage_reader=webpage_reader,
        browser_reader=browser_reader,
    )


@lru_cache
def _cached_windows_companion(
    enabled: bool,
    host: str,
    port: int,
    auth_token: str,
    screenshot_dir: str,
) -> WindowsLocalCompanion:
    return WindowsLocalCompanion(
        enabled=enabled,
        host=host,
        port=port,
        auth_token=auth_token,
        screenshot_dir=Path(screenshot_dir),
    )


def get_windows_companion(
    settings: Settings = Depends(get_settings),
) -> WindowsLocalCompanion:
    """Provide the loopback-secured Windows Local Companion adapter."""
    return _cached_windows_companion(
        enabled=settings.companion_enabled,
        host=settings.companion_host,
        port=settings.companion_port,
        auth_token=settings.companion_auth_token,
        screenshot_dir=str(Path(settings.data_dir) / "screenshots"),
    )


@lru_cache
def _cached_skill_governance(
    db_path: str,
    workspace_root: str,
    companion_enabled: bool,
    companion_host: str,
    companion_port: int,
    companion_auth_token: str,
    screenshot_dir: str,
    tool_timeout: float,
) -> SkillGovernanceEngine:
    app_settings = get_settings()
    db_mgr = _cached_database_manager(
        db_path=db_path,
        busy_timeout_ms=app_settings.sqlite_busy_timeout_ms,
        enable_wal=app_settings.sqlite_enable_wal,
    )
    companion = _cached_windows_companion(
        enabled=companion_enabled,
        host=companion_host,
        port=companion_port,
        auth_token=companion_auth_token,
        screenshot_dir=screenshot_dir,
    )
    registry = build_full_skill_registry(
        workspace_root=Path(workspace_root),
        companion=companion,
        search_provider=get_search_provider(app_settings),
        webpage_reader=get_webpage_reader(app_settings),
        browser_reader=get_browser_reader(app_settings),
    )
    return SkillGovernanceEngine(
        db=db_mgr,
        registry=registry,
        companion=companion,
        tool_timeout_seconds=tool_timeout,
    )


def get_skill_governance(
    settings: Settings = Depends(get_settings),
) -> SkillGovernanceEngine:
    """Provide the governed Skill Registry & execution engine."""
    return _cached_skill_governance(
        db_path=str(settings.resolved_database_path),
        workspace_root=settings.skills_workspace_root,
        companion_enabled=settings.companion_enabled,
        companion_host=settings.companion_host,
        companion_port=settings.companion_port,
        companion_auth_token=settings.companion_auth_token,
        screenshot_dir=str(Path(settings.data_dir) / "screenshots"),
        tool_timeout=settings.agent_tool_timeout_seconds,
    )


def get_agent_orchestrator(
    settings: Settings = Depends(get_settings),
    ollama_service: OllamaService = Depends(get_ollama_service),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    session_manager: SessionContextManager = Depends(get_session_manager),
    settings_repository: SettingsRepository = Depends(get_settings_repository),
    personalizer: ResponsePersonalizer = Depends(get_response_personalizer),
    learning_manager: LearningManager = Depends(get_learning_manager),
    discovery_engine: GuidedDiscoveryEngine = Depends(get_discovery_engine),
    cognitive_twin_engine: CognitiveTwinEngine = Depends(get_cognitive_twin_engine),
) -> AgentOrchestrator:
    """Provide a configured AgentOrchestrator instance."""
    tool_executor = ToolExecutor(
        registry=tool_registry,
        tool_timeout_seconds=max(
            settings.agent_tool_timeout_seconds,
            (settings.browser_navigation_timeout / 1000.0) + 15.0,
        ),
        max_output_chars=settings.agent_max_tool_output_chars,
    )
    return AgentOrchestrator(
        ollama_service=ollama_service,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        session_manager=session_manager,
        max_iterations=settings.agent_max_iterations,
        max_execution_seconds=settings.agent_max_execution_seconds,
        max_search_calls=settings.research_max_search_calls,
        max_webpage_reads=settings.research_max_webpage_reads,
        max_browser_pages=settings.browser_max_pages_per_execution,
        min_full_text_broad=settings.research_min_full_text_broad,
        min_full_text_narrow=settings.research_min_full_text_narrow,
        enable_fallback_reading=settings.research_enable_fallback_reading,
        enable_grounding_review=settings.research_enable_grounding_review,
        default_timezone=settings.default_timezone,
        settings_loader=settings_repository.get_effective_settings,
        personalizer=personalizer,
        learning_manager=learning_manager,
        discovery_engine=discovery_engine,
        cognitive_twin_engine=cognitive_twin_engine,
    )
