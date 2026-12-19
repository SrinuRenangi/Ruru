import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Globe,
  Loader2,
  Monitor,
  RotateCcw,
  Save,
  Shield,
  SlidersHorizontal,
  X,
  AlertCircle,
} from "lucide-react";
import type {
  AppSettings,
  HealthResponse,
  NewsFreshnessPreference,
  OllamaStatus,
  ResearchMode,
  SearchProviderStatus,
} from "../types/chat";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  settings: AppSettings | null;
  ollamaStatus: OllamaStatus | null;
  searchStatus: SearchProviderStatus | null;
  healthStatus: HealthResponse | null;
  backendReachable: boolean;
  onSave: (patch: Partial<AppSettings>) => Promise<void>;
  onReset: () => Promise<void>;
}

const MODE_OPTIONS: Array<{
  value: ResearchMode;
  title: string;
  description: string;
}> = [
  {
    value: "auto",
    title: "Automatic Research (Default)",
    description:
      "Answers stable knowledge locally and automatically runs News/Web search + full-text verification when current information is needed.",
  },
  {
    value: "always_research",
    title: "Always Research",
    description:
      "Performs live News or Web search and full-text verification for every new user question.",
  },
  {
    value: "local_only",
    title: "Local Only",
    description:
      "Disables all internet search and browser tools. Uses local Qwen, date/time, and calculator tools only.",
  },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  settings,
  ollamaStatus,
  searchStatus,
  healthStatus,
  backendReachable,
  onSave,
  onReset,
}) => {
  const [researchMode, setResearchMode] = useState<ResearchMode>("auto");
  const [defaultCountry, setDefaultCountry] = useState("IN");
  const [searchLanguage, setSearchLanguage] = useState("en");
  const [uiLanguage, setUiLanguage] = useState("en-IN");
  const [timezone, setTimezone] = useState("Asia/Kolkata");
  const [freshness, setFreshness] = useState<NewsFreshnessPreference>("auto");
  const [searchResults, setSearchResults] = useState(5);
  const [enableBrowserFallback, setEnableBrowserFallback] = useState(true);

  const [isSaving, setIsSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ type: "ok" | "err"; text: string } | null>(null);

  useEffect(() => {
    if (!settings || !isOpen) return;
    setResearchMode(settings.research_mode);
    setDefaultCountry(settings.default_country);
    setSearchLanguage(settings.search_language);
    setUiLanguage(settings.ui_language);
    setTimezone(settings.timezone);
    setFreshness(settings.default_news_freshness);
    setSearchResults(settings.default_search_results);
    setEnableBrowserFallback(settings.enable_browser_fallback);
    setFeedback(null);
  }, [settings, isOpen]);

  if (!isOpen) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    setFeedback(null);
    try {
      await onSave({
        research_mode: researchMode,
        default_country: defaultCountry,
        search_language: searchLanguage,
        ui_language: uiLanguage,
        timezone,
        default_news_freshness: freshness,
        default_search_results: Number(searchResults),
        enable_browser_fallback: enableBrowserFallback,
      });
      setFeedback({ type: "ok", text: "Settings saved and applied to future requests." });
    } catch (err) {
      setFeedback({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to save settings.",
      });
    } finally {
      setIsSaving(false);
    }
  };

  const handleReset = async () => {
    setIsSaving(true);
    setFeedback(null);
    try {
      await onReset();
      setFeedback({ type: "ok", text: "Settings restored to defaults." });
    } catch (err) {
      setFeedback({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to reset settings.",
      });
    } finally {
      setIsSaving(false);
    }
  };

  const browserStatusLabel = !backendReachable
    ? "Backend Offline"
    : healthStatus?.browser_status === "playwright_missing"
      ? "Playwright Not Installed"
      : healthStatus?.browser_status === "chromium_missing"
        ? "Chromium Binary Missing"
        : !healthStatus?.browser_enabled
          ? "Disabled by Backend Env"
          : !enableBrowserFallback
            ? "Paused by User Setting"
            : healthStatus?.browser_available
              ? "Chromium Ready"
              : "Browser Unavailable";

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Application Settings">
      <div className="settings-modal">
        <div className="settings-modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <SlidersHorizontal size={18} style={{ color: "var(--accent)" }} />
            <div>
              <h2 className="settings-title">Application Settings</h2>
              <p className="settings-subtitle">
                Configure research mode, regional defaults, and local browser fallback
              </p>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close settings"
          >
            <X size={18} />
          </button>
        </div>

        <form className="settings-body" onSubmit={(e) => void handleSave(e)}>
          {/* Research Mode */}
          <section className="settings-section">
            <h3 className="settings-section-title">Research Mode</h3>
            <div className="mode-radio-group">
              {MODE_OPTIONS.map((opt) => (
                <label
                  key={opt.value}
                  className={`mode-option-card ${researchMode === opt.value ? "selected" : ""}`}
                >
                  <input
                    type="radio"
                    name="research_mode"
                    value={opt.value}
                    checked={researchMode === opt.value}
                    onChange={() => setResearchMode(opt.value)}
                  />
                  <div>
                    <div className="mode-option-title">{opt.title}</div>
                    <div className="mode-option-desc">{opt.description}</div>
                  </div>
                </label>
              ))}
            </div>
          </section>

          {/* Regional Preferences */}
          <section className="settings-section">
            <h3 className="settings-section-title">Regional Preferences</h3>
            <div className="settings-grid-2">
              <label className="settings-field">
                <span>Default Country</span>
                <select
                  value={defaultCountry}
                  onChange={(e) => setDefaultCountry(e.target.value)}
                >
                  <option value="IN">India (IN)</option>
                  <option value="US">United States (US)</option>
                  <option value="GB">United Kingdom (GB)</option>
                  <option value="AU">Australia (AU)</option>
                  <option value="CA">Canada (CA)</option>
                  <option value="DE">Germany (DE)</option>
                  <option value="JP">Japan (JP)</option>
                  <option value="SG">Singapore (SG)</option>
                  <option value="ALL">Global (ALL)</option>
                </select>
              </label>

              <label className="settings-field">
                <span>Search Language</span>
                <select
                  value={searchLanguage}
                  onChange={(e) => setSearchLanguage(e.target.value)}
                >
                  <option value="en">English (en)</option>
                  <option value="hi">Hindi (hi)</option>
                  <option value="de">German (de)</option>
                  <option value="fr">French (fr)</option>
                  <option value="es">Spanish (es)</option>
                  <option value="ja">Japanese (ja)</option>
                </select>
              </label>

              <label className="settings-field">
                <span>Interface Language</span>
                <select
                  value={uiLanguage}
                  onChange={(e) => setUiLanguage(e.target.value)}
                >
                  <option value="en-IN">English - India (en-IN)</option>
                  <option value="en-US">English - US (en-US)</option>
                  <option value="en-GB">English - UK (en-GB)</option>
                  <option value="hi-IN">Hindi - India (hi-IN)</option>
                </select>
              </label>

              <label className="settings-field">
                <span>Timezone</span>
                <select
                  value={timezone}
                  onChange={(e) => setTimezone(e.target.value)}
                >
                  <option value="Asia/Kolkata">Asia/Kolkata (IST)</option>
                  <option value="UTC">UTC</option>
                  <option value="America/New_York">America/New_York</option>
                  <option value="Europe/London">Europe/London</option>
                  <option value="Asia/Singapore">Asia/Singapore</option>
                  <option value="Asia/Tokyo">Asia/Tokyo</option>
                  <option value="Australia/Sydney">Australia/Sydney</option>
                </select>
              </label>
            </div>
          </section>

          {/* News Preferences */}
          <section className="settings-section">
            <h3 className="settings-section-title">News Preferences</h3>
            <div className="settings-grid-2">
              <label className="settings-field">
                <span>Default News Freshness</span>
                <select
                  value={freshness}
                  onChange={(e) => setFreshness(e.target.value as NewsFreshnessPreference)}
                >
                  <option value="auto">Automatic</option>
                  <option value="24h">Last 24 hours</option>
                  <option value="7d">Last 7 days</option>
                  <option value="30d">Last 30 days</option>
                </select>
              </label>

              <label className="settings-field">
                <span>Default Search Results (1–20)</span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={searchResults}
                  onChange={(e) => setSearchResults(Number(e.target.value))}
                />
              </label>
            </div>
          </section>

          {/* Browser Preferences */}
          <section className="settings-section">
            <h3 className="settings-section-title">Browser Preferences</h3>
            <label className="toggle-row">
              <div>
                <div className="mode-option-title">Enable JavaScript browser fallback</div>
                <div className="mode-option-desc">
                  Use isolated headless Chromium when normal HTTP extraction encounters JavaScript-rendered pages.
                </div>
              </div>
              <input
                type="checkbox"
                checked={enableBrowserFallback}
                onChange={(e) => setEnableBrowserFallback(e.target.checked)}
              />
            </label>
          </section>

          {/* Provider Status */}
          <section className="settings-section">
            <h3 className="settings-section-title">Provider Status (Read-Only)</h3>
            <div className="provider-status-grid">
              <div className="provider-status-item">
                <span className="provider-label">
                  <Cpu size={13} /> Ollama & Model
                </span>
                <span className="provider-value">
                  {ollamaStatus?.connected
                    ? `${ollamaStatus.configured_model} (${ollamaStatus.model_available ? "Ready" : "Missing"})`
                    : "Disconnected"}
                </span>
              </div>

              <div className="provider-status-item">
                <span className="provider-label">
                  <Globe size={13} /> Internet Search
                </span>
                <span className="provider-value">
                  {searchStatus?.provider === "free_open_search"
                    ? searchStatus.available
                      ? "Free Open Search (No Key)"
                      : searchStatus.status
                    : !searchStatus?.api_key_configured
                      ? "Brave Key Missing"
                      : searchStatus.available
                        ? "Brave Ready"
                        : searchStatus.status}
                </span>
              </div>

              <div
                className="provider-status-item"
                title={
                  healthStatus
                    ? `Playwright: ${healthStatus.playwright_installed ? "Installed" : "Missing"} | Chromium: ${healthStatus.chromium_installed ? "Installed" : "Missing"} | Backend: ${healthStatus.browser_enabled ? "Enabled" : "Disabled"} | User Fallback: ${enableBrowserFallback ? "On" : "Off"}`
                    : undefined
                }
              >
                <span className="provider-label">
                  <Monitor size={13} /> Playwright Browser
                </span>
                <span className="provider-value">
                  {browserStatusLabel}
                  {backendReachable && healthStatus && (
                    <span className="provider-submeta">
                      {" "}
                      ({healthStatus.playwright_installed ? "PW" : "No PW"} /{" "}
                      {healthStatus.chromium_installed ? "Chromium" : "No Chromium"})
                    </span>
                  )}
                </span>
              </div>
            </div>

            {searchStatus?.provider === "brave" && !searchStatus?.api_key_configured ? (
              <div className="settings-info-note">
                <Shield size={14} style={{ flexShrink: 0 }} />
                <span>
                  Brave Search API credentials are never stored or displayed in the UI. Set{" "}
                  <code className="md-inline-code">BRAVE_SEARCH_API_KEY</code> in your project root{" "}
                  <code className="md-inline-code">.env</code> or switch{" "}
                  <code className="md-inline-code">SEARCH_PROVIDER=free</code> for zero-key open search.
                </span>
              </div>
            ) : (
              <div className="settings-info-note">
                <Shield size={14} style={{ flexShrink: 0 }} />
                <span>
                  Live news and knowledge research run 100% free via open sources: DuckDuckGo/Google
                  News RSS (World, Finance, Economy, Health, Sports, Science, Tech), Wikipedia,
                  YouTube, arXiv, OpenAlex, and Hacker News/Social — no API keys or paid plans
                  required.
                </span>
              </div>
            )}
          </section>

          {feedback && (
            <div
              className={`settings-feedback ${feedback.type}`}
              role="status"
            >
              {feedback.type === "ok" ? <CheckCircle2 size={15} /> : <AlertCircle size={15} />}
              <span>{feedback.text}</span>
            </div>
          )}

          <div className="settings-footer">
            <button
              type="button"
              className="banner-btn"
              onClick={() => void handleReset()}
              disabled={isSaving || !backendReachable}
              style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "8px 14px" }}
            >
              <RotateCcw size={14} />
              <span>Reset to Defaults</span>
            </button>

            <button
              type="submit"
              className="send-btn"
              disabled={isSaving || !backendReachable}
              style={{ padding: "8px 16px" }}
            >
              {isSaving ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
              <span>{isSaving ? "Saving..." : "Save Settings"}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
