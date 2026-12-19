import React from "react";
import { BrainCircuit, Menu, PanelLeftOpen, RefreshCw, Settings } from "lucide-react";
import type { OllamaStatus, ResearchMode, SearchProviderStatus } from "../types/chat";

interface HeaderBarProps {
  title: string;
  researchMode: ResearchMode;
  ollamaStatus: OllamaStatus | null;
  searchStatus: SearchProviderStatus | null;
  backendReachable: boolean;
  isCheckingStatus: boolean;
  sidebarCollapsed?: boolean;
  onToggleSidebarCollapse?: () => void;
  onRefreshStatus: () => void;
  onOpenSettings: () => void;
  onOpenProfile: () => void;
  onOpenSidebar: () => void;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  title,
  researchMode,
  ollamaStatus,
  searchStatus,
  backendReachable,
  isCheckingStatus,
  sidebarCollapsed = false,
  onToggleSidebarCollapse,
  onRefreshStatus,
  onOpenSettings,
  onOpenProfile,
  onOpenSidebar,
}) => {
  const getPillState = () => {
    if (isCheckingStatus && !ollamaStatus) {
      return { cls: "warn", dot: "warn", text: "Checking..." };
    }
    if (!backendReachable) {
      return { cls: "err", dot: "err", text: "Backend Offline" };
    }
    if (!ollamaStatus?.connected) {
      return { cls: "err", dot: "err", text: "Ollama Offline" };
    }
    if (!ollamaStatus.model_available) {
      return { cls: "warn", dot: "warn", text: "Model Missing" };
    }
    return { cls: "ok", dot: "ok", text: "Ready" };
  };

  const pill = getPillState();
  const modelName = ollamaStatus?.configured_model || "qwen3.5:4b";
  const searchSummary =
    researchMode === "local_only"
      ? "Local only"
      : searchStatus?.available
        ? "Open search active"
        : "Search limited";

  return (
    <header className="header-bar">
      <div className="header-left">
        <button
          type="button"
          className="icon-btn mobile-menu-btn"
          onClick={onOpenSidebar}
          aria-label="Open sidebar"
        >
          <Menu size={19} />
        </button>
        {sidebarCollapsed && onToggleSidebarCollapse && (
          <button
            type="button"
            className="icon-btn desktop-collapse-btn"
            onClick={onToggleSidebarCollapse}
            title="Expand sidebar"
            aria-label="Expand sidebar"
          >
            <PanelLeftOpen size={18} />
          </button>
        )}
        <h2 className="header-title">{title}</h2>
      </div>

      <div className="header-pills">
        <button
          type="button"
          className={`pill pill-clickable ${pill.cls}`}
          onClick={onRefreshStatus}
          disabled={isCheckingStatus}
          title={`${modelName} • ${searchSummary} (click to recheck)`}
        >
          <span className={`status-dot ${pill.dot}`} />
          <span>{pill.text}</span>
          <span className="pill-sep pill-hide-mobile">•</span>
          <span className="pill-sub pill-hide-mobile">{modelName}</span>
          <RefreshCw size={12} className={isCheckingStatus ? "spin" : ""} style={{ opacity: 0.7 }} />
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onOpenProfile}
          title="Personal Cognitive Intelligence Profile"
          aria-label="Open Cognitive Profile"
        >
          <BrainCircuit size={16} style={{ color: "var(--accent)" }} />
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onOpenSettings}
          title="Open Settings & Research Preferences"
          aria-label="Open Settings"
        >
          <Settings size={16} />
        </button>
      </div>
    </header>
  );
};
