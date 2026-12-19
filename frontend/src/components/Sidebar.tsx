import React from "react";
import {
  BrainCircuit,
  Cpu,
  Globe,
  MessageSquare,
  PanelLeftClose,
  Plus,
  RefreshCw,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import type { ChatSession, OllamaStatus, SearchProviderStatus } from "../types/chat";
import { BrandLogo } from "./BrandLogo";

interface SidebarProps {
  sessions: ChatSession[];
  activeSessionId: string;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onNewChat: () => void;
  onOpenSettings: () => void;
  onOpenProfile: () => void;
  ollamaStatus: OllamaStatus | null;
  searchStatus: SearchProviderStatus | null;
  backendReachable: boolean;
  isCheckingStatus: boolean;
  isLoadingConversations: boolean;
  onRefreshStatus: () => void;
  isOpen: boolean;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
  onCloseMobile: () => void;
}

function formatRecentTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const now = new Date();
  const sameDay = date.toDateString() === now.toDateString();
  if (sameDay) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

export const Sidebar: React.FC<SidebarProps> = ({
  sessions,
  activeSessionId,
  onSelectSession,
  onDeleteSession,
  onNewChat,
  onOpenSettings,
  onOpenProfile,
  ollamaStatus,
  searchStatus,
  backendReachable,
  isCheckingStatus,
  isLoadingConversations,
  onRefreshStatus,
  isOpen,
  isCollapsed = false,
  onToggleCollapse,
  onCloseMobile,
}) => {
  const getConnectionInfo = () => {
    if (isCheckingStatus && !ollamaStatus) {
      return { dotClass: "warn", label: "Checking Ollama..." };
    }
    if (!backendReachable) {
      return { dotClass: "err", label: "Backend Offline" };
    }
    if (!ollamaStatus?.connected) {
      return { dotClass: "err", label: "Ollama Disconnected" };
    }
    if (!ollamaStatus.model_available) {
      return { dotClass: "warn", label: "Model Missing" };
    }
    return { dotClass: "ok", label: "Ollama Connected" };
  };

  const getSearchInfo = () => {
    if (!backendReachable) return { color: "var(--text-muted)", label: "Offline" };
    if (!searchStatus) return { color: "var(--text-muted)", label: "Checking..." };
    if (searchStatus.available) {
      return {
        color: "var(--status-ok)",
        label: searchStatus.provider === "free_open_search" ? "Free Search Ready" : "Brave Ready",
      };
    }
    if (searchStatus.status === "missing_configuration") {
      return { color: "var(--status-warn)", label: "Key Missing" };
    }
    if (searchStatus.status === "rate_limited") {
      return { color: "var(--status-warn)", label: "Rate Limited" };
    }
    return { color: "var(--status-err)", label: "Unavailable" };
  };

  const connection = getConnectionInfo();
  const searchInfo = getSearchInfo();
  const modelLabel = ollamaStatus?.configured_model || "qwen3.5:4b";

  return (
    <>
      <div
        className={`sidebar-backdrop ${isOpen ? "open" : ""}`}
        onClick={onCloseMobile}
      />
      <aside
        className={`sidebar ${isOpen ? "open" : ""} ${isCollapsed ? "collapsed" : ""}`}
        aria-label="Application Sidebar"
      >
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-icon" aria-hidden="true">
              <BrandLogo size={20} />
            </div>
            <div>
              <h1 className="brand-title">Ruru</h1>
              <p className="brand-subtitle">Personal Cognitive Digital Twin</p>
            </div>
          </div>
          {onToggleCollapse && (
            <button
              type="button"
              className="icon-btn desktop-collapse-btn"
              onClick={onToggleCollapse}
              title="Collapse sidebar"
              aria-label="Collapse sidebar"
            >
              <PanelLeftClose size={17} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn mobile-menu-btn"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <div className="sidebar-actions">
          <button type="button" className="new-chat-btn" onClick={onNewChat}>
            <Plus size={16} />
            <span>New Chat</span>
          </button>
        </div>

        <div className="sidebar-section-label">Conversations</div>
        <div className="session-list">
          {isLoadingConversations && sessions.length === 0 ? (
            <div className="session-empty-hint">Loading saved conversations...</div>
          ) : sessions.length === 0 ? (
            <div className="session-empty-hint">
              Saved conversations will appear here automatically.
            </div>
          ) : (
            sessions.map((session) => {
              const timeText = formatRecentTime(
                session.lastMessageAt || session.updatedAt || session.createdAt
              );
              const isActive = session.id === activeSessionId;

              return (
                <div
                  key={session.id}
                  className={`session-row ${isActive ? "active" : ""}`}
                >
                  <button
                    type="button"
                    className={`session-item ${isActive ? "active" : ""}`}
                    onClick={() => {
                      onSelectSession(session.id);
                      onCloseMobile();
                    }}
                  >
                    <MessageSquare size={15} style={{ flexShrink: 0 }} />
                    <div className="session-text-col">
                      <span className="session-title">{session.title}</span>
                      {timeText && <span className="session-time">{timeText}</span>}
                    </div>
                  </button>
                  {session.isPersisted !== false && (
                    <button
                      type="button"
                      className="icon-btn session-delete-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteSession(session.id);
                      }}
                      title="Delete conversation"
                      aria-label={`Delete ${session.title}`}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              );
            })
          )}
        </div>

        <div className="sidebar-footer">
          <div className="status-card">
            <div className="status-card-header">
              <div className="status-row">
                <span className={`status-dot ${connection.dotClass}`} />
                <span>{connection.label}</span>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={onRefreshStatus}
                disabled={isCheckingStatus}
                title="Refresh local model and search status"
                aria-label="Refresh status"
              >
                <RefreshCw size={14} className={isCheckingStatus ? "spin" : ""} />
              </button>
            </div>

            <div className="status-meta">
              <div className="status-meta-line">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <Cpu size={12} />
                  Model
                </span>
                <span className="mono-badge">{modelLabel}</span>
              </div>
              <div className="status-meta-line">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <Globe size={12} />
                  Web Research
                </span>
                <span
                  style={{ color: searchInfo.color, fontWeight: 600 }}
                  title={searchStatus?.message}
                >
                  {searchInfo.label}
                </span>
              </div>
              {backendReachable && ollamaStatus && (
                <div className="status-meta-line">
                  <span>Readiness</span>
                  <span
                    style={{
                      color: ollamaStatus.model_available
                        ? "var(--status-ok)"
                        : "var(--status-warn)",
                      fontWeight: 600,
                    }}
                  >
                    {ollamaStatus.model_available
                      ? "Ready"
                      : ollamaStatus.connected
                        ? "Not Installed"
                        : "Unavailable"}
                  </span>
                </div>
              )}
            </div>
          </div>

          <button
            type="button"
            className="sidebar-settings-btn"
            onClick={() => {
              onOpenProfile();
              onCloseMobile();
            }}
            style={{ marginBottom: 6 }}
          >
            <BrainCircuit size={14} style={{ color: "var(--accent)" }} />
            <span>Cognitive Profile</span>
          </button>

          <button
            type="button"
            className="sidebar-settings-btn"
            onClick={() => {
              onOpenSettings();
              onCloseMobile();
            }}
          >
            <Settings size={14} />
            <span>Settings & Research Mode</span>
          </button>
        </div>
      </aside>
    </>
  );
};
