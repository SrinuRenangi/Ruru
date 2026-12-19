import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CloudSun,
  Copy,
  ExternalLink,
  Globe,
  Loader2,
  Newspaper,
  RotateCcw,
  ThumbsDown,
  ThumbsUp,
  User,
  Wrench,
  XCircle,
} from "lucide-react";
import type {
  ChatMessage,
  CitationSource,
  FeedbackType,
  ResearchCounts,
  SourceClassification,
  ToolActivityItem,
  VerificationStatus,
} from "../types/chat";
import { AnimatedRuruIcon, AnimatedRadarIcon, AnimatedThinkingWave } from "./AnimatedIcons";
import { MessageContent } from "./MessageContent";
import { SourcesTopStrip, ToolResultWidgets } from "./ToolWidgets";
import { WeatherWidget } from "./WeatherWidget";

interface ChatMessagesProps {
  messages: ChatMessage[];
  onRetryLast: () => void;
  onSubmitFeedback?: (messageId: string, feedbackType: FeedbackType) => Promise<void>;
  isStreaming: boolean;
}

function formatFriendlyDate(raw: string | null | undefined, fallback?: string | null): string {
  const val = (raw || "").trim();
  if (!val) return fallback || "Date unavailable";
  const parsed = new Date(val);
  if (!Number.isNaN(parsed.getTime()) && /\d{4}-\d{2}-\d{2}/.test(val)) {
    return parsed.toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
  }
  return val;
}

function getToolDisplayLabel(item: ToolActivityItem): string {
  const args = (item.arguments && typeof item.arguments === "object"
    ? item.arguments
    : {}) as Record<string, unknown>;

  if (item.toolName === "search_news") {
    const cat = typeof args.category === "string" && args.category !== "general" ? args.category : "";
    return cat ? `${cat.charAt(0).toUpperCase()}${cat.slice(1)} News Search` : "News Search";
  }
  if (item.toolName === "search_web") {
    const src = typeof args.source === "string" ? args.source : "all";
    if (src === "wikipedia") return "Wikipedia Lookup";
    if (src === "research") return "Academic Research Search";
    if (src === "youtube" || src === "videos") return "YouTube Video Search";
    if (src === "social") return "Social Discussions Search";
    return "Web Search";
  }
  if (item.toolName === "read_webpage") return "Reading Article";
  if (item.toolName === "get_weather") return "Live Weather Lookup";
  if (item.toolName === "get_current_datetime") return "Local Date & Time";
  if (item.toolName === "calculate") return "Calculator";
  return item.toolName;
}

function formatToolSummaryLine(item: ToolActivityItem): string {
  const args = (item.arguments && typeof item.arguments === "object"
    ? item.arguments
    : {}) as Record<string, unknown>;
  const out = (item.output && typeof item.output === "object"
    ? item.output
    : null) as Record<string, unknown> | null;

  if (item.toolName === "search_news" || item.toolName === "search_web") {
    const queryText = String(out?.query ?? args.query ?? "latest headlines").trim();
    const isGeneric = queryText === "top breaking news headlines";
    const cat = typeof args.category === "string" ? args.category : "";
    const count = typeof out?.result_count === "number" ? out.result_count : null;
    if (item.status === "running") {
      return isGeneric && cat
        ? `Fetching recent ${cat} headlines...`
        : `Searching for "${queryText}"...`;
    }
    if (count !== null) {
      return isGeneric && cat
        ? `Found ${count} ${cat} source${count === 1 ? "" : "s"}`
        : `Found ${count} source${count === 1 ? "" : "s"} for "${queryText}"`;
    }
    return isGeneric && cat ? `Searched ${cat} headlines` : `Searched "${queryText}"`;
  }

  if (item.toolName === "read_webpage") {
    if (item.status === "running") {
      return "Opening and extracting article text...";
    }
    if (out && typeof out.title === "string") {
      const mode = out.browser_rendered ? "Browser" : "Web";
      const chars = typeof out.extracted_characters === "number" ? ` (${out.extracted_characters.toLocaleString()} chars)` : "";
      return `Read "${out.title}" via ${mode}${chars}`;
    }
    return "Finished reading webpage";
  }

  if (item.toolName === "get_weather") {
    if (item.status === "running") {
      return `Checking live weather${typeof args.location === "string" ? ` for ${args.location}` : ""}...`;
    }
    if (out && typeof out.resolved_location === "string") {
      const temp = typeof out.temperature_c === "number" ? `${out.temperature_c}°C` : "";
      const cond = typeof out.condition === "string" ? out.condition : "";
      const details = [temp, cond].filter(Boolean).join(", ");
      return `${out.resolved_location}${details ? `: ${details}` : ""}`;
    }
    return "Fetched live weather conditions";
  }

  if (item.toolName === "get_current_datetime") {
    if (out && typeof out.date === "string") {
      return `Resolved local date: ${out.date}${out.timezone_name ? ` (${String(out.timezone_name)})` : ""}`;
    }
    return "Checked current local date and time";
  }

  if (item.toolName === "calculate") {
    if (out && typeof out.expression === "string") {
      return `Calculated ${out.expression}`;
    }
    return "Performed calculation";
  }

  return "";
}

const ToolActivityList: React.FC<{ items: ToolActivityItem[]; isMessageStreaming?: boolean }> = ({
  items,
  isMessageStreaming = false,
}) => {
  const hasRunning = items.some((item) => item.status === "running");
  const hasSuccessfulRead = items.some(
    (item) => item.toolName === "read_webpage" && item.status === "success"
  );
  const hasUnrecoveredErrors = items.some(
    (item) =>
      item.status === "error" &&
      !(item.toolName === "read_webpage" && hasSuccessfulRead)
  );
  const [expanded, setExpanded] = useState(false);

  const isExpanded = isMessageStreaming || hasRunning || expanded;
  const totalSec = items.reduce((acc, i) => acc + (i.durationMs ?? 0), 0) / 1000;

  return (
    <div className="tool-activity-wrapper" aria-label="Research steps">
      {!isMessageStreaming && !hasRunning && (
        <button
          type="button"
          className={`research-steps-toggle ${hasUnrecoveredErrors ? "has-err" : ""}`}
          onClick={() => setExpanded((v) => !v)}
        >
          {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <AnimatedRadarIcon size={13} active={false} />
          <span>
            {hasUnrecoveredErrors ? "Research steps completed with warnings" : "Research & tool steps"} ({items.length})
            {totalSec > 0 ? ` • ${totalSec.toFixed(1)}s` : ""}
          </span>
        </button>
      )}

      {isExpanded && (
        <div className="tool-activity-list">
          {items.map((item) => {
            const label = getToolDisplayLabel(item);
            const summaryLine = formatToolSummaryLine(item);
            const isRecoveredSkip =
              item.status === "error" && item.toolName === "read_webpage" && hasSuccessfulRead;

            return (
              <div
                key={item.callId}
                className={`tool-activity-card ${isRecoveredSkip ? "skipped" : item.status}`}
              >
                <div className="tool-activity-top">
                  <span className="tool-activity-name">
                    {item.status === "running" && (
                      <Loader2 size={14} className="spin" style={{ color: "var(--accent)" }} />
                    )}
                    {item.status === "success" && (
                      <CheckCircle2 size={14} style={{ color: "var(--status-ok)" }} />
                    )}
                    {item.status === "error" && (
                      <XCircle
                        size={14}
                        style={{ color: isRecoveredSkip ? "var(--status-warn)" : "var(--status-err)" }}
                      />
                    )}
                    {item.toolName === "search_news" ? (
                      <Newspaper size={13} style={{ color: "var(--text-muted)" }} />
                    ) : item.toolName === "get_weather" ? (
                      <CloudSun size={13} style={{ color: "var(--accent)" }} />
                    ) : item.toolName === "search_web" || item.toolName === "read_webpage" ? (
                      <Globe size={13} style={{ color: "var(--text-muted)" }} />
                    ) : (
                      <Wrench size={13} style={{ color: "var(--text-muted)" }} />
                    )}
                    <span>{label}</span>
                  </span>

                  <span className={`tool-activity-badge ${isRecoveredSkip ? "skipped" : item.status}`}>
                    {item.status === "running"
                      ? "In progress..."
                      : item.status === "success"
                        ? item.durationMs !== undefined
                          ? `${(item.durationMs / 1000).toFixed(1)}s`
                          : "Done"
                        : isRecoveredSkip
                          ? "Skipped (Backup used)"
                          : "Failed"}
                  </span>
                </div>

                {item.status !== "error" && summaryLine && (
                  <div className="tool-activity-detail">{summaryLine}</div>
                )}

                {item.status === "error" && item.error && (
                  <div className={isRecoveredSkip ? "tool-activity-detail" : "tool-activity-error"}>
                    {item.error}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

const CLASSIFICATION_LABELS: Record<SourceClassification, string> = {
  primary_source: "Primary source",
  independent_reporting: "Independent reporting",
  secondary_reporting: "Secondary reporting",
  unverified: "Unverified",
};

const VERIFICATION_LABELS: Record<VerificationStatus, { label: string; cls: string }> = {
  verified: { label: "Verified full text", cls: "verified" },
  qualified: { label: "Qualified evidence", cls: "snippet" },
  conflicting: { label: "Conflicting information", cls: "breaking" },
  insufficient_evidence: { label: "Insufficient evidence", cls: "failed" },
};

const SourcesSection: React.FC<{
  sources: CitationSource[];
  failedSources?: CitationSource[];
  verificationStatus?: VerificationStatus | null;
  counts?: ResearchCounts | null;
}> = ({ sources, failedSources = [], verificationStatus, counts }) => {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const verifiedSources = sources.filter((src) => src.fetch_status !== "failed");
  if (verifiedSources.length === 0 && failedSources.length === 0) return null;

  const verificationMeta = verificationStatus
    ? VERIFICATION_LABELS[verificationStatus]
    : null;

  return (
    <div className="sources-section" aria-label="Source verification details">
      <div className="sources-header-bar">
        <button
          type="button"
          className="research-steps-toggle"
          onClick={() => setDetailsOpen((prev) => !prev)}
        >
          {detailsOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <BookOpen size={13} />
          <span>
            Source verification details ({verifiedSources.length}
            {failedSources.length > 0 ? `, ${failedSources.length} inaccessible` : ""})
          </span>
        </button>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {counts && (
            <span className="sources-summary-counts" style={{ fontSize: 11.5 }}>
              {counts.fetched} full text • {counts.discovered_only} snippet
            </span>
          )}
          {verificationMeta && (
            <span className={`source-status-tag ${verificationMeta.cls}`}>
              {verificationMeta.label}
            </span>
          )}
        </div>
      </div>

      {detailsOpen && verifiedSources.length > 0 && (
        <div className="sources-grid">
          {verifiedSources.map((src) => {
            const dateLabel = formatFriendlyDate(src.published_at, src.age);
            const isRead = src.fetch_status === "fetched";
            const classLabel = src.syndicated_from
              ? "Syndicated"
              : src.classification
                ? CLASSIFICATION_LABELS[src.classification]
                : null;

            const safeHref = /^https?:\/\//i.test(src.url || "") ? src.url : undefined;

            return (
              <a
                key={src.source_id}
                href={safeHref}
                target="_blank"
                rel="noopener noreferrer"
                className="source-card"
              >
                <div className="source-card-top">
                  <div className="source-title-row">
                    {typeof src.citation_number === "number" && (
                      <span className="source-number-badge">[{src.citation_number}]</span>
                    )}
                    <span className="source-title">{src.title}</span>
                  </div>
                  <ExternalLink size={13} style={{ color: "var(--text-muted)", flexShrink: 0 }} />
                </div>

                <div className="source-meta-row">
                  <span>{src.publisher || "Unknown publisher"}</span>
                  <span>•</span>
                  <span>{dateLabel}</span>
                </div>

                <div className="source-meta-row">
                  <span className={`source-status-tag ${isRead ? "verified" : "snippet"}`}>
                    {isRead
                      ? src.browser_rendered || src.fetch_method === "playwright"
                        ? "Browser-rendered extraction"
                        : "HTTP extraction"
                      : "Search snippet only"}
                  </span>
                  {classLabel && (
                    <span className="source-status-tag class-tag">{classLabel}</span>
                  )}
                  {src.is_breaking && (
                    <span className="source-status-tag breaking">Breaking</span>
                  )}
                </div>
              </a>
            );
          })}
        </div>
      )}

      {detailsOpen && failedSources.length > 0 && (
        <div className="failed-sources-list" aria-label="Failed webpage extractions">
          {failedSources.map((src) => (
            <div key={src.source_id} className="failed-source-item">
              <span className="source-status-tag failed">Extraction failed</span>
              <span className="failed-source-title">{src.title}</span>
              <span className="failed-source-reason">
                {src.fetch_error || "Webpage unavailable"}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export const ChatMessages: React.FC<ChatMessagesProps> = ({
  messages,
  onRetryLast,
  onSubmitFeedback,
  isStreaming,
}) => {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [feedbackMap, setFeedbackMap] = useState<Record<string, FeedbackType>>({});

  const handleFeedbackClick = async (messageId: string, type: FeedbackType) => {
    if (!onSubmitFeedback) return;
    setFeedbackMap((prev) => ({ ...prev, [messageId]: type }));
    try {
      await onSubmitFeedback(messageId, type);
    } catch {
      setFeedbackMap((prev) => {
        const copy = { ...prev };
        delete copy[messageId];
        return copy;
      });
    }
  };

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // Clipboard may be unavailable
    }
  };

  return (
    <>
      {messages.map((msg, index) => {
        const isUser = msg.role === "user";
        const isLastMessage = index === messages.length - 1;
        const formattedTime = new Date(msg.createdAt).toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        });

        if (isUser) {
          return (
            <div key={msg.id} className="message-row user">
              <div className="message-bubble user">
                <div className="message-header">
                  <span className="message-role">You</span>
                  <span className="message-time">{formattedTime}</span>
                </div>
                <MessageContent content={msg.content} />
              </div>
              <div className="avatar user" aria-hidden="true">
                <User size={16} />
              </div>
            </div>
          );
        }

        const hasToolActivities = Boolean(msg.toolActivities && msg.toolActivities.length > 0);
        const showStatusLine = Boolean(msg.isStreaming && msg.agentStatus);
        const hasWebSources = Boolean(msg.sources && msg.sources.length > 0 && !msg.weatherWidget);

        return (
          <div key={msg.id} className="message-row assistant">
            <div className={`avatar assistant ${msg.isStreaming ? "streaming" : ""}`} aria-hidden="true">
              <AnimatedRuruIcon size={19} active={Boolean(msg.isStreaming)} />
            </div>
            <div className="message-bubble assistant">
              <div className="message-header">
                <span className="message-role">
                  Ruru
                  {msg.status === "interrupted" && (
                    <span className="msg-status-pill">Interrupted</span>
                  )}
                </span>
                <span className="message-time">{formattedTime}</span>
              </div>

              {(showStatusLine || hasToolActivities) && (
                <div className="agent-activity-panel">
                  {showStatusLine && (
                    <div className="agent-status-line">
                      <AnimatedRadarIcon size={15} active />
                      <span>{msg.agentStatus}</span>
                    </div>
                  )}
                  {hasToolActivities && msg.toolActivities && (
                    <ToolActivityList
                      items={msg.toolActivities}
                      isMessageStreaming={Boolean(msg.isStreaming)}
                    />
                  )}
                </div>
              )}

              {hasWebSources && msg.sources && (
                <SourcesTopStrip
                  sources={msg.sources}
                  verificationStatus={msg.verificationStatus}
                  counts={msg.researchCounts}
                />
              )}

              {msg.weatherWidget && <WeatherWidget data={msg.weatherWidget} />}

              <ToolResultWidgets toolActivities={msg.toolActivities} />

              {msg.isStreaming && !msg.content && !showStatusLine ? (
                <div className="thinking-indicator">
                  <AnimatedThinkingWave />
                  <span>Ruru is thinking...</span>
                </div>
              ) : msg.content ? (
                <MessageContent
                  content={msg.content}
                  isStreaming={msg.isStreaming}
                  sources={msg.sources}
                />
              ) : null}

              {((msg.sources && msg.sources.length > 0) ||
                (msg.failedSources && msg.failedSources.length > 0)) && (
                <SourcesSection
                  sources={msg.sources ?? []}
                  failedSources={msg.failedSources}
                  verificationStatus={msg.verificationStatus}
                  counts={msg.researchCounts}
                />
              )}

              {!msg.isStreaming && msg.content && !msg.error && (
                <div className="message-footer-bar">
                  <button
                    type="button"
                    className="footer-action-btn"
                    onClick={() => handleCopy(msg.id, msg.content)}
                    title="Copy response"
                  >
                    {copiedId === msg.id ? <Check size={13} /> : <Copy size={13} />}
                    <span>{copiedId === msg.id ? "Copied" : "Copy"}</span>
                  </button>

                  {isLastMessage && !isStreaming && (
                    <button
                      type="button"
                      className="footer-action-btn"
                      onClick={onRetryLast}
                      title="Regenerate response"
                    >
                      <RotateCcw size={13} />
                      <span>Regenerate</span>
                    </button>
                  )}

                  {onSubmitFeedback && (
                    <div className="footer-feedback-group" role="group" aria-label="Response feedback">
                      <button
                        type="button"
                        className={`footer-action-btn ${feedbackMap[msg.id] === "helpful" ? "active-ok" : ""}`}
                        onClick={() => void handleFeedbackClick(msg.id, "helpful")}
                        title="Helpful response"
                      >
                        <ThumbsUp size={12} />
                        <span>Helpful</span>
                      </button>
                      <button
                        type="button"
                        className={`footer-action-btn ${feedbackMap[msg.id] === "unhelpful" ? "active-err" : ""}`}
                        onClick={() => void handleFeedbackClick(msg.id, "unhelpful")}
                        title="Unhelpful response"
                      >
                        <ThumbsDown size={12} />
                      </button>
                      <button
                        type="button"
                        className={`footer-action-btn ${feedbackMap[msg.id] === "too_detailed" ? "active-warn" : ""}`}
                        onClick={() => void handleFeedbackClick(msg.id, "too_detailed")}
                        title="Prefer more concise answers"
                      >
                        <span>Too detailed</span>
                      </button>
                      <button
                        type="button"
                        className={`footer-action-btn ${feedbackMap[msg.id] === "too_brief" ? "active-warn" : ""}`}
                        onClick={() => void handleFeedbackClick(msg.id, "too_brief")}
                        title="Prefer deeper detail"
                      >
                        <span>Too brief</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              {msg.error && (
                <div className="message-error-box" role="alert">
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                    <AlertCircle size={15} />
                    <span>{msg.error}</span>
                  </span>
                  {isLastMessage && !isStreaming && (
                    <button
                      type="button"
                      className="banner-btn"
                      onClick={onRetryLast}
                      style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
                    >
                      <RotateCcw size={12} />
                      <span>Retry</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>
        );
      })}
      <div ref={bottomRef} />
    </>
  );
};
