import React, { useState } from "react";
import { Calculator, CalendarClock, Check, Copy, ExternalLink, Globe, ShieldCheck } from "lucide-react";
import type { CitationSource, ResearchCounts, ToolActivityItem, VerificationStatus } from "../types/chat";

function safeUrl(url: string | undefined | null): string | undefined {
  return url && /^https?:\/\//i.test(url.trim()) ? url : undefined;
}

function formatChipDate(raw: string | null | undefined, age: string | null | undefined): string {
  const val = (raw || "").trim();
  if (val) {
    const parsed = new Date(val);
    if (!Number.isNaN(parsed.getTime()) && /\d{4}-\d{2}-\d{2}/.test(val)) {
      return parsed.toLocaleDateString([], { month: "short", day: "numeric" });
    }
  }
  return age || "";
}

function getDomain(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

interface SourcesTopStripProps {
  sources: CitationSource[];
  verificationStatus?: VerificationStatus | null;
  counts?: ResearchCounts | null;
}

/** Perplexity / ChatGPT-Search style animated top source cards carousel. */
export const SourcesTopStrip: React.FC<SourcesTopStripProps> = ({
  sources,
  verificationStatus,
  counts,
}) => {
  const verified = sources.filter((s) => s.fetch_status !== "failed");
  if (verified.length === 0) return null;

  return (
    <div className="top-sources-wrap" aria-label="Retrieved research sources">
      <div className="top-sources-header">
        <div className="top-sources-label">
          <Globe size={13} className="top-sources-icon" />
          <span>Sources</span>
          <span className="top-sources-count">{verified.length}</span>
          {counts && (
            <span className="top-sources-sub">
              {counts.fetched} full text • {counts.total} inspected
            </span>
          )}
        </div>
        {verificationStatus === "verified" && (
          <span className="top-sources-badge ok">
            <ShieldCheck size={12} />
            <span>Verified</span>
          </span>
        )}
      </div>

      <div className="top-sources-rail">
        {verified.map((src, idx) => {
          const href = safeUrl(src.url);
          const domain = getDomain(src.url);
          const faviconUrl = domain
            ? `https://www.google.com/s2/favicons?domain=${encodeURIComponent(domain)}&sz=32`
            : "";

          return (
            <a
              key={src.source_id}
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="top-source-pill"
              style={{ animationDelay: `${Math.min(idx, 6) * 45}ms` }}
              title={src.title}
            >
              <div className="top-source-top">
                <span className="top-source-favicon-wrap">
                  {faviconUrl ? (
                    <img
                      src={faviconUrl}
                      alt=""
                      width={14}
                      height={14}
                      loading="lazy"
                      className="top-source-favicon"
                      onError={(e) => {
                        e.currentTarget.style.display = "none";
                      }}
                    />
                  ) : null}
                  <span className="top-source-pub">{src.publisher || domain || "Source"}</span>
                </span>
                <span className="top-source-num">
                  {typeof src.citation_number === "number" ? src.citation_number : idx + 1}
                </span>
              </div>
              <div className="top-source-title">{src.title}</div>
              <div className="top-source-foot">
                <span>
                  {src.fetch_status === "fetched"
                    ? src.browser_rendered
                      ? "Rendered"
                      : "Full text"
                    : "Snippet"}
                  {formatChipDate(src.published_at, src.age)
                    ? ` • ${formatChipDate(src.published_at, src.age)}`
                    : ""}
                </span>
                <ExternalLink size={11} style={{ opacity: 0.65 }} />
              </div>
            </a>
          );
        })}
      </div>
    </div>
  );
};

interface ToolResultWidgetsProps {
  toolActivities?: ToolActivityItem[];
}

/** Visual cards for Math calculations and Local Date/Time telemetry. */
export const ToolResultWidgets: React.FC<ToolResultWidgetsProps> = ({ toolActivities }) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  if (!toolActivities || toolActivities.length === 0) return null;

  const calcItems = toolActivities.filter(
    (t) =>
      t.toolName === "calculate" &&
      t.status === "success" &&
      t.output &&
      typeof t.output === "object" &&
      "result" in (t.output as Record<string, unknown>)
  );

  const timeItems = toolActivities.filter(
    (t) =>
      t.toolName === "get_current_datetime" &&
      t.status === "success" &&
      t.output &&
      typeof t.output === "object" &&
      "date" in (t.output as Record<string, unknown>)
  );

  if (calcItems.length === 0 && timeItems.length === 0) return null;

  const copyVal = async (key: string, val: string) => {
    try {
      await navigator.clipboard.writeText(val);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1600);
    } catch {
      // Clipboard blocked
    }
  };

  return (
    <div className="tool-visual-stack">
      {calcItems.map((item) => {
        const out = item.output as Record<string, unknown>;
        const rawRes = out.result;
        const formattedRes =
          typeof rawRes === "number" ? rawRes.toLocaleString() : String(rawRes ?? "");
        const expr = typeof out.expression === "string" ? out.expression.split("=")[0].trim() : "";

        return (
          <div key={item.callId} className="rich-widget-card calc-card">
            <div className="rich-widget-left">
              <div className="rich-widget-badge">
                <Calculator size={13} />
                <span>Computed Result</span>
              </div>
              {expr && <div className="calc-expression">{expr} =</div>}
              <div className="calc-result-val">{formattedRes}</div>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => void copyVal(item.callId, String(rawRes ?? ""))}
              title="Copy calculated result"
              aria-label="Copy calculated result"
            >
              {copiedKey === item.callId ? <Check size={14} /> : <Copy size={14} />}
            </button>
          </div>
        );
      })}

      {timeItems.map((item) => {
        const out = item.output as Record<string, unknown>;
        const dateStr = String(out.date ?? "");
        const timeStr = typeof out.time === "string" ? out.time : "";
        const weekday = typeof out.weekday === "string" ? out.weekday : "";
        const tz = typeof out.timezone_name === "string" ? out.timezone_name : "";
        const offset = typeof out.utc_offset === "string" ? `UTC${out.utc_offset}` : "";

        return (
          <div key={item.callId} className="rich-widget-card time-card">
            <div className="rich-widget-badge">
              <CalendarClock size={13} />
              <span>Local System Time</span>
            </div>
            <div className="time-card-main">
              {timeStr && <span className="time-card-clock">{timeStr}</span>}
              <div className="time-card-meta">
                <strong>{[weekday, dateStr].filter(Boolean).join(" • ")}</strong>
                {(tz || offset) && (
                  <span>{[tz, offset].filter(Boolean).join(" • ")}</span>
                )}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
};
