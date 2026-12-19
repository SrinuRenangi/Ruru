import React, { useMemo, useState } from "react";
import { Check, Code2, Copy, Eye, Maximize2, Play, RotateCw, X } from "lucide-react";

export interface ExtractedCodeBlock {
  language: string;
  code: string;
}

function normalizeLang(lang: string): string {
  return (lang || "").trim().toLowerCase();
}

export function extractWebBundle(blocks: ExtractedCodeBlock[]): {
  hasPreviewableWebCode: boolean;
  htmlBlocks: string[];
  cssBlocks: string[];
  jsBlocks: string[];
  svgBlocks: string[];
} {
  const htmlBlocks: string[] = [];
  const cssBlocks: string[] = [];
  const jsBlocks: string[] = [];
  const svgBlocks: string[] = [];

  for (const b of blocks) {
    const lang = normalizeLang(b.language);
    const trimmed = b.code.trim();
    if (!trimmed) continue;
    if (lang === "html" || lang === "htm") {
      htmlBlocks.push(trimmed);
    } else if (lang === "css") {
      cssBlocks.push(trimmed);
    } else if (lang === "js" || lang === "javascript") {
      jsBlocks.push(trimmed);
    } else if (lang === "svg") {
      svgBlocks.push(trimmed);
    } else if (!lang && /<html[\s>]|<!doctype\s+html|<div[\s>]|<canvas[\s>]/i.test(trimmed)) {
      htmlBlocks.push(trimmed);
    }
  }

  const hasPreviewableWebCode = htmlBlocks.length > 0 || svgBlocks.length > 0;
  return { hasPreviewableWebCode, htmlBlocks, cssBlocks, jsBlocks, svgBlocks };
}

export function buildPreviewSrcDoc(blocks: ExtractedCodeBlock[]): string | null {
  const { hasPreviewableWebCode, htmlBlocks, cssBlocks, jsBlocks, svgBlocks } =
    extractWebBundle(blocks);
  if (!hasPreviewableWebCode) return null;

  let baseHtml = htmlBlocks.join("\n") || svgBlocks.join("\n");
  const extraCss = cssBlocks.join("\n\n");
  const extraJs = jsBlocks.join("\n\n");

  // Remove broken local relative stylesheet/script links when bundling separate blocks
  if (extraCss) {
    baseHtml = baseHtml.replace(
      /<link\b[^>]*rel=["']?stylesheet["']?[^>]*href=["']?(?!https?:\/\/)[^"'>\s]+["']?[^>]*>/gi,
      ""
    );
  }
  if (extraJs) {
    baseHtml = baseHtml.replace(
      /<script\b[^>]*src=["']?(?!https?:\/\/)[^"'>\s]+["']?[^>]*>\s*<\/script>/gi,
      ""
    );
  }

  const styleTag = extraCss ? `<style>\n${extraCss}\n</style>` : "";
  const scriptTag = extraJs
    ? `<script>\ntry {\n${extraJs}\n} catch (err) { console.error("Preview script error:", err); }\n</script>`
    : "";

  const hasFullDoc = /<!doctype\s+html|<html[\s>]/i.test(baseHtml);
  if (!hasFullDoc) {
    return `<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  html, body { margin: 0; padding: 0; min-height: 100%; font-family: system-ui, -apple-system, sans-serif; }
</style>
${styleTag}
</head>
<body>
${baseHtml}
${scriptTag}
</body>
</html>`;
  }

  let doc = baseHtml;
  if (styleTag) {
    if (/<\/head>/i.test(doc)) {
      doc = doc.replace(/<\/head>/i, `${styleTag}\n</head>`);
    } else if (/<body[\s>]/i.test(doc)) {
      doc = doc.replace(/<body([\s>])/i, `<head>${styleTag}</head>\n<body$1`);
    } else {
      doc = `${styleTag}\n${doc}`;
    }
  }

  if (scriptTag) {
    if (/<\/body>/i.test(doc)) {
      doc = doc.replace(/<\/body>/i, `${scriptTag}\n</body>`);
    } else if (/<\/html>/i.test(doc)) {
      doc = doc.replace(/<\/html>/i, `${scriptTag}\n</html>`);
    } else {
      doc = `${doc}\n${scriptTag}`;
    }
  }

  return doc;
}

interface WebCodePreviewProps {
  blocks: ExtractedCodeBlock[];
  isStreaming?: boolean;
}

export const WebCodePreview: React.FC<WebCodePreviewProps> = ({ blocks, isStreaming = false }) => {
  const srcDoc = useMemo(() => (isStreaming ? null : buildPreviewSrcDoc(blocks)), [blocks, isStreaming]);
  const [activeTab, setActiveTab] = useState<"preview" | "source">("preview");
  const [reloadSeed, setReloadSeed] = useState(0);
  const [fullscreen, setFullscreen] = useState(false);
  const [copiedBundle, setCopiedBundle] = useState(false);

  if (isStreaming) {
    return (
      <div className="web-preview-pending">
        <Play size={13} style={{ color: "var(--accent)" }} />
        <span>Generating HTML/CSS/JS code — live interactive preview will render automatically once finished...</span>
      </div>
    );
  }

  if (!srcDoc) return null;

  const handleCopyFullHtml = async () => {
    try {
      await navigator.clipboard.writeText(srcDoc);
      setCopiedBundle(true);
      setTimeout(() => setCopiedBundle(false), 1800);
    } catch {
      // Clipboard may be unavailable
    }
  };

  return (
    <>
      <div className="web-preview-card" aria-label="Interactive UI Preview">
        <div className="web-preview-toolbar">
          <div className="web-preview-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "preview"}
              className={`web-preview-tab ${activeTab === "preview" ? "active" : ""}`}
              onClick={() => setActiveTab("preview")}
            >
              <Eye size={13} />
              <span>Live Preview</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "source"}
              className={`web-preview-tab ${activeTab === "source" ? "active" : ""}`}
              onClick={() => setActiveTab("source")}
            >
              <Code2 size={13} />
              <span>Combined HTML</span>
            </button>
          </div>

          <div className="web-preview-actions">
            <button
              type="button"
              className="web-preview-btn"
              onClick={() => setReloadSeed((s) => s + 1)}
              title="Restart animation / reload preview"
            >
              <RotateCw size={12} />
              <span>Replay</span>
            </button>
            <button
              type="button"
              className="web-preview-btn"
              onClick={() => void handleCopyFullHtml()}
              title="Copy self-contained index.html"
            >
              {copiedBundle ? <Check size={12} /> : <Copy size={12} />}
              <span>{copiedBundle ? "Copied" : "Copy HTML"}</span>
            </button>
            <button
              type="button"
              className="web-preview-btn"
              onClick={() => setFullscreen(true)}
              title="Expand fullscreen preview"
            >
              <Maximize2 size={12} />
              <span>Expand</span>
            </button>
          </div>
        </div>

        {activeTab === "preview" ? (
          <div className="web-preview-frame-wrap">
            <iframe
              key={`inline-${reloadSeed}`}
              title="Live UI Preview"
              sandbox="allow-scripts"
              srcDoc={srcDoc}
              className="web-preview-iframe"
            />
          </div>
        ) : (
          <pre className="code-block-pre web-preview-source-pre">
            <code>{srcDoc}</code>
          </pre>
        )}
      </div>

      {fullscreen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Fullscreen UI Preview"
        >
          <div className="web-preview-fullscreen-modal">
            <div className="web-preview-toolbar">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Eye size={15} style={{ color: "var(--accent)" }} />
                <strong style={{ fontSize: 13.5 }}>Live UI Preview</strong>
              </div>
              <div className="web-preview-actions">
                <button
                  type="button"
                  className="web-preview-btn"
                  onClick={() => setReloadSeed((s) => s + 1)}
                >
                  <RotateCw size={12} />
                  <span>Replay</span>
                </button>
                <button
                  type="button"
                  className="web-preview-btn"
                  onClick={() => void handleCopyFullHtml()}
                >
                  {copiedBundle ? <Check size={12} /> : <Copy size={12} />}
                  <span>{copiedBundle ? "Copied" : "Copy HTML"}</span>
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setFullscreen(false)}
                  aria-label="Close fullscreen preview"
                >
                  <X size={17} />
                </button>
              </div>
            </div>
            <iframe
              key={`full-${reloadSeed}`}
              title="Fullscreen UI Preview"
              sandbox="allow-scripts"
              srcDoc={srcDoc}
              className="web-preview-iframe-full"
            />
          </div>
        </div>
      )}
    </>
  );
};
