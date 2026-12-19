import React, { useState } from "react";
import { Check, Copy } from "lucide-react";
import type { CitationSource } from "../types/chat";
import {
  extractWebBundle,
  type ExtractedCodeBlock,
  WebCodePreview,
} from "./WebCodePreview";

interface MessageContentProps {
  content: string;
  isStreaming?: boolean;
  sources?: CitationSource[];
}

interface CodeBlockProps {
  language: string;
  code: string;
}

const CodeBlock: React.FC<CodeBlockProps> = ({ language, code }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard may be blocked in insecure context
    }
  };

  return (
    <div className="code-block-wrapper">
      <div className="code-block-header">
        <span>{language || "code"}</span>
        <button
          type="button"
          className="icon-btn"
          onClick={handleCopy}
          title="Copy code"
          aria-label="Copy code"
        >
          {copied ? <Check size={13} /> : <Copy size={13} />}
        </button>
      </div>
      <pre className="code-block-pre">
        <code>{code}</code>
      </pre>
    </div>
  );
};

function isSafeHttpUrl(url: string | undefined | null): url is string {
  return Boolean(url && /^https?:\/\//i.test(url.trim()));
}

function renderInline(
  text: string,
  sourcesByNumber: Map<number, CitationSource>
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]\n]+\]\(https?:\/\/[^)\s]+\)|\[\d+\])/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`code-${key++}`} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={`bold-${key++}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={`em-${key++}`}>{token.slice(1, -1)}</em>);
    } else if (/^\[[^\]\n]+\]\(https?:\/\/[^)\s]+\)$/.test(token)) {
      const linkMatch = /^\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)$/.exec(token);
      if (linkMatch) {
        nodes.push(
          <a
            key={`mdlink-${key++}`}
            href={linkMatch[2]}
            target="_blank"
            rel="noopener noreferrer"
            style={{ color: "var(--accent)", textDecoration: "underline" }}
          >
            {linkMatch[1]}
          </a>
        );
      }
    } else if (/^\[\d+\]$/.test(token)) {
      const num = Number(token.slice(1, -1));
      const matchedSource = sourcesByNumber.get(num);
      if (matchedSource && isSafeHttpUrl(matchedSource.url)) {
        nodes.push(
          <a
            key={`cite-${key++}`}
            href={matchedSource.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-citation-link"
            title={`${matchedSource.title}${matchedSource.publisher ? ` — ${matchedSource.publisher}` : ""}`}
          >
            {num}
          </a>
        );
      } else {
        nodes.push(token);
      }
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

function renderTextSegment(
  segment: string,
  baseKey: string,
  sourcesByNumber: Map<number, CitationSource>
): React.ReactNode[] {
  const lines = segment.split("\n");
  const elements: React.ReactNode[] = [];
  let listType: "ul" | "ol" | null = null;
  let listItems: string[] = [];
  let paragraphLines: string[] = [];
  let tableRows: string[][] = [];

  const splitTableCells = (rowLine: string): string[] => {
    const trimmedRow = rowLine.trim().replace(/^\|/, "").replace(/\|$/, "");
    return trimmedRow.split("|").map((cell) => cell.trim());
  };

  const isTableSeparator = (rowLine: string): boolean => {
    const cells = splitTableCells(rowLine);
    return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
  };

  const flushTable = (idx: number) => {
    if (tableRows.length === 0) return;
    const headerRow = tableRows[0];
    const bodyRows = tableRows.slice(1);
    elements.push(
      <div key={`${baseKey}-tbl-${idx}`} className="md-table-wrap">
        <table className="md-table">
          <thead>
            <tr>
              {headerRow.map((cell, ci) => (
                <th key={ci}>{renderInline(cell, sourcesByNumber)}</th>
              ))}
            </tr>
          </thead>
          {bodyRows.length > 0 && (
            <tbody>
              {bodyRows.map((row, ri) => (
                <tr key={ri}>
                  {headerRow.map((_, ci) => (
                    <td key={ci}>{renderInline(row[ci] ?? "", sourcesByNumber)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          )}
        </table>
      </div>
    );
    tableRows = [];
  };

  const flushParagraph = (idx: number) => {
    if (paragraphLines.length === 0) return;
    const text = paragraphLines.join("\n").trim();
    if (text) {
      elements.push(
        <p key={`${baseKey}-p-${idx}`}>
          {paragraphLines.map((line, lineIdx) => (
            <React.Fragment key={lineIdx}>
              {lineIdx > 0 && <br />}
              {renderInline(line, sourcesByNumber)}
            </React.Fragment>
          ))}
        </p>
      );
    }
    paragraphLines = [];
  };

  const flushList = (idx: number) => {
    if (!listType || listItems.length === 0) return;
    const Tag = listType;
    elements.push(
      <Tag key={`${baseKey}-list-${idx}`}>
        {listItems.map((item, itemIdx) => (
          <li key={itemIdx}>{renderInline(item, sourcesByNumber)}</li>
        ))}
      </Tag>
    );
    listType = null;
    listItems = [];
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();

    if (!trimmed) {
      flushParagraph(idx);
      flushList(idx);
      flushTable(idx);
      return;
    }

    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      flushParagraph(idx);
      flushList(idx);
      flushTable(idx);
      elements.push(<hr key={`${baseKey}-hr-${idx}`} className="md-hr" />);
      return;
    }

    if (trimmed.startsWith("|") && trimmed.includes("|", 1)) {
      flushParagraph(idx);
      flushList(idx);
      if (tableRows.length === 1 && isTableSeparator(trimmed)) {
        return;
      }
      tableRows.push(splitTableCells(trimmed));
      return;
    }
    flushTable(idx);

    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph(idx);
      flushList(idx);
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2], sourcesByNumber);
      if (level === 1) elements.push(<h1 key={`${baseKey}-h-${idx}`}>{content}</h1>);
      else if (level === 2) elements.push(<h2 key={`${baseKey}-h-${idx}`}>{content}</h2>);
      else elements.push(<h3 key={`${baseKey}-h-${idx}`}>{content}</h3>);
      return;
    }

    if (trimmed.startsWith("> ")) {
      flushParagraph(idx);
      flushList(idx);
      elements.push(
        <blockquote key={`${baseKey}-bq-${idx}`}>
          {renderInline(trimmed.slice(2), sourcesByNumber)}
        </blockquote>
      );
      return;
    }

    const ulMatch = /^[-*]\s+(.+)$/.exec(trimmed);
    if (ulMatch) {
      flushParagraph(idx);
      if (listType && listType !== "ul") flushList(idx);
      listType = "ul";
      listItems.push(ulMatch[1]);
      return;
    }

    const olMatch = /^\d+\.\s+(.+)$/.exec(trimmed);
    if (olMatch) {
      flushParagraph(idx);
      if (listType && listType !== "ol") flushList(idx);
      listType = "ol";
      listItems.push(olMatch[1]);
      return;
    }

    flushList(idx);
    paragraphLines.push(line);
  });

  flushParagraph(lines.length);
  flushList(lines.length);
  flushTable(lines.length);
  return elements;
}

export const MessageContent: React.FC<MessageContentProps> = ({
  content,
  isStreaming,
  sources,
}) => {
  const sourcesByNumber = new Map<number, CitationSource>();
  for (const src of sources ?? []) {
    if (typeof src.citation_number === "number") {
      sourcesByNumber.set(src.citation_number, src);
    }
  }

  const parts: React.ReactNode[] = [];
  const extractedBlocks: ExtractedCodeBlock[] = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)[ \t]*\r?\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let blockIndex = 0;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      parts.push(
        ...renderTextSegment(
          content.slice(lastIndex, match.index),
          `seg-${blockIndex++}`,
          sourcesByNumber
        )
      );
    }
    const lang = match[1];
    const cleanCode = match[2].replace(/\n$/, "");
    extractedBlocks.push({ language: lang, code: cleanCode });
    parts.push(
      <CodeBlock
        key={`code-${blockIndex++}`}
        language={lang}
        code={cleanCode}
      />
    );
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < content.length) {
    parts.push(
      ...renderTextSegment(
        content.slice(lastIndex),
        `seg-${blockIndex++}`,
        sourcesByNumber
      )
    );
  }

  const { hasPreviewableWebCode } = extractWebBundle(extractedBlocks);
  const hasOpeningHtmlFenceWhileStreaming = Boolean(
    isStreaming && /```(?:html?|svg)\b/i.test(content)
  );

  return (
    <div className="md-content">
      {parts}
      {(hasPreviewableWebCode || hasOpeningHtmlFenceWhileStreaming) && (
        <WebCodePreview blocks={extractedBlocks} isStreaming={isStreaming} />
      )}
      {isStreaming && <span className="streaming-cursor" aria-label="Streaming response" />}
    </div>
  );
};
