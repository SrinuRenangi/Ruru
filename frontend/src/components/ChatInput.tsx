import React, { useEffect, useRef } from "react";
import { ArrowUp, Cpu, Globe, Shield, Sparkles, Square } from "lucide-react";
import type { ResearchMode } from "../types/chat";

interface ChatInputProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  isStreaming: boolean;
  isReady: boolean;
  modelName: string;
  researchMode: ResearchMode;
  onChangeResearchMode: (mode: ResearchMode) => void;
}

const MODE_OPTIONS: Array<{ id: ResearchMode; label: string; icon: React.ElementType; title: string }> = [
  { id: "auto", label: "Auto", icon: Sparkles, title: "Automatically research live info when needed" },
  { id: "always_research", label: "Always Web", icon: Globe, title: "Always verify with live web & news search" },
  { id: "local_only", label: "Local", icon: Shield, title: "Private offline Qwen inference only" },
];

export const ChatInput: React.FC<ChatInputProps> = ({
  value,
  onChange,
  onSend,
  onStop,
  isStreaming,
  isReady,
  modelName,
  researchMode,
  onChangeResearchMode,
}) => {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!isStreaming && isReady && value.trim()) {
        onSend();
      }
    }
  };

  const canSend = !isStreaming && isReady && value.trim().length > 0;

  return (
    <div className="composer-wrapper">
      <div className="composer-box">
        <textarea
          ref={textareaRef}
          className="composer-textarea"
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            isReady
              ? "Ask Ruru anything — reasoning, decisions, research, or analysis..."
              : "Waiting for local Ollama model readiness..."
          }
          disabled={!isReady && !isStreaming}
          aria-label="Message input"
        />

        <div className="composer-footer">
          <div className="composer-controls">
            <div className="mode-segmented" role="group" aria-label="Research Mode">
              {MODE_OPTIONS.map((opt) => {
                const Icon = opt.icon;
                const active = researchMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={isStreaming}
                    title={opt.title}
                    className={`mode-seg-btn ${active ? "active" : ""}`}
                    onClick={() => onChangeResearchMode(opt.id)}
                  >
                    <Icon size={12} />
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>

            <span className="composer-model-tag pill-hide-mobile" title="Local inference model">
              <Cpu size={11} />
              <span>{modelName}</span>
            </span>
          </div>

          {isStreaming ? (
            <button type="button" className="stop-btn" onClick={onStop}>
              <Square size={12} fill="currentColor" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="button"
              className="send-btn"
              onClick={onSend}
              disabled={!canSend}
              aria-label="Send message"
              title="Send (Enter)"
            >
              <ArrowUp size={16} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
