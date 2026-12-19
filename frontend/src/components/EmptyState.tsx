import React from "react";
import { BookOpen, CloudSun, Globe2, TrendingUp } from "lucide-react";
import { BrandLogo } from "./BrandLogo";

interface EmptyStateProps {
  modelName: string;
  isReady: boolean;
  onSelectPrompt: (prompt: string) => void;
}

const STARTER_PROMPTS = [
  {
    label: "Live Local Weather",
    icon: CloudSun,
    prompt: "What is the exact weather in Bangalore Harlur area today?",
  },
  {
    label: "Global Finance",
    icon: TrendingUp,
    prompt: "Put current trending news over the world in the finance sector.",
  },
  {
    label: "India & Semiconductor News",
    icon: Globe2,
    prompt: "Give me the latest news on semiconductor manufacturing in India.",
  },
  {
    label: "Research & Wikipedia",
    icon: BookOpen,
    prompt: "Search academic research papers and overview on sovereign AI.",
  },
];

export const EmptyState: React.FC<EmptyStateProps> = ({
  modelName,
  isReady,
  onSelectPrompt,
}) => {
  return (
    <div className="empty-state">
      <div className="empty-badge" aria-hidden="true">
        <BrandLogo size={30} />
      </div>

      <h2 className="empty-title">Ask Ruru anything</h2>
      <p className="empty-desc">
        Srivan&apos;s Personal Cognitive Digital Twin powered locally by{" "}
        <span className="mono-badge">{modelName}</span> — adapting to your reasoning, domain
        expertise, and preferences with live verified research.
      </p>

      <div className="starter-grid">
        {STARTER_PROMPTS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.label}
              type="button"
              className="starter-card"
              disabled={!isReady}
              onClick={() => onSelectPrompt(item.prompt)}
            >
              <span className="starter-label">
                <Icon size={13} />
                <span>{item.label}</span>
              </span>
              <span className="starter-text">{item.prompt}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
