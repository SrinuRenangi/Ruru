import React from "react";

/** Animated Ruru emblem that pulses/orbits smoothly while streaming or thinking. */
export const AnimatedRuruIcon: React.FC<{ size?: number; active?: boolean }> = ({
  size = 20,
  active = false,
}) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={active ? "anim-meridian active" : "anim-meridian"}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ruruAnimGold" x1="3" y1="3" x2="25" y2="25" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#f5c45e" />
          <stop offset="55%" stopColor="#e5a93c" />
          <stop offset="100%" stopColor="#c47f17" />
        </linearGradient>
      </defs>
      <circle
        cx="14"
        cy="14"
        r="11.25"
        stroke="url(#ruruAnimGold)"
        strokeWidth="1.6"
        strokeOpacity={active ? "0.35" : "0.85"}
      />
      {active && (
        <circle
          cx="14"
          cy="14"
          r="11.25"
          stroke="url(#ruruAnimGold)"
          strokeWidth="2"
          strokeLinecap="round"
          strokeDasharray="24 48"
          className="anim-orbit-ring"
        />
      )}
      <path d="M14 4.4L17.2 13.2L14 11.7L10.8 13.2L14 4.4Z" fill="url(#ruruAnimGold)" />
      <path d="M14 23.6L10.8 14.8L14 16.3L17.2 14.8L14 23.6Z" fill="#f3f2ef" fillOpacity="0.82" />
      <circle cx="14" cy="14" r="1.65" fill="#0c0d10" stroke="url(#ruruAnimGold)" strokeWidth="1.2" />
    </svg>
  );
};

export const AnimatedMeridianIcon = AnimatedRuruIcon;

/** Concentric pulsing radar icon for live web & news research steps. */
export const AnimatedRadarIcon: React.FC<{ size?: number; active?: boolean }> = ({
  size = 16,
  active = true,
}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={active ? "anim-radar active" : "anim-radar"}
    aria-hidden="true"
  >
    <circle cx="12" cy="12" r="2.2" fill="currentColor" />
    <circle
      cx="12"
      cy="12"
      r="6"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeOpacity="0.7"
      className={active ? "radar-ring-1" : ""}
    />
    <circle
      cx="12"
      cy="12"
      r="10"
      stroke="currentColor"
      strokeWidth="1.35"
      strokeOpacity="0.4"
      strokeDasharray="16 10"
      className={active ? "radar-ring-2" : ""}
    />
  </svg>
);

/** Smooth Claude/GPT harmonic wave bars for active thinking/streaming states. */
export const AnimatedThinkingWave: React.FC = () => (
  <span className="thinking-wave" aria-hidden="true">
    <span className="wave-bar" />
    <span className="wave-bar" />
    <span className="wave-bar" />
    <span className="wave-bar" />
  </span>
);
