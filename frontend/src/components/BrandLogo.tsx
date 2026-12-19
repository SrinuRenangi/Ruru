import React from "react";

interface BrandLogoProps {
  size?: number;
}

/** Custom geometric Ruru compass-prism emblem for Srivan's Personal Cognitive Digital Twin. */
export const BrandLogo: React.FC<BrandLogoProps> = ({ size = 20 }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ruruGold" x1="3" y1="3" x2="25" y2="25" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#f5c45e" />
          <stop offset="55%" stopColor="#e5a93c" />
          <stop offset="100%" stopColor="#c47f17" />
        </linearGradient>
      </defs>
      <circle
        cx="14"
        cy="14"
        r="11.25"
        stroke="url(#ruruGold)"
        strokeWidth="1.75"
        strokeOpacity="0.9"
      />
      <path
        d="M14 4.2L17.3 13.3L14 11.7L10.7 13.3L14 4.2Z"
        fill="url(#ruruGold)"
      />
      <path
        d="M14 23.8L10.7 14.7L14 16.3L17.3 14.7L14 23.8Z"
        fill="#f3f2ef"
        fillOpacity="0.82"
      />
      <circle cx="14" cy="14" r="1.7" fill="#0c0d10" stroke="url(#ruruGold)" strokeWidth="1.2" />
    </svg>
  );
};
