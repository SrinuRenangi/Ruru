import React, { useMemo, useState } from "react";
import {
  Cloud,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSun,
  Droplets,
  MapPin,
  Sun,
  Thermometer,
  Wind,
} from "lucide-react";
import type { WeatherHourlyPoint, WeatherWidgetData } from "../types/chat";

interface WeatherWidgetProps {
  data: WeatherWidgetData;
}

type ChartMetric = "temp" | "precip" | "wind";

function WeatherConditionIcon({ condition, size = 22 }: { condition: string; size?: number }) {
  const lower = condition.toLowerCase();
  if (lower.includes("thunder")) return <CloudLightning size={size} className="weather-cond-icon rain" />;
  if (lower.includes("rain") || lower.includes("drizzle") || lower.includes("shower")) {
    return <CloudRain size={size} className="weather-cond-icon rain" />;
  }
  if (lower.includes("fog")) return <CloudFog size={size} className="weather-cond-icon muted" />;
  if (lower.includes("partly") || lower.includes("mainly clear")) {
    return <CloudSun size={size} className="weather-cond-icon warm" />;
  }
  if (lower.includes("overcast") || lower.includes("cloud")) {
    return <Cloud size={size} className="weather-cond-icon muted" />;
  }
  return <Sun size={size} className="weather-cond-icon warm" />;
}

function compactLocationName(resolved: string, requested: string): { primary: string; detail: string } {
  const parts = resolved
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length >= 2) {
    const cleanParts = parts.filter((p) => !/^\d{5,6}$/.test(p));
    const head = cleanParts.slice(0, 2).join(", ");
    return {
      primary: head || requested,
      detail: resolved,
    };
  }
  return { primary: resolved || requested, detail: "" };
}

function formatDayLabel(dateIso: string, idx: number): string {
  if (idx === 0) return "Today";
  if (idx === 1) return "Tomorrow";
  const d = new Date(`${dateIso}T00:00:00`);
  if (Number.isNaN(d.getTime())) return dateIso;
  return d.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" });
}

export const WeatherWidget: React.FC<WeatherWidgetProps> = ({ data }) => {
  const [metric, setMetric] = useState<ChartMetric>("temp");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const loc = compactLocationName(data.resolved_location, data.requested_location);
  const hourly = useMemo(() => {
    const raw = data.hourly_today ?? [];
    if (raw.length === 0) return [];
    // Show from 05:00 through 23:00 when full 24h is present for a clean morning-to-night view
    const morningStart = raw.findIndex((pt) => pt.label >= "05:00" || pt.is_current);
    return morningStart > 0 && raw.length - morningStart >= 8 ? raw.slice(morningStart) : raw;
  }, [data.hourly_today]);

  const chartStats = useMemo(() => {
    if (hourly.length < 2) return null;
    const width = 620;
    const height = 152;
    const padX = 28;
    const padTop = 22;
    const padBottom = 26;
    const plotW = width - padX * 2;
    const plotH = height - padTop - padBottom;

    const extractVal = (pt: WeatherHourlyPoint): number => {
      if (metric === "precip") return Number(pt.precip_prob_pct ?? 0);
      if (metric === "wind") return Number(pt.wind_speed_kmh ?? 0);
      return Number(pt.temp_c ?? 0);
    };

    const vals = hourly.map(extractVal);
    const rawMin = Math.min(...vals);
    const rawMax = Math.max(...vals);
    const minVal = metric === "precip" ? 0 : Math.floor(rawMin - 1.5);
    const maxVal =
      metric === "precip"
        ? Math.max(40, Math.ceil(rawMax / 10) * 10)
        : Math.max(minVal + 3, Math.ceil(rawMax + 1.5));
    const span = maxVal - minVal || 1;

    const points = hourly.map((pt, idx) => {
      const x = padX + (idx / Math.max(1, hourly.length - 1)) * plotW;
      const val = extractVal(pt);
      const y = padTop + plotH - ((val - minVal) / span) * plotH;
      return { x, y, val, pt, idx };
    });

    // Smooth cubic bezier path
    const buildSmoothPath = (pts: typeof points) => {
      if (pts.length === 0) return "";
      let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
      for (let i = 1; i < pts.length; i++) {
        const prev = pts[i - 1];
        const curr = pts[i];
        const cx = ((prev.x + curr.x) / 2).toFixed(1);
        d += ` C ${cx} ${prev.y.toFixed(1)}, ${cx} ${curr.y.toFixed(1)}, ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
      }
      return d;
    };

    const linePath = buildSmoothPath(points);
    const baselineY = padTop + plotH;
    const areaPath = `${linePath} L ${points[points.length - 1].x.toFixed(1)} ${baselineY.toFixed(1)} L ${points[0].x.toFixed(1)} ${baselineY.toFixed(1)} Z`;
    const currentPoint = points.find((p) => p.pt.is_current) ?? null;

    return { width, height, padTop, baselineY, points, linePath, areaPath, currentPoint, minVal, maxVal };
  }, [hourly, metric]);

  const activePoint =
    hoverIdx !== null && chartStats?.points[hoverIdx]
      ? chartStats.points[hoverIdx]
      : chartStats?.currentPoint ?? null;

  const observedTimeLabel = data.observed_at
    ? data.observed_at.slice(11, 16) || data.observed_at
    : "";

  return (
    <section className="weather-card" aria-label={`Live weather for ${loc.primary}`}>
      <div className="weather-card-header">
        <div className="weather-location-block">
          <div className="weather-location-title">
            <MapPin size={14} className="weather-pin-icon" />
            <span>{loc.primary}</span>
          </div>
          {loc.detail && (
            <div className="weather-location-sub" title={loc.detail}>
              {loc.detail}
            </div>
          )}
        </div>

        <div className="weather-observed-pill">
          <span className="weather-live-dot" />
          <span>{observedTimeLabel ? `Observed ${observedTimeLabel}` : "Live telemetry"}</span>
        </div>
      </div>

      <div className="weather-hero-row">
        <div className="weather-temp-hero">
          <WeatherConditionIcon condition={data.condition} size={34} />
          <div>
            <div className="weather-temp-value">
              {data.temperature_c !== null ? `${data.temperature_c.toFixed(1)}°C` : "--"}
            </div>
            <div className="weather-cond-label">{data.condition}</div>
          </div>
        </div>

        <div className="weather-metrics-grid">
          <div className="weather-metric-tile">
            <span className="weather-metric-key">
              <Thermometer size={12} />
              Feels like
            </span>
            <span className="weather-metric-val">
              {data.feels_like_c !== null ? `${data.feels_like_c.toFixed(1)}°C` : "--"}
            </span>
          </div>
          <div className="weather-metric-tile">
            <span className="weather-metric-key">
              <Droplets size={12} />
              Humidity
            </span>
            <span className="weather-metric-val">
              {data.humidity_pct !== null ? `${data.humidity_pct}%` : "--"}
            </span>
          </div>
          <div className="weather-metric-tile">
            <span className="weather-metric-key">
              <Wind size={12} />
              Wind
            </span>
            <span className="weather-metric-val">
              {data.wind_speed_kmh !== null ? `${data.wind_speed_kmh} km/h` : "--"}
            </span>
          </div>
          <div className="weather-metric-tile">
            <span className="weather-metric-key">
              <CloudRain size={12} />
              Precip / Cloud
            </span>
            <span className="weather-metric-val">
              {data.precipitation_mm ?? 0} mm • {data.cloud_cover_pct ?? 0}%
            </span>
          </div>
        </div>
      </div>

      {chartStats && (
        <div className="weather-chart-section">
          <div className="weather-chart-toolbar">
            <div className="weather-chart-caption">
              {activePoint ? (
                <span>
                  <strong>{activePoint.pt.label}</strong>
                  {activePoint.pt.is_current ? " (Now)" : ""} •{" "}
                  {activePoint.pt.temp_c !== null ? `${activePoint.pt.temp_c}°C` : "--"} •{" "}
                  {activePoint.pt.precip_prob_pct ?? 0}% rain •{" "}
                  {activePoint.pt.wind_speed_kmh ?? "--"} km/h wind
                </span>
              ) : (
                <span>Today&apos;s hourly progression since morning</span>
              )}
            </div>

            <div className="weather-metric-tabs" role="tablist" aria-label="Hourly chart metric">
              <button
                type="button"
                role="tab"
                aria-selected={metric === "temp"}
                className={`weather-tab ${metric === "temp" ? "active" : ""}`}
                onClick={() => setMetric("temp")}
              >
                Temp
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={metric === "precip"}
                className={`weather-tab ${metric === "precip" ? "active" : ""}`}
                onClick={() => setMetric("precip")}
              >
                Rain %
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={metric === "wind"}
                className={`weather-tab ${metric === "wind" ? "active" : ""}`}
                onClick={() => setMetric("wind")}
              >
                Wind
              </button>
            </div>
          </div>

          <div className="weather-svg-wrap">
            <svg
              key={metric}
              viewBox={`0 0 ${chartStats.width} ${chartStats.height}`}
              className="weather-svg"
              role="img"
              aria-label="Hourly weather chart"
              onMouseLeave={() => setHoverIdx(null)}
            >
              <defs>
                <linearGradient id="weatherAreaFill" x1="0" y1="0" x2="0" y2="1">
                  <stop
                    offset="0%"
                    stopColor={metric === "precip" ? "#60a5fa" : metric === "wind" ? "#34d399" : "#e5a93c"}
                    stopOpacity="0.34"
                  />
                  <stop
                    offset="100%"
                    stopColor={metric === "precip" ? "#60a5fa" : metric === "wind" ? "#34d399" : "#e5a93c"}
                    stopOpacity="0.02"
                  />
                </linearGradient>
              </defs>

              <line
                x1={28}
                y1={chartStats.baselineY}
                x2={chartStats.width - 28}
                y2={chartStats.baselineY}
                stroke="rgba(255,255,255,0.08)"
                strokeDasharray="3 3"
              />

              <path d={chartStats.areaPath} fill="url(#weatherAreaFill)" className="weather-area-anim" />
              <path
                d={chartStats.linePath}
                fill="none"
                stroke={metric === "precip" ? "#60a5fa" : metric === "wind" ? "#34d399" : "#e5a93c"}
                strokeWidth="2.5"
                strokeLinecap="round"
                className="weather-line-anim"
              />

              {chartStats.currentPoint && (
                <line
                  x1={chartStats.currentPoint.x}
                  y1={chartStats.padTop - 4}
                  x2={chartStats.currentPoint.x}
                  y2={chartStats.baselineY}
                  stroke="rgba(229, 169, 60, 0.45)"
                  strokeDasharray="3 3"
                />
              )}

              {chartStats.points.map((p, idx) => {
                const showTick = idx === 0 || idx === chartStats.points.length - 1 || idx % 3 === 0;
                const isSelected = hoverIdx === idx || (hoverIdx === null && p.pt.is_current);
                const strokeColor =
                  metric === "precip" ? "#60a5fa" : metric === "wind" ? "#34d399" : "#e5a93c";
                return (
                  <g key={p.pt.time} onMouseEnter={() => setHoverIdx(idx)} style={{ cursor: "pointer" }}>
                    <rect
                      x={p.x - 14}
                      y={0}
                      width={28}
                      height={chartStats.height}
                      fill="transparent"
                    />
                    {isSelected && (
                      <>
                        <circle
                          cx={p.x}
                          cy={p.y}
                          r={6}
                          fill={strokeColor}
                          fillOpacity="0.22"
                        />
                        <circle
                          cx={p.x}
                          cy={p.y}
                          r={3.5}
                          fill={strokeColor}
                          stroke="#121418"
                          strokeWidth="1.5"
                        />
                        <text
                          x={p.x}
                          y={Math.max(12, p.y - 10)}
                          textAnchor="middle"
                          className="weather-svg-val"
                        >
                          {metric === "temp"
                            ? `${Math.round(p.val)}°`
                            : metric === "precip"
                              ? `${Math.round(p.val)}%`
                              : `${Math.round(p.val)}`}
                        </text>
                      </>
                    )}
                    {showTick && (
                      <text
                        x={p.x}
                        y={chartStats.height - 6}
                        textAnchor="middle"
                        className={`weather-svg-tick ${p.pt.is_current ? "now" : ""}`}
                      >
                        {p.pt.is_current ? "Now" : p.pt.label}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>
        </div>
      )}

      {data.forecast_3day && data.forecast_3day.length > 0 && (
        <div className="weather-forecast-strip">
          {data.forecast_3day.map((day, idx) => (
            <div key={day.date} className="weather-day-card">
              <span className="weather-day-name">{formatDayLabel(day.date, idx)}</span>
              <span className="weather-day-cond">
                <WeatherConditionIcon condition={day.condition} size={15} />
                <span>{day.condition}</span>
              </span>
              <span className="weather-day-temps">
                <strong>{day.temp_max_c !== null ? `${Math.round(day.temp_max_c)}°` : "--"}</strong>
                <span>/ {day.temp_min_c !== null ? `${Math.round(day.temp_min_c)}°` : "--"}</span>
                {typeof day.precipitation_probability_pct === "number" && (
                  <span className="weather-day-rain">• {day.precipitation_probability_pct}%</span>
                )}
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
};
