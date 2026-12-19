"""Free, zero-API-key live weather & locality geocoding using OpenStreetMap Nominatim and Open-Meteo."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_NOISE_WORDS_RE = re.compile(
    r"\b(area|locality|region|neighbourhood|neighborhood|city|town|district|weather|climate|temperature|in|near|at|around)\b",
    re.IGNORECASE,
)


def _describe_wmo_code(code: Any) -> str:
    try:
        num = int(code)
    except (TypeError, ValueError):
        return "Unknown conditions"
    return _WMO_WEATHER_CODES.get(num, f"Weather code {num}")


def _build_location_candidates(raw_location: str) -> list[str]:
    """Generate clean geocoding query candidates handling typos and words like 'area'."""
    cleaned = " ".join(raw_location.strip().split())
    stripped_noise = " ".join(_NOISE_WORDS_RE.sub(" ", cleaned).split()).strip(" ,.-")
    candidates: list[str] = []
    for candidate in (cleaned, stripped_noise):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    # Also try reversed tokens (e.g. 'banglore Harlur' -> 'Harlur, banglore') for Nominatim
    if stripped_noise:
        tokens = [t.strip(",") for t in stripped_noise.split() if t.strip(",")]
        if len(tokens) >= 2:
            comma_joined = ", ".join(reversed(tokens))
            if comma_joined not in candidates:
                candidates.append(comma_joined)
            last_token = tokens[-1]
            first_token = tokens[0]
            if last_token not in candidates and len(last_token) > 2:
                candidates.append(last_token)
            if first_token not in candidates and len(first_token) > 2:
                candidates.append(first_token)
    return candidates or [cleaned]


async def _geocode_nominatim(
    client: httpx.AsyncClient,
    query: str,
) -> dict[str, Any] | None:
    try:
        resp = await client.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "json", "limit": 1, "addressdetails": 1},
        )
        if resp.status_code != 200:
            return None
        rows = resp.json()
        if isinstance(rows, list) and rows:
            first = rows[0]
            lat = float(first["lat"])
            lon = float(first["lon"])
            return {
                "name": str(first.get("display_name") or query),
                "latitude": lat,
                "longitude": lon,
                "geocoder": "OpenStreetMap Nominatim",
            }
    except Exception as exc:
        logger.debug("Nominatim geocode skipped for '%s' (%s)", query, type(exc).__name__)
    return None


async def _geocode_open_meteo(
    client: httpx.AsyncClient,
    query: str,
) -> dict[str, Any] | None:
    try:
        resp = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 1, "language": "en", "format": "json"},
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        results = data.get("results") or []
        if isinstance(results, list) and results:
            first = results[0]
            parts = [
                str(first.get("name") or "").strip(),
                str(first.get("admin1") or "").strip(),
                str(first.get("country") or "").strip(),
            ]
            label = ", ".join(p for p in parts if p)
            return {
                "name": label or query,
                "latitude": float(first["latitude"]),
                "longitude": float(first["longitude"]),
                "geocoder": "Open-Meteo Geocoding",
            }
    except Exception as exc:
        logger.debug("Open-Meteo geocode skipped for '%s' (%s)", query, type(exc).__name__)
    return None


async def fetch_live_weather(
    location: str,
    *,
    timeout: float = 10.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Resolve neighborhood/city coordinates and fetch live weather + 3-day outlook via Open-Meteo."""
    cleaned_location = " ".join(location.strip().split())
    if not cleaned_location:
        raise ValueError("Location must not be empty.")

    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=4.0),
        "headers": {"User-Agent": "LocalNewsAI/1.0 (https://localhost; contact@localhost)"},
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport

    candidates = _build_location_candidates(cleaned_location)
    geo: dict[str, Any] | None = None

    async with httpx.AsyncClient(**kwargs) as client:
        # Try Nominatim first on specific multi-word / neighborhood queries, then Open-Meteo Geocoding
        for cand in candidates[:3]:
            geo = await _geocode_nominatim(client, cand)
            if geo is not None:
                break
        if geo is None:
            for cand in candidates:
                geo = await _geocode_open_meteo(client, cand)
                if geo is not None:
                    break

        if geo is None:
            raise ValueError(
                f"Could not find geographic coordinates for '{cleaned_location}'. "
                "Try specifying a clearer neighborhood, city, or country name."
            )

        lat = geo["latitude"]
        lon = geo["longitude"]
        weather_resp = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "is_day,precipitation,rain,cloud_cover,weather_code,"
                    "wind_speed_10m,wind_direction_10m"
                ),
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation_probability,weather_code",
                "timezone": "auto",
                "forecast_days": 3,
            },
        )
        weather_resp.raise_for_status()
        forecast = weather_resp.json()

    current = forecast.get("current") or {}
    current_units = forecast.get("current_units") or {}
    daily = forecast.get("daily") or {}
    hourly = forecast.get("hourly") or {}

    condition = _describe_wmo_code(current.get("weather_code"))
    temp_c = current.get("temperature_2m")
    feels_like_c = current.get("apparent_temperature")
    humidity_pct = current.get("relative_humidity_2m")
    wind_kmh = current.get("wind_speed_10m")
    wind_dir_deg = current.get("wind_direction_10m")
    precipitation_mm = current.get("precipitation")
    cloud_cover_pct = current.get("cloud_cover")
    observed_at = current.get("time")
    tz_name = forecast.get("timezone") or "local"

    # Extract hourly curve for today (since midnight/morning through night) for UI chart
    hourly_today: list[dict[str, Any]] = []
    h_times = hourly.get("time") or []
    h_temps = hourly.get("temperature_2m") or []
    h_hums = hourly.get("relative_humidity_2m") or []
    h_winds = hourly.get("wind_speed_10m") or []
    h_precips = hourly.get("precipitation_probability") or []
    h_codes = hourly.get("weather_code") or []

    today_prefix = str(observed_at or "")[:10]
    current_hour_prefix = str(observed_at or "")[:13]
    for idx, ts in enumerate(h_times):
        ts_str = str(ts or "")
        if today_prefix and not ts_str.startswith(today_prefix):
            continue
        if len(hourly_today) >= 24:
            break
        hour_label = ts_str[11:16] if len(ts_str) >= 16 else ts_str
        hourly_today.append(
            {
                "time": ts_str,
                "label": hour_label,
                "temp_c": h_temps[idx] if idx < len(h_temps) else None,
                "humidity_pct": h_hums[idx] if idx < len(h_hums) else None,
                "wind_speed_kmh": h_winds[idx] if idx < len(h_winds) else None,
                "precip_prob_pct": h_precips[idx] if idx < len(h_precips) else None,
                "condition": _describe_wmo_code(h_codes[idx] if idx < len(h_codes) else None),
                "is_current": bool(current_hour_prefix and ts_str.startswith(current_hour_prefix)),
            }
        )

    daily_outlook: list[dict[str, Any]] = []
    dates = daily.get("time") or []
    t_maxs = daily.get("temperature_2m_max") or []
    t_mins = daily.get("temperature_2m_min") or []
    rain_probs = daily.get("precipitation_probability_max") or []
    daily_codes = daily.get("weather_code") or []
    for idx, day_str in enumerate(dates[:3]):
        daily_outlook.append(
            {
                "date": day_str,
                "condition": _describe_wmo_code(daily_codes[idx] if idx < len(daily_codes) else None),
                "temp_max_c": t_maxs[idx] if idx < len(t_maxs) else None,
                "temp_min_c": t_mins[idx] if idx < len(t_mins) else None,
                "precipitation_probability_pct": rain_probs[idx] if idx < len(rain_probs) else None,
            }
        )

    source_url = (
        f"https://open-meteo.com/en/docs#latitude={lat:.4f}&longitude={lon:.4f}"
    )

    lines = [
        f"Resolved Location: {geo['name']} (lat {lat:.4f}, lon {lon:.4f}, geocoded via {geo['geocoder']})",
        f"Observed Time: {observed_at} ({tz_name})",
        f"Current Condition: {condition}",
        f"Temperature: {temp_c} {current_units.get('temperature_2m', '°C')} (Feels like {feels_like_c} °C)",
        f"Humidity: {humidity_pct}%",
        f"Wind: {wind_kmh} {current_units.get('wind_speed_10m', 'km/h')} (direction {wind_dir_deg}°)",
        f"Cloud Cover: {cloud_cover_pct}%, Precipitation: {precipitation_mm} mm",
    ]
    if daily_outlook:
        lines.append("3-Day Forecast:")
        for d in daily_outlook:
            lines.append(
                f"  - {d['date']}: {d['condition']}, Low {d['temp_min_c']}°C / High {d['temp_max_c']}°C, "
                f"Rain probability {d['precipitation_probability_pct']}%"
            )

    return {
        "requested_location": cleaned_location,
        "resolved_location": geo["name"],
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "geocoder": geo["geocoder"],
        "observed_at": observed_at,
        "timezone": tz_name,
        "condition": condition,
        "temperature_c": temp_c,
        "feels_like_c": feels_like_c,
        "humidity_pct": humidity_pct,
        "wind_speed_kmh": wind_kmh,
        "wind_direction_deg": wind_dir_deg,
        "cloud_cover_pct": cloud_cover_pct,
        "precipitation_mm": precipitation_mm,
        "forecast_3day": daily_outlook,
        "hourly_today": hourly_today,
        "source_url": source_url,
        "summary_text": "\n".join(lines),
    }
