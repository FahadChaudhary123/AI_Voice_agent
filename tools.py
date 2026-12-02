"""Live-information tools Gemini can call.

get_weather uses Open-Meteo (https://open-meteo.com): free, no API key, so it
works on the Gemini free tier, where Google Search grounding may be unavailable.
Only the city name the user asked about is sent.
"""
import json
import time
import urllib.parse
import urllib.request

from google.genai import types

TIMEOUT = 8
_geo_cache: dict[str, dict] = {}

# WMO weather codes -> words (https://open-meteo.com/en/docs)
WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
       51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
       71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers",
       81: "showers", 82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
       95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


def _get(url: str, params: dict) -> dict:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "voice-ai-agent/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.load(resp)


def _geocode(city: str) -> dict | None:
    key = city.strip().lower()
    if key not in _geo_cache:
        data = _get("https://geocoding-api.open-meteo.com/v1/search", {"name": city, "count": 1, "language": "en"})
        if not data.get("results"):
            return None
        _geo_cache[key] = data["results"][0]
    return _geo_cache[key]


def get_weather(city: str) -> dict:
    place = _geocode(city)
    if not place:
        return {"error": f"Couldn't find a place called {city!r}."}
    data = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto", "forecast_days": 2,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
    })
    cur, day = data["current"], data["daily"]
    return {
        "place": f"{place['name']}, {place.get('country', '')}".strip(", "),
        "local_time": cur["time"],
        "now": {"temperature_c": cur["temperature_2m"], "feels_like_c": cur["apparent_temperature"],
                "conditions": WMO.get(cur["weather_code"], "unknown"),
                "humidity_percent": cur["relative_humidity_2m"], "wind_kmh": cur["wind_speed_10m"]},
        "today": {"max_c": day["temperature_2m_max"][0], "min_c": day["temperature_2m_min"][0],
                  "rain_chance_percent": day["precipitation_probability_max"][0],
                  "conditions": WMO.get(day["weather_code"][0], "unknown")},
        "tomorrow": {"max_c": day["temperature_2m_max"][1], "min_c": day["temperature_2m_min"][1],
                     "rain_chance_percent": day["precipitation_probability_max"][1],
                     "conditions": WMO.get(day["weather_code"][1], "unknown")},
    }


FUNCTIONS = {"get_weather": get_weather}

DECLARATIONS = [
    types.FunctionDeclaration(
        name="get_weather",
        description="Current weather plus today's and tomorrow's forecast for a city or place. "
                    "Use it for any question about weather, temperature, rain or what to wear.",
        parameters=types.Schema(type="OBJECT", required=["city"], properties={
            "city": types.Schema(type="STRING", description="City name in English, e.g. 'Lahore'"),
        }),
    ),
]


def run(name: str, args: dict) -> dict:
    """Execute a tool call from Gemini; errors are returned to the model, not raised."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**args)
    except Exception as e:
        return {"error": f"{name} failed: {e}"}


def now_text() -> str:
    """Current local date/time for the system prompt."""
    t = time.localtime()
    offset = -(time.altzone if t.tm_isdst > 0 else time.timezone) / 3600
    return time.strftime("%A, %d %B %Y, %I:%M %p", t) + f" (UTC{offset:+g})"
