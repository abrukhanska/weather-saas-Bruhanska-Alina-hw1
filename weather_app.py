import datetime as dt
import json
import logging
import time

import requests
import typing_extensions as typing
from flask import Flask, jsonify, request
import google.generativeai as genai

API_TOKEN = ""
WEATHER_API_KEY = ""
GEMINI_API_KEY  = ""

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


class InvalidUsage(Exception):
    status_code = 400

    def __init__(self, message, status_code=None, payload=None):
        Exception.__init__(self)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.payload = payload

    def to_dict(self):
        rv = dict(self.payload or ())
        rv["message"] = self.message
        return rv

@app.errorhandler(InvalidUsage)
def handle_invalid_usage(error):
    log.warning("InvalidUsage [%s]: %s", error.status_code, error.message)
    response = jsonify(error.to_dict())
    response.status_code = error.status_code
    return response

@app.errorhandler(500)
def handle_server_error(error):
    log.error("Unhandled 500: %s", error)
    return jsonify({"message": "Internal server error"}), 500

_WEATHER_ELEMENTS = ",".join([
    "datetime", "tempmax", "tempmin", "temp", "feelslike",
    "humidity", "dew", "precip", "precipprob", "preciptype",
    "snow", "snowdepth", "windspeed", "windgust", "winddir",
    "pressure", "visibility", "cloudcover", "uvindex",
    "sunrise", "sunset", "moonphase", "conditions", "description",
    "severerisk",
])


def _safe_round(value, ndigits: int = 1):
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return 0

def _hour_snapshot(hours: list, idx: int) -> dict:
    if idx < len(hours):
        h = hours[idx]
        return {
            "time":            h.get("datetime", f"{idx:02d}:00:00"),
            "temp_c":          _safe_round(h.get("temp")),
            "feels_like_c":    _safe_round(h.get("feelslike")),
            "humidity_pct":    _safe_round(h.get("humidity")),
            "precip_prob_pct": _safe_round(h.get("precipprob")),
            "wind_kph":        _safe_round(h.get("windspeed")),
            "wind_gust_kph":   _safe_round(h.get("windgust")),
            "conditions":      h.get("conditions", ""),
        }
    return {}


def get_detailed_weather(location: str, date: str) -> dict:
    url = (
        "https://weather.visualcrossing.com/VisualCrossingWebServices"
        f"/rest/services/timeline/{location}/{date}"
    )
    params = {
        "key":         WEATHER_API_KEY,
        "unitGroup":   "metric",
        "include":     "days,hours",
        "contentType": "json",
        "elements":    _WEATHER_ELEMENTS,
    }

    log.info("Fetching weather | location=%s  date=%s", location, date)

    try:
        resp = requests.get(url, params=params, timeout=12)
    except requests.exceptions.Timeout:
        raise InvalidUsage("Weather API timed out. Try again.", status_code=504)
    except requests.exceptions.ConnectionError:
        raise InvalidUsage("Cannot reach Weather API.", status_code=503)

    if resp.status_code == 400:
        raise InvalidUsage(f"Invalid location or date: '{location}' / '{date}'", status_code=400)
    if resp.status_code == 401:
        raise InvalidUsage("Weather API key is invalid.", status_code=500)
    if resp.status_code != 200:
        raise InvalidUsage(f"Weather API error {resp.status_code}.", status_code=502)

    data = resp.json()

    if not data.get("days"):
        raise InvalidUsage(f"No weather data for '{location}' on '{date}'.", status_code=404)

    day   = data["days"][0]
    hours = day.get("hours", [])

    log.info("Weather OK | %.1f°C  %s", _safe_round(day.get("temp")), day.get("conditions", ""))

    wind_kph  = _safe_round(day.get("windspeed"))
    wind_gust = _safe_round(day.get("windgust"))
    precip    = _safe_round(day.get("precipprob"))
    uv        = day.get("uvindex") or 0
    severe    = day.get("severerisk") or 0

    risks = []
    if wind_gust >= 50:
        risks.append("STRONG GUSTS — dangerous for UAV flight")
    elif wind_kph >= 30:
        risks.append("HIGH WIND — outdoor activities affected")
    if precip >= 70:
        risks.append("HIGH RAIN PROBABILITY")
    if uv >= 8:
        risks.append("HIGH UV — sunscreen required")
    if severe >= 30:
        risks.append("SEVERE WEATHER RISK")

    return {
        "temp_c":      _safe_round(day.get("temp")),
        "wind_kph":    wind_kph,
        "pressure_mb": _safe_round(day.get("pressure")),
        "humidity":    _safe_round(day.get("humidity")),

        "temp_max_c":         _safe_round(day.get("tempmax")),
        "temp_min_c":         _safe_round(day.get("tempmin")),
        "feels_like_c":       _safe_round(day.get("feelslike")),
        "dew_point_c":        _safe_round(day.get("dew")),
        "wind_gust_kph":      wind_gust,
        "wind_direction_deg": _safe_round(day.get("winddir"), 0),
        "precip_mm":          _safe_round(day.get("precip")),
        "precip_prob_pct":    precip,
        "precip_type":        day.get("preciptype") or [],
        "snow_cm":            _safe_round(day.get("snow")),
        "snow_depth_cm":      _safe_round(day.get("snowdepth")),
        "visibility_km":      _safe_round(day.get("visibility")),
        "cloud_cover_pct":    _safe_round(day.get("cloudcover")),
        "uv_index":           int(uv),
        "severe_risk_pct":    int(severe),
        "moon_phase":         _safe_round(day.get("moonphase"), 2),
        "sunrise":            day.get("sunrise", ""),
        "sunset":             day.get("sunset", ""),
        "conditions":         day.get("conditions", ""),
        "description":        day.get("description", ""),
        "hourly_snapshots": {
            "night_00:00":     _hour_snapshot(hours, 0),
            "morning_07:00":   _hour_snapshot(hours, 7),
            "noon_12:00":      _hour_snapshot(hours, 12),
            "afternoon_15:00": _hour_snapshot(hours, 15),
            "evening_20:00":   _hour_snapshot(hours, 20),
        },
        "risk_alerts": risks or ["No significant weather risks"],
    }

class DayArchitect(typing.TypedDict):
    morning_prep:      str
    commute_logistics: str
    body_and_activity: str
    mind_and_vibe:     str
    fun_fact:          str


genai.configure(api_key=GEMINI_API_KEY)

GEMINI_MODEL = genai.GenerativeModel(
    model_name="gemini-2.5-flash",
    generation_config=genai.types.GenerationConfig(
        temperature=0.4,
        response_mime_type="application/json",
        response_schema=DayArchitect,
    ),
)

_AI_FALLBACK: DayArchitect = {
    "morning_prep":      "AI assistant temporarily unavailable.",
    "commute_logistics": "AI assistant temporarily unavailable.",
    "body_and_activity": "AI assistant temporarily unavailable.",
    "mind_and_vibe":     "AI assistant temporarily unavailable.",
    "fun_fact":          "AI assistant temporarily unavailable.",
}

def _build_prompt(location: str, date: str, w: dict) -> str:
    s = w["hourly_snapshots"]

    def fmt(snap: dict) -> str:
        if not snap:
            return "no data"
        return (
            f"{snap['temp_c']}°C, feels {snap['feels_like_c']}°C, "
            f"wind {snap['wind_kph']} km/h (gusts {snap['wind_gust_kph']} km/h), "
            f"rain prob {snap['precip_prob_pct']}%, {snap['conditions']}"
        )

    morning_temp   = s["morning_07:00"].get("temp_c", w["temp_c"])
    afternoon_temp = s["afternoon_15:00"].get("temp_c", w["temp_max_c"])
    temp_delta     = round(afternoon_temp - morning_temp, 1)
    evening_rain   = s["evening_20:00"].get("precip_prob_pct", 0)

    return f"""
You are a world-class personal assistant. Your role: "Architect of the Perfect Day".
Analyze the weather for {location} on {date} and build a practical daily guide.

═══ WEATHER DATA ═══
Overall:      {w['temp_c']}°C (max {w['temp_max_c']}°C / min {w['temp_min_c']}°C), feels like {w['feels_like_c']}°C
Sky:          {w['conditions']} — {w['description']}
Wind:         {w['wind_kph']} km/h, gusts {w['wind_gust_kph']} km/h
Humidity:     {w['humidity']}% | Dew point: {w['dew_point_c']}°C
Rain prob:    {w['precip_prob_pct']}% | Precip: {w['precip_mm']} mm
UV Index:     {w['uv_index']} | Visibility: {w['visibility_km']} km
Pressure:     {w['pressure_mb']} mb | Cloud cover: {w['cloud_cover_pct']}%
Severe risk:  {w['severe_risk_pct']}%
Sunrise:      {w['sunrise']} | Sunset: {w['sunset']}
Moon phase:   {w['moon_phase']} (0=new moon, 0.5=full moon)
Active alerts:{" | ".join(w['risk_alerts'])}

Hourly (key moments):
  00:00 → {fmt(s['night_00:00'])}
  07:00 → {fmt(s['morning_07:00'])}   ← morning rush
  12:00 → {fmt(s['noon_12:00'])}
  15:00 → {fmt(s['afternoon_15:00'])}
  20:00 → {fmt(s['evening_20:00'])}   ← evening rush

Pre-calculated for you:
  Temperature delta (07:00 → 15:00): {temp_delta:+.1f}°C
  Evening rain probability (20:00):  {evening_rain}%

═══ YOUR 5 FIELDS — STRICT RULES ═══
Max 2-3 sentences per field. No filler. No repetition of numbers. Be sharp and practical.

1. "morning_prep" — Answer: "What do I wear and what do I pack?"
   RULES:
   - If temp delta > 7°C → name EXACT garments for layering (e.g., "zip-up hoodie over a t-shirt so you can strip off by noon").
   - If temp delta ≤ 7°C → single outfit recommendation.
   - If evening rain prob > 40% → add: "Pack a compact umbrella — rain likely after [sunset time]."
   - If UV index ≥ 6 → mention SPF.
   - Never say "consider wearing". Be direct: "Wear X."

2. "commute_logistics" — Answer: "How do I get to work safely and on time?"
   RULES:
   - Focus on 07:00 (morning rush) and 20:00 (evening rush) hourly snapshots.
   - If rain prob > 50% at 07:00 → warn: "Expect traffic delays — leave 15 min earlier or take the metro."
   - If wind < 15 km/h AND temp 10–22°C → recommend walking or cycling.
   - If visibility < 5 km → warn about driving hazards.
   - Be specific to {location} culture (metro in Kyiv/London, driving culture in Dubai, etc.).

3. "body_and_activity" — Answer: "When is the best moment to move my body today?"
   RULES:
   - Scan all hourly snapshots. Find the window where: temp 10–20°C AND humidity < 70% AND wind < 20 km/h.
   - If such a window exists → state the EXACT hours (e.g., "07:00–09:00 is your golden window").
   - If humidity > 80% AND temp > 25°C → state "High heat stress risk for running." Suggest pool or indoor yoga instead.
   - If conditions are good all day → say so briefly and pick the most pleasant hour.

4. "mind_and_vibe" — Answer: "What will feed my soul today?"
   RULES:
   - If pressure < 1005 mb OR cloud_cover > 70% → suggest energizing food/drink (espresso, spicy food) to fight low-pressure drowsiness.
   - If sunny AND temp > 18°C → suggest something cold and refreshing on a terrace.
   - MUST be a specific local recommendation for {location}
     (borscht for Kyiv cold rain, fish & chips and tea for London drizzle,
      karak chai for Dubai heat, matcha latte for Tokyo overcast, etc.).
   - 1–2 sentences only.

5. "fun_fact" — Answer: "What's one thing that will make me look at today's sky differently?"
   RULES:
   - Pick the most unusual number from the data (dew point, moon phase, UV, pressure, severe risk).
   - Explain the meteorological phenomenon behind it in plain language.
   - End with something that makes the user say "wow" or smile.
   - 1 sentence only.
"""


def get_ai_lifestyle_brief(location: str, date: str, weather: dict) -> dict:
    prompt = _build_prompt(location, date, weather)
    last_error = None

    for attempt in range(1, 4):  # максимум 3 спроби
        try:
            log.info("Gemini request | attempt=%d", attempt)
            response = GEMINI_MODEL.generate_content(prompt)
            brief = json.loads(response.text)
            log.info("Gemini OK | keys=%s", list(brief.keys()))
            return brief

        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}"
            log.warning("Gemini attempt %d — bad JSON: %s", attempt, e)
            time.sleep(1)

        except Exception as e:
            last_error = str(e)
            log.warning("Gemini attempt %d — error: %s", attempt, e)
            if attempt < 3:
                time.sleep(2 ** attempt)  # 2s → 4s

    log.error("Gemini failed after 3 attempts. Last: %s", last_error)
    return dict(_AI_FALLBACK)

@app.route("/")
def home_page():
    return jsonify({"status": "online", "service": "Weather & Lifestyle AI SaaS"})

@app.route(
    "/content/api/v1/integration/generate",
    methods=["POST"],
)
def weather_endpoint():
    start_dt = dt.datetime.now(dt.timezone.utc)
    log.info("=== NEW REQUEST === from %s", request.remote_addr)

    json_data = request.get_json(silent=True)

    if not json_data:
        raise InvalidUsage("JSON body is required", status_code=400)

    if json_data.get("token") is None:
        raise InvalidUsage("token is required", status_code=400)

    token = json_data.get("token")

    if token != API_TOKEN:
        raise InvalidUsage("wrong API token", status_code=403)

    requester_name = (json_data.get("requester_name") or "").strip()
    location       = (json_data.get("location") or "").strip()
    req_date       = (json_data.get("date") or "").strip()

    if not requester_name:
        raise InvalidUsage("requester_name is required", status_code=400)
    if not location:
        raise InvalidUsage("location is required", status_code=400)
    if not req_date:
        raise InvalidUsage("date is required", status_code=400)

    try:
        parsed_date = dt.datetime.strptime(req_date, "%Y-%m-%d").date()
    except ValueError:
        raise InvalidUsage(
            f"Invalid date format: '{req_date}'. Use YYYY-MM-DD (e.g. 2026-02-01)",
            status_code=400,
        )

    min_date = dt.date(1970, 1, 1)
    max_date = dt.date.today() + dt.timedelta(days=15)
    if not (min_date <= parsed_date <= max_date):
        raise InvalidUsage(
            f"Date '{req_date}' is out of supported range "
            f"({min_date.isoformat()} — {max_date.isoformat()}).",
            status_code=400,
        )

    log.info("Params | requester=%s  location=%s  date=%s", requester_name, location, req_date)

    weather_info = get_detailed_weather(location, req_date)

    ai_brief = get_ai_lifestyle_brief(location, req_date, weather_info)

    end_dt = dt.datetime.now(dt.timezone.utc)

    result = {
        "requester_name":          requester_name,
        "timestamp":               end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "location":                location,
        "date":                    req_date,
        "weather":                 weather_info,
        "ai_lifestyle_brief":      ai_brief,
        "event_start_datetime":    start_dt.isoformat(),
        "event_finished_datetime": end_dt.isoformat(),
        "event_duration":          str(end_dt - start_dt),
    }

    log.info("Response ready | duration=%s", result["event_duration"])
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)