"""
NYC TLC Trip Duration — MCP Server
====================================
A standalone MCP (Model Context Protocol) server that loads the trained
Random Forest trip-duration model and exposes it as a set of *external*
tools, callable by any MCP client over HTTP/SSE.

This is deliberately self-contained: it does not import agentic_nyc_tlc.py.
That script shows the "internal tool" pattern — Python functions decorated
with @tool and bound directly into a LangGraph graph, running in the same
process as the agent. This script shows the opposite pattern — the model
lives behind a protocol boundary, in its own independent process, with its
own lifecycle, knowing nothing about LangChain, LangGraph, or whichever
agent ends up calling it. Any MCP-speaking client (this repo's
mcp_trip_client.py, Claude Desktop, another framework entirely) can
discover and call these tools without sharing a Python import graph with
the server.

  Internal tool (agentic_nyc_tlc.py):
      LangGraph agent  ──in-process call──▶  @tool function  ──▶  model.predict()

  External tool (this file):
      MCP client (any)  ──HTTP/SSE──▶  this server (own process, own port)  ──▶  model.predict()

Start the server first (Terminal 1):
    python mcp_trip_server.py            # listens on http://localhost:8000/sse
    python mcp_trip_server.py --port 9000

Then connect the agent (Terminal 2):
    python mcp_trip_client.py
    python mcp_trip_client.py --server-url http://localhost:8000/sse

Requires:
    pip install mcp uvicorn joblib numpy pandas geopy
"""

from __future__ import annotations

import argparse
import functools
import math
from datetime import datetime
from itertools import permutations
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from mcp.server.fastmcp import FastMCP

try:
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderTimedOut
    _GEOPY_OK = True
except ImportError:
    _GEOPY_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

_BASE_DIR    = Path(__file__).parent
_MODEL_PATH  = _BASE_DIR / "models" / "engineered" / "random_forest.pkl"
_SCALER_PATH = _BASE_DIR / "models" / "engineered" / "scaler.pkl"

# Feature columns — must match X_train_eng.columns from pipeline.py exactly.
_FEATURE_COLS = [
    "passenger_count", "trip_distance", "PULocationID", "DOLocationID",
    "pickup_hour", "day_of_week", "is_weekend", "is_rush_hour",
    "time_of_day_bucket", "distance_x_time_of_day",
    "distance_x_rush_hour", "pickup_hour_sin", "pickup_hour_cos",
]

# The model was trained on NYC zone IDs 1–265; we fix dummy values for arbitrary
# addresses so that distance / time-of-day features still drive the prediction.
_DUMMY_PU = 161   # Midtown Center
_DUMMY_DO = 236   # Upper East Side N

# January 2024 NYC TLC training-set statistics — used when scaler is unavailable.
_SCALE_MEANS = {"trip_distance": 3.20, "passenger_count": 1.35}
_SCALE_STDS  = {"trip_distance": 3.80, "passenger_count": 0.92}

_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday",
              "Friday", "Saturday", "Sunday"]


# ══════════════════════════════════════════════════════════════════════════════
# Model & scaler (loaded once, cached for the entire process)
# ══════════════════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=1)
def _get_model():
    if not _MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {_MODEL_PATH}.\n"
            "Run pipeline.py first to train and save the model."
        )
    return joblib.load(_MODEL_PATH)


@functools.lru_cache(maxsize=1)
def _get_scaler():
    if not _SCALER_PATH.exists():
        return None
    obj = joblib.load(_SCALER_PATH)
    # Support both a bare scaler and a dict wrapper {"scaler": <scaler>}
    if isinstance(obj, dict):
        for key in ("scaler", "fitted_scaler", "standard_scaler"):
            if key in obj and hasattr(obj[key], "transform"):
                return obj[key]
    return obj if hasattr(obj, "transform") else None


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers
# ══════════════════════════════════════════════════════════════════════════════

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@functools.lru_cache(maxsize=256)
def _geocode(address: str) -> Optional[tuple]:
    """Geocode an address string → (lat, lon, display_name) or None."""
    if not _GEOPY_OK:
        return None
    try:
        geo = Nominatim(user_agent="dsma_mcp_tlc_v1", timeout=10)
        loc = geo.geocode(address)
        if loc:
            return loc.latitude, loc.longitude, loc.address
    except (GeocoderTimedOut, Exception):
        pass
    return None


def _build_features(dist_km: float, passengers: int, hour: int, dow: int) -> pd.DataFrame:
    """Replicate src/features.py for a single row: raw inputs → model-ready DataFrame."""
    dist_mi      = dist_km * 0.621371
    is_weekend   = int(dow >= 5)
    is_rush      = int(7 <= hour <= 9 or 16 <= hour <= 19)
    is_overnight = hour < 6
    tod          = 0 if is_overnight else (2 if is_rush else 1)

    cycle  = 2 * math.pi * hour / 24
    hr_sin = math.sin(cycle)
    hr_cos = math.cos(cycle)

    fitted_scaler = _get_scaler()
    if fitted_scaler is not None:
        try:
            sc      = fitted_scaler.transform([[dist_mi, passengers]])
            dist_sc = float(sc[0, 0])
            pax_sc  = float(sc[0, 1])
        except Exception:
            fitted_scaler = None

    if fitted_scaler is None:
        dist_sc = (dist_mi    - _SCALE_MEANS["trip_distance"])   / _SCALE_STDS["trip_distance"]
        pax_sc  = (passengers - _SCALE_MEANS["passenger_count"]) / _SCALE_STDS["passenger_count"]

    row = {
        "passenger_count":        pax_sc,
        "trip_distance":          dist_sc,
        "PULocationID":           _DUMMY_PU,
        "DOLocationID":           _DUMMY_DO,
        "pickup_hour":            hour,
        "day_of_week":            dow,
        "is_weekend":             is_weekend,
        "is_rush_hour":           is_rush,
        "time_of_day_bucket":     tod,
        "distance_x_time_of_day": round(dist_mi * tod,   6),
        "distance_x_rush_hour":   round(dist_mi * is_rush, 6),
        "pickup_hour_sin":        round(hr_sin, 6),
        "pickup_hour_cos":        round(hr_cos, 6),
    }
    return pd.DataFrame([row])[_FEATURE_COLS]


def _run_model(
    pu_lat: float, pu_lon: float,
    do_lat: float, do_lon: float,
    hour: int, dow: int,
    passengers: int = 1,
) -> float:
    """Full inference pipeline: coordinates → features → model.predict() → minutes."""
    dist_km  = _haversine_km(pu_lat, pu_lon, do_lat, do_lon)
    features = _build_features(dist_km, passengers, hour, dow)
    return float(max(0.5, _get_model().predict(features)[0]))


# ══════════════════════════════════════════════════════════════════════════════
# MCP server & tools
# ══════════════════════════════════════════════════════════════════════════════

mcp = FastMCP(
    "nyc-tlc-trip-duration",
    instructions=(
        "Serves a Random Forest model trained on January 2024 NYC TLC taxi "
        "data. Use get_current_datetime first for time-sensitive questions, "
        "then predict_trip_duration / sweep_departure_times / "
        "optimize_itinerary as needed."
    ),
)


@mcp.tool()
def get_current_datetime() -> dict:
    """
    Return the current date, hour (0-23), and day of week (0=Monday, 6=Sunday).
    Always call this first for time-sensitive queries.
    """
    now = datetime.now()
    return {
        "datetime_str": now.strftime("%A %d %B %Y, %H:%M"),
        "hour":         now.hour,
        "minute":       now.minute,
        "day_of_week":  now.weekday(),
        "day_name":     _DAY_NAMES[now.weekday()],
        "is_weekend":   now.weekday() >= 5,
    }


@mcp.tool()
def predict_trip_duration(
    pickup_address: str,
    dropoff_address: str,
    hour: int = -1,
    day_of_week: int = -1,
    passengers: int = 1,
) -> dict:
    """
    Predict NYC taxi trip duration between two plain-text locations.

    Args:
        pickup_address:  Plain-text pickup location (e.g. "JFK Airport, New York").
        dropoff_address: Plain-text dropoff location (e.g. "30 Rockefeller Plaza, NYC").
        hour:            Pickup hour 0-23. Pass -1 to use the current hour.
        day_of_week:     0=Monday … 6=Sunday. Pass -1 to use today.
        passengers:      Number of passengers 1-6 (default 1).

    Returns:
        duration_minutes, distance_km, is_rush_hour, time_of_day, day_name, and a
        human-readable summary string. Returns an "error" key on geocoding failure.
    """
    now = datetime.now()
    h   = hour        if hour        != -1 else now.hour
    dow = day_of_week if day_of_week != -1 else now.weekday()

    pu = _geocode(pickup_address)
    if pu is None:
        return {"error": f"Could not geocode '{pickup_address}'. Try a more specific address."}
    do_ = _geocode(dropoff_address)
    if do_ is None:
        return {"error": f"Could not geocode '{dropoff_address}'. Try a more specific address."}

    pu_lat, pu_lon, pu_name = pu
    do_lat, do_lon, do_name = do_
    dist_km  = _haversine_km(pu_lat, pu_lon, do_lat, do_lon)
    duration = _run_model(pu_lat, pu_lon, do_lat, do_lon, h, dow, passengers)
    is_rush  = 7 <= h <= 9 or 16 <= h <= 19
    tod      = "Overnight" if h < 6 else ("Rush Hour" if is_rush else "Off-Peak")

    return {
        "duration_minutes":  round(duration, 1),
        "distance_km":       round(dist_km, 2),
        "is_rush_hour":      is_rush,
        "time_of_day":       tod,
        "hour":              h,
        "day_name":          _DAY_NAMES[dow],
        "pickup_resolved":   pu_name[:80],
        "dropoff_resolved":  do_name[:80],
        "summary": (
            f"{round(duration, 1)} min | {round(dist_km, 2)} km straight-line | "
            f"{_DAY_NAMES[dow]} {h:02d}:00 | {tod}"
        ),
    }


@mcp.tool()
def sweep_departure_times(
    pickup_address: str,
    dropoff_address: str,
    day_of_week: int = 0,
) -> str:
    """
    Run the model for every hour of the day to find the optimal departure window.

    Args:
        pickup_address:  Plain-text pickup location.
        dropoff_address: Plain-text dropoff location.
        day_of_week:     0=Monday … 6=Sunday (default 0 = Monday).

    Returns:
        A formatted 24-row table showing predicted duration per hour, with the
        best and worst windows highlighted and a potential time-saving summary.
    """
    pu = _geocode(pickup_address)
    if pu is None:
        return f"Error: Could not geocode '{pickup_address}'."
    do_ = _geocode(dropoff_address)
    if do_ is None:
        return f"Error: Could not geocode '{dropoff_address}'."

    pu_lat, pu_lon, _ = pu
    do_lat, do_lon, _ = do_

    rows = []
    for h in range(24):
        mins    = _run_model(pu_lat, pu_lon, do_lat, do_lon, h, day_of_week)
        is_rush = 7 <= h <= 9 or 16 <= h <= 19
        tod     = "Overnight" if h < 6 else ("Rush Hour" if is_rush else "Off-Peak")
        rows.append({"hour": h, "minutes": mins, "tod": tod, "rush": is_rush})

    best  = min(rows, key=lambda r: r["minutes"])
    worst = max(rows, key=lambda r: r["minutes"])

    pu_short = pickup_address.split(",")[0]
    do_short = dropoff_address.split(",")[0]

    lines = [
        f"Departure Time Sweep: {pu_short} → {do_short}",
        f"Day: {_DAY_NAMES[day_of_week]}",
        "=" * 60,
        f"{'Hour':<7}  {'Duration':>10}   {'Time of Day':<15} {'Rush?'}",
        "-" * 60,
    ]
    for r in rows:
        tag = " ← best" if r["hour"] == best["hour"] else (
              " ← worst" if r["hour"] == worst["hour"] else "")
        lines.append(
            f"{r['hour']:02d}:00    {r['minutes']:>8.1f} min   "
            f"{r['tod']:<15} {'YES' if r['rush'] else 'no':<5}{tag}"
        )
    lines += [
        "-" * 60,
        f"Best window:      {best['hour']:02d}:00  ({best['minutes']:.1f} min)",
        f"Worst window:     {worst['hour']:02d}:00  ({worst['minutes']:.1f} min)",
        f"Potential saving: {worst['minutes'] - best['minutes']:.1f} min by choosing optimally",
    ]
    return "\n".join(lines)


@mcp.tool()
def optimize_itinerary(
    start_address: str,
    waypoints: List[str],
    hour: int = -1,
    day_of_week: int = -1,
) -> str:
    """
    Find the stop ordering that minimises total taxi travel time from a start location.

    Args:
        start_address: Where the journey begins.
        waypoints:     List of 2-4 destination addresses (order does not matter).
        hour:          Departure hour 0-23. Pass -1 for the current hour.
        day_of_week:   0=Monday … 6=Sunday. Pass -1 for today.

    Returns:
        All orderings ranked by total travel time, with per-segment breakdown
        and a summary of how much time the best ordering saves.
    """
    if len(waypoints) < 2:
        return "Error: Need at least 2 waypoints for optimisation."
    if len(waypoints) > 4:
        return "Error: Too many waypoints (max 4 — otherwise the permutation table becomes unwieldy)."

    now = datetime.now()
    h   = hour        if hour        != -1 else now.hour
    dow = day_of_week if day_of_week != -1 else now.weekday()

    all_places = [start_address] + list(waypoints)
    coords: dict = {}
    for addr in all_places:
        geo = _geocode(addr)
        if geo is None:
            return f"Error: Could not geocode '{addr}'. Use a more specific address."
        coords[addr] = geo  # (lat, lon, display_name)

    def short(addr: str) -> str:
        return addr.split(",")[0].strip()[:28]

    results = []
    for perm in permutations(waypoints):
        route      = [start_address] + list(perm)
        total_mins = 0.0
        segs: list = []
        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            lat1, lon1, _ = coords[a]
            lat2, lon2, _ = coords[b]
            seg = _run_model(lat1, lon1, lat2, lon2, h, dow)
            total_mins += seg
            segs.append((a, b, seg))
        results.append((list(perm), total_mins, segs))

    results.sort(key=lambda x: x[1])

    lines = [
        f"Itinerary Optimizer — departing {_DAY_NAMES[dow]} at {h:02d}:00",
        f"Start:  {short(start_address)}",
        f"Stops:  {' • '.join(short(w) for w in waypoints)}",
        "=" * 64,
    ]
    for rank, (perm, total, segs) in enumerate(results, 1):
        badge = "  ← BEST ROUTE" if rank == 1 else (f"  (rank #{rank})" if rank <= 3 else "")
        route_str = " → ".join([short(start_address)] + [short(p) for p in perm])
        lines.append(f"\n{rank}.  {route_str}{badge}")
        lines.append(f"    Total: {total:.1f} min")
        for a, b, mins in segs:
            lines.append(f"      {short(a):<28} → {short(b):<28} {mins:>5.1f} min")

    time_saved = results[-1][1] - results[0][1]
    lines.append(
        f"\nBest ordering saves {time_saved:.1f} min vs. the worst ordering."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NYC TLC Trip Duration MCP Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    args = parser.parse_args()

    mcp.settings.host = args.host
    mcp.settings.port = args.port

    _get_model()   # warm the model cache before accepting any tool calls
    print(f"MCP server listening on http://{args.host}:{args.port}/sse", flush=True)
    mcp.run(transport="sse")
