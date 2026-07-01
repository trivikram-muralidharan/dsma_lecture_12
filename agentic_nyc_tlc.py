"""
NYC TLC Agentic Trip Duration System
======================================
Demonstrates how a trained ML model (Random Forest for taxi trip-duration prediction)
can be exposed as a *tool* inside a LangGraph agent, enabling natural-language
interactions that go far beyond what the raw model or the Streamlit app supports.

Architecture
────────────
  User query (CLI)
       │
       ▼
  ┌──────────────┐   tool_calls present   ┌──────────────┐
  │  agent node  │ ─────────────────────▶ │  tools node  │
  │    (LLM)     │ ◀───────────────────── │  (executor)  │
  └──────┬───────┘   results appended     └──────────────┘
         │  no tool_calls left
         ▼
       [END]  →  final answer printed to user

State  (TripAgentState):
  messages: Annotated[List[BaseMessage], operator.add]
    Grows as:  SystemMessage
               + HumanMessage(user query)
               + AIMessage(tool_calls=[…])      ← agent decides what to call
               + ToolMessage(result)  × N       ← executor runs the calls
               + AIMessage(final answer)        ← agent synthesises and responds

Tools (four abstraction levels, all wrapping the same .pkl):
  ┌──────────────────────────────┬────────────────────────────────────────────┐
  │ get_current_datetime()       │ Returns current hour / day — call first    │
  │                              │ for any time-sensitive query               │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ predict_trip_duration(…)     │ Single geocode → feature vector → model    │
  │                              │ .predict() → duration in minutes           │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ sweep_departure_times(…)     │ Calls the model 24× (one per hour),        │
  │                              │ returns a ranked table of departure windows │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ optimize_itinerary(…)        │ Tries all N! orderings of waypoints,       │
  │                              │ returns the fastest route with per-segment │
  │                              │ breakdown                                  │
  └──────────────────────────────┴────────────────────────────────────────────┘

Usage
─────
  python agentic_nyc_tlc.py                       # uses Anthropic Claude
  python agentic_nyc_tlc.py --provider openai     # uses OpenAI GPT-4o
  python agentic_nyc_tlc.py --model gpt-4o-mini   # override model ID


  API keys (set as env vars before running):
    Anthropic: ANTHROPIC_API_KEY=sk-ant-…
    OpenAI:    OPENAI_API_KEY=sk-…
"""

from __future__ import annotations

import argparse
import functools
import math
import operator
import os
import sys
from datetime import datetime
from itertools import permutations
from pathlib import Path
from typing import Annotated, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

# ── Optional LLM provider packages ───────────────────────────────────────────
try:
    from langchain_anthropic import ChatAnthropic
    _ANTHROPIC_OK = True
except ImportError:
    _ANTHROPIC_OK = False

try:
    from langchain_openai import ChatOpenAI
    _OPENAI_OK = True
except ImportError:
    _OPENAI_OK = False

# ── Geocoding ─────────────────────────────────────────────────────────────────
try:
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderTimedOut
    _GEOPY_OK = True
except ImportError:
    _GEOPY_OK = False

# Enable ANSI colour codes in Windows Terminal / PowerShell
if sys.platform == "win32":
    os.system("")
_COLORS = sys.stdout.isatty()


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
_DUMMY_PU    = 161   # Midtown Center
_DUMMY_DO    = 236   # Upper East Side N

# January 2024 NYC TLC training-set statistics — used when scaler is unavailable.
_SCALE_MEANS = {"trip_distance": 3.20, "passenger_count": 1.35}
_SCALE_STDS  = {"trip_distance": 3.80, "passenger_count": 0.92}

_DAY_NAMES   = ["Monday", "Tuesday", "Wednesday", "Thursday",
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
        geo = Nominatim(user_agent="dsma_agentic_tlc_v1", timeout=10)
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
# Tools  (decorated with @tool so LangGraph can bind them to the LLM)
# ══════════════════════════════════════════════════════════════════════════════

@tool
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


@tool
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
        human-readable summary string.  Returns an "error" key on geocoding failure.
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


@tool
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


@tool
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


_TOOLS = [get_current_datetime, predict_trip_duration, sweep_departure_times, optimize_itinerary]


# ══════════════════════════════════════════════════════════════════════════════
# LLM factory (provider-agnostic)
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """\
You are an NYC taxi trip planning assistant powered by a Random Forest model
trained on January 2024 NYC TLC (Taxi & Limousine Commission) data.

TOOLS AVAILABLE:
  get_current_datetime()               — call first for any time-sensitive query
  predict_trip_duration(pu, do, ...)   — single trip prediction
  sweep_departure_times(pu, do, day)   — ranked hourly table for a route
  optimize_itinerary(start, stops, ...)— best stop ordering by total travel time

GUIDANCE:
• "Will I make it in time?" — call get_current_datetime, then predict_trip_duration,
  then compare the predicted arrival against the deadline. Give a clear yes/no verdict.
• "When should I leave?" — use sweep_departure_times.
• Multiple destinations — use optimize_itinerary.
• Always interpret the number: go beyond the raw minutes — give actionable advice.
• Note when reliability may be lower: the model was trained on January 2024 data;
  summer heat, holidays, severe weather, or post-2024 patterns may differ.

MODEL LIMITATIONS:
  • Haversine (straight-line) distance — not actual road distance.
  • Pickup/dropoff zone IDs are fixed dummies (central Manhattan).
  • Best for NYC; global addresses are rough extrapolations only.
"""


def _create_llm(provider: str, model: Optional[str]):
    if provider == "anthropic":
        if not _ANTHROPIC_OK:
            raise ImportError(
                "Anthropic package not found. Run: pip install langchain-anthropic"
            )
        return ChatAnthropic(model=model or "claude-sonnet-4-6", temperature=0)
    if provider == "openai":
        if not _OPENAI_OK:
            raise ImportError(
                "OpenAI package not found. Run: pip install langchain-openai"
            )
        return ChatOpenAI(model=model or "gpt-4o", temperature=0)
    raise ValueError(f"Unknown provider '{provider}'. Choose 'anthropic' or 'openai'.")


# ══════════════════════════════════════════════════════════════════════════════
# LangGraph state, nodes, and conditional edge
# ══════════════════════════════════════════════════════════════════════════════

class TripAgentState(TypedDict):
    """
    The single shared state object that flows through every node in the graph.
    operator.add means each node *appends* its new messages rather than replacing them,
    so the full conversation history accumulates automatically.
    """
    messages: Annotated[List[BaseMessage], operator.add]


def _make_agent_node(llm_with_tools):
    """Return a node function that calls the LLM and appends its response."""
    def agent_node(state: TripAgentState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    return agent_node


def _route_after_agent(state: TripAgentState) -> Literal["tools", "__end__"]:
    """
    Conditional edge out of the agent node.
    If the LLM produced tool_calls → execute them.
    If it produced a plain text answer → we are done.
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "__end__"


def build_graph(provider: str = "anthropic", model: Optional[str] = None):
    """
    Compile and return the LangGraph state machine.

    Graph topology (draw_mermaid() will render this visually):
      START → agent → (tool_calls?) → tools → agent → … → END
    """
    llm            = _create_llm(provider, model)
    llm_with_tools = llm.bind_tools(_TOOLS)

    graph = StateGraph(TripAgentState)

    # ── Nodes ────────────────────────────────────────────────────────────────
    graph.add_node("agent", _make_agent_node(llm_with_tools))
    graph.add_node("tools", ToolNode(_TOOLS))

    # ── Edges ────────────────────────────────────────────────────────────────
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


# ══════════════════════════════════════════════════════════════════════════════
# CLI display helpers
# ══════════════════════════════════════════════════════════════════════════════

def _yellow(s: str) -> str:
    return f"\033[33m{s}\033[0m" if _COLORS else s

def _cyan(s: str) -> str:
    return f"\033[36m{s}\033[0m" if _COLORS else s

def _bold(s: str) -> str:
    return f"\033[1m{s}\033[0m" if _COLORS else s


def _fmt_args(args: dict) -> str:
    """Compact representation of tool arguments for one-line display."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 45:
            v = v[:42] + "…"
        elif isinstance(v, list):
            inner = ", ".join(repr(x) for x in v[:4])
            v = f"[{inner}{'…' if len(v) > 4 else ''}]"
        parts.append(f"{k}={repr(v)}")
    return ", ".join(parts)


def _print_message(msg: BaseMessage) -> None:
    """Print one message as it streams through the graph."""
    if isinstance(msg, AIMessage):
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            for tc in tool_calls:
                print(_yellow(f"  [→ {tc['name']}({_fmt_args(tc['args'])})]"), flush=True)
        else:
            # content may be a plain string OR a list of blocks (Anthropic streaming)
            content = msg.content
            if isinstance(content, list):
                content = "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            if content:
                print(f"\n{_bold('Agent:')} {content}", flush=True)
    elif isinstance(msg, ToolMessage):
        name = getattr(msg, "name", "tool")
        content = str(msg.content)
        if "\n" in content:
            # Multi-line result (table, ranked list) — print in full, indented
            print(_cyan(f"  [← {name}]"), flush=True)
            for line in content.splitlines():
                print(f"    {line}", flush=True)
        else:
            # Single-line result — keep it inline
            print(_cyan(f"  [← {name}: {content}]"), flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Interactive CLI loop
# ══════════════════════════════════════════════════════════════════════════════

def run_chat(compiled_graph, show_graph: bool = True) -> None:
    """
    Start the interactive CLI.

    The conversation history persists across turns — the agent can refer back to
    earlier predictions, which enables natural follow-up questions like
    "What if I leave 30 minutes later?" without the user repeating context.
    """
    if show_graph:
        try:
            print("\n── LangGraph state machine (Mermaid) ───────────────────────")
            print(compiled_graph.get_graph().draw_mermaid())
            print("─────────────────────────────────────────────────────────────")
        except Exception:
            pass

    print(_bold("\nNYC TLC Trip Agent  ·  type 'quit' to exit"))
    print("─────────────────────────────────────────────────────────────")
    print("Story 1 — try: \"Will I make my 1pm meeting at Beer Sheva if I leave Tel Aviv now?\"")
    print("Story 2 — try: \"When's the best time to drive from Beer Sheva to Tel Aviv on Monday?\"")
    print("Story 3 — try: \"Visit the Carmel Market, Mahanei Yehuda Market & Beer Sheva from Tel Aviv — best order?\"")
    print("─────────────────────────────────────────────────────────────\n")

    # Conversation history is shared across turns so the agent has full context.
    history: List[BaseMessage] = [SystemMessage(content=_SYSTEM_PROMPT)]

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        history.append(HumanMessage(content=user_input))

        print()
        # stream_mode="values" yields the full state snapshot after each node.
        # Tracking `seen` lets us print only newly added messages each snapshot,
        # which is more reliable than parsing stream_mode="updates" delta dicts.
        seen = len(history)
        current_msgs = history

        for state in compiled_graph.stream(
            {"messages": history}, stream_mode="values"
        ):
            current_msgs = state["messages"]
            for msg in current_msgs[seen:]:
                _print_message(msg)
            seen = len(current_msgs)

        # Replace history with the final complete state so the next turn has
        # full context (including all tool call / result messages).
        history = current_msgs
        print()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NYC TLC LangGraph Agent Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python agentic_nyc_tlc.py\n"
            "  python agentic_nyc_tlc.py --provider openai\n"
            "  python agentic_nyc_tlc.py --provider openai --model gpt-4o-mini\n"
        ),
    )
    parser.add_argument(
        "--provider", default="anthropic", choices=["anthropic", "openai"],
        help="LLM provider (default: anthropic)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the default model ID for the chosen provider",
    )
    parser.add_argument(
        "--no-graph", action="store_true",
        help="Skip printing the Mermaid graph at startup",
    )
    args = parser.parse_args()

    print("Loading model …", end=" ", flush=True)
    _get_model()   # warm the lru_cache before the first query
    print("done.")

    compiled = build_graph(provider=args.provider, model=args.model)
    run_chat(compiled, show_graph=not args.no_graph)


if __name__ == "__main__":
    main()
