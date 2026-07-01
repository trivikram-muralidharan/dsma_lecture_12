"""
NYC TLC Trip Duration Predictor — v1
======================================
A minimal Streamlit demo that shows students how close they are to shipping
a real ML product.  Enter any two locations in the world, and the app:

  1. Geocodes them to lat/lon (Nominatim, no API key needed)
  2. Computes the straight-line (haversine) distance
  3. Reads the system clock for pickup time
  4. Replicates every feature-engineering step from the training pipeline
  5. Feeds the feature vector into the trained model
  6. Renders the prediction on a live map as a sleek circular badge

Location note
-------------
The model was trained on NYC TLC zone IDs (1–265).  Because we accept any
global address, PULocationID and DOLocationID are set to fixed dummy values
(161 = Midtown Center, 236 = Upper East Side N).  All other features —
distance, time-of-day, cyclical encoding, interaction terms — are derived
from real inputs.

Additional packages required
-----------------------------
    pip install streamlit folium streamlit-folium geopy scipy
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Optional heavy deps — provide clear error if missing ─────────────────────
try:
    import folium
    from streamlit_folium import st_folium
    _FOLIUM_OK = True
except ImportError:
    _FOLIUM_OK = False

try:
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderTimedOut
    _GEOPY_OK = True
except ImportError:
    _GEOPY_OK = False

# Make src/ importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))


# ══════════════════════════════════════════════════════════════════════════════
# Page config  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title = "Trip Duration Predictor",
    page_icon  = "🚕",
    layout     = "wide",
    initial_sidebar_state = "collapsed",
)


# ══════════════════════════════════════════════════════════════════════════════
# Global CSS — minimalist, modern
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
  /* ── Base ─────────────────────────────────────────────────────────────── */
  [data-testid="stAppViewContainer"] { background: #f5f6fa; }
  [data-testid="block-container"]    { padding-top: 2rem; padding-bottom: 4rem; }

  /* ── Typography ───────────────────────────────────────────────────────── */
  .app-title {
    font-size: 1.85rem; font-weight: 800; color: #111827;
    letter-spacing: -0.5px; line-height: 1.2;
  }
  .app-subtitle {
    font-size: 0.88rem; color: #6b7280; margin-top: 0.15rem;
  }
  .section-label {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1.1px;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 0.4rem;
  }

  /* ── Cards ────────────────────────────────────────────────────────────── */
  .card {
    background: #fff; border-radius: 14px; padding: 1.4rem 1.6rem;
    box-shadow: 0 1px 4px rgba(0,0,0,.07); margin-bottom: 1rem;
  }

  /* ── Prediction bubble ────────────────────────────────────────────────── */
  .pred-card {
    background: linear-gradient(135deg, #1a73e8 0%, #0b57d0 100%);
    border-radius: 16px; padding: 1.8rem 1.5rem 1.5rem;
    text-align: center; color: #fff;
    box-shadow: 0 8px 28px rgba(26,115,232,.28);
  }
  .pred-time   { font-size: 3.2rem; font-weight: 900; line-height: 1; }
  .pred-unit   { font-size: 0.75rem; letter-spacing: 1.2px; opacity: .75;
                 text-transform: uppercase; margin-top: .1rem; }
  .pred-meta   { font-size: 0.82rem; opacity: .8; margin-top: .9rem; }

  /* ── Stat chips ───────────────────────────────────────────────────────── */
  .chip {
    display: inline-block; background: #e8f0fe; color: #1a73e8;
    border-radius: 20px; padding: 3px 11px;
    font-size: 0.78rem; font-weight: 600; margin: 2px;
  }

  /* ── Button ───────────────────────────────────────────────────────────── */
  .stButton > button {
    background: #1a73e8 !important; color: #fff !important;
    border: none !important; border-radius: 10px !important;
    font-weight: 700 !important; font-size: 0.95rem !important;
    padding: .55rem 1.5rem !important; width: 100%;
    transition: background .15s;
  }
  .stButton > button:hover { background: #1557b0 !important; }

  /* ── Inputs ───────────────────────────────────────────────────────────── */
  .stTextInput > div > div > input {
    border-radius: 9px !important; border: 1.5px solid #e5e7eb !important;
    font-size: 0.92rem !important;
  }

  /* ── Empty state ──────────────────────────────────────────────────────── */
  .empty-panel {
    display: flex; align-items: center; justify-content: center;
    height: 220px; color: #d1d5db; font-size: 0.9rem;
    border: 2px dashed #e5e7eb; border-radius: 14px;
    flex-direction: column; gap: .5rem;
  }

  /* ── Disclaimer ───────────────────────────────────────────────────────── */
  .disclaimer {
    font-size: 0.75rem; color: #9ca3af; margin-top: .6rem; line-height: 1.5;
  }

  /* ── Hide Streamlit chrome ────────────────────────────────────────────── */
  #MainMenu, footer, header { visibility: hidden; }
  [data-testid="stToolbar"]  { display: none; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

# Fixed dummy TLC zone IDs — the model was trained on NYC zones 1–265.
# Because we accept any global address, we pin these to two central Manhattan
# zones.  Time-of-day, distance, and interaction features are still real.
DUMMY_PU_LOCATION_ID = 161   # Midtown Center
DUMMY_DO_LOCATION_ID = 236   # Upper East Side North

# Where to look for trained model files
_MODEL_DIRS = ["models/tuned", "models/engineered", "models/baseline"]

# Where to look for the fitted StandardScaler
_SCALER_PATHS = [
    "data/feature_stores/scaler_and_fallbacks.pkl",
    "models/engineered/scaler.pkl",
    "models/tuned/scaler.pkl",
]

# Training-set statistics for scaler fallback
# (January 2024 NYC TLC, ~20k sample; trip_distance in miles)
_SCALE_MEANS = {"trip_distance": 3.20, "passenger_count": 1.35}
_SCALE_STDS  = {"trip_distance": 3.80, "passenger_count": 0.92}

# Feature column order — must exactly match X_train_eng.columns from pipeline
_FEATURE_COLS = [
    "passenger_count", "trip_distance", "PULocationID", "DOLocationID",
    "pickup_hour", "day_of_week", "is_weekend", "is_rush_hour",
    "time_of_day_bucket", "distance_x_time_of_day",
    #"pickup_zone_x_hour", 
    "distance_x_rush_hour",
    "pickup_hour_sin", "pickup_hour_cos",
]

_DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_TOD_LABELS = {0: "Overnight (00–06)", 1: "Off-Peak", 2: "Rush Hour (07–09 / 16–19)"}


# ══════════════════════════════════════════════════════════════════════════════
# Cached loaders
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _discover_models() -> dict:
    """Return {display_label: Path} for every .pkl model found."""
    found = {}
    for d in _MODEL_DIRS:
        for p in sorted(Path(d).glob("*.pkl")):
            if "scaler" in p.stem.lower():
                continue
            label = f"{p.parent.name}  ·  {p.stem}"
            found[label] = p
    return found


@st.cache_resource
def _load_model_file(path_str: str):
    return joblib.load(path_str)


@st.cache_resource
def _load_scaler() -> Tuple[Optional[object], bool]:
    """
    Try each candidate path for a fitted StandardScaler.
    Returns (scaler_or_None, loaded_successfully).
    """
    for p in _SCALER_PATHS:
        if not Path(p).exists():
            continue
        try:
            obj = joblib.load(p)
            if isinstance(obj, dict):
                # {"scaler": <StandardScaler>, ...}
                for key in ("scaler", "fitted_scaler", "standard_scaler"):
                    if key in obj and hasattr(obj[key], "transform"):
                        return obj[key], True
            if hasattr(obj, "transform"):
                return obj, True
        except Exception:
            pass
    return None, False


@st.cache_data(ttl=3600, show_spinner=False)
def _geocode(address: str) -> Optional[Tuple[float, float, str]]:
    """Geocode address → (lat, lon, display_name) or None."""
    if not _GEOPY_OK:
        return None
    try:
        geo = Nominatim(user_agent="dsma_trip_predictor_v1", timeout=10)
        loc = geo.geocode(address)
        if loc:
            return loc.latitude, loc.longitude, loc.address
    except GeocoderTimedOut:
        pass
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Feature engineering
# ══════════════════════════════════════════════════════════════════════════════

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _build_features(
    trip_distance_km: float,
    passenger_count:  int,
    pickup_dt:        datetime,
    scaler,
    scaler_loaded:    bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Replicate every step of src/features.py for a single prediction row.

    Returns
    -------
    model_df   : single-row DataFrame ready for model.predict()
    display_df : human-readable breakdown of every feature
    """
    dist_miles = trip_distance_km * 0.621371

    hour        = pickup_dt.hour
    dow         = pickup_dt.weekday()
    is_weekend  = int(dow >= 5)
    is_morning  = 7 <= hour <= 9
    is_evening  = 16 <= hour <= 19
    is_rush     = int(is_morning or is_evening)
    is_overnight = hour < 6

    tod = 1
    if is_overnight:
        tod = 0
    elif is_morning or is_evening:
        tod = 2

    cycle    = 2 * math.pi * hour / 24
    hr_sin   = math.sin(cycle)
    hr_cos   = math.cos(cycle)

    dist_x_tod   = dist_miles * tod
    pu_x_hour    = DUMMY_PU_LOCATION_ID * hour
    dist_x_rush  = dist_miles * is_rush

    # Scale trip_distance and passenger_count
    if scaler_loaded and scaler is not None:
        try:
            sc = scaler.transform([[dist_miles, passenger_count]])
            dist_sc = float(sc[0, 0])
            pax_sc  = float(sc[0, 1])
        except Exception:
            scaler_loaded = False

    if not scaler_loaded:
        dist_sc = (dist_miles     - _SCALE_MEANS["trip_distance"])   / _SCALE_STDS["trip_distance"]
        pax_sc  = (passenger_count - _SCALE_MEANS["passenger_count"]) / _SCALE_STDS["passenger_count"]

    raw = {
        "passenger_count":        pax_sc,
        "trip_distance":          dist_sc,
        "PULocationID":           DUMMY_PU_LOCATION_ID,
        "DOLocationID":           DUMMY_DO_LOCATION_ID,
        "pickup_hour":            hour,
        "day_of_week":            dow,
        "is_weekend":             is_weekend,
        "is_rush_hour":           is_rush,
        "time_of_day_bucket":     tod,
        "distance_x_time_of_day": round(dist_x_tod,  6),
        "pickup_zone_x_hour":     pu_x_hour,
        "distance_x_rush_hour":   round(dist_x_rush, 6),
        "pickup_hour_sin":        round(hr_sin,       6),
        "pickup_hour_cos":        round(hr_cos,       6),
    }

    model_df = pd.DataFrame([raw])[_FEATURE_COLS]

    # ── Human-readable explanations ────────────────────────────────────────
    scaler_note = "(fitted scaler)" if scaler_loaded else "(fallback mean/std)"
    explanations = {
        "passenger_count":
            f"{passenger_count} pax  →  scaled {pax_sc:+.3f} {scaler_note}",
        "trip_distance":
            f"{trip_distance_km:.2f} km = {dist_miles:.2f} mi  →  scaled {dist_sc:+.3f} {scaler_note}",
        "PULocationID":
            f"Dummy = {DUMMY_PU_LOCATION_ID}  (Midtown Centre — model requires NYC zone ID)",
        "DOLocationID":
            f"Dummy = {DUMMY_DO_LOCATION_ID}  (Upper East Side N — model requires NYC zone ID)",
        "pickup_hour":
            f"System clock → {hour:02d}:xx",
        "day_of_week":
            f"{_DAY_NAMES[dow]} (0=Mon, 6=Sun)",
        "is_weekend":
            "Saturday or Sunday" if is_weekend else "Weekday",
        "is_rush_hour":
            "07–09 or 16–19" if is_rush else "Outside rush hours",
        "time_of_day_bucket":
            _TOD_LABELS[tod],
        "distance_x_time_of_day":
            f"{dist_miles:.3f} mi × bucket {tod} = {dist_x_tod:.3f}",
        "pickup_zone_x_hour":
            f"zone {DUMMY_PU_LOCATION_ID} × hour {hour} = {pu_x_hour}",
        "distance_x_rush_hour":
            f"{dist_miles:.3f} mi × rush {is_rush} = {dist_x_rush:.3f}",
        "pickup_hour_sin":
            f"sin(2π × {hour}/24) = {hr_sin:.4f}",
        "pickup_hour_cos":
            f"cos(2π × {hour}/24) = {hr_cos:.4f}",
    }

    display_df = pd.DataFrame({
        "Feature":     _FEATURE_COLS,
        "Model input": [round(raw[c], 4) if isinstance(raw[c], float) else raw[c]
                        for c in _FEATURE_COLS],
        "How it was derived": [explanations[c] for c in _FEATURE_COLS],
    })

    return model_df, display_df


# ══════════════════════════════════════════════════════════════════════════════
# Map builder
# ══════════════════════════════════════════════════════════════════════════════

def _build_map(
    pu_lat: float, pu_lon: float,
    do_lat: float, do_lon: float,
    predicted_minutes: float,
    pu_name: str,
    do_name: str,
    distance_km: float,
) -> "folium.Map":
    """Folium map: pickup/dropoff markers, dashed route, prediction badge."""

    mid_lat = (pu_lat + do_lat) / 2
    mid_lon = (pu_lon + do_lon) / 2

    m = folium.Map(
        location   = [mid_lat, mid_lon],
        zoom_start = 12,
        tiles      = "CartoDB positron",
        prefer_canvas = True,
    )

    # Straight-line route (20-point interpolation)
    n = 22
    route = [
        (pu_lat + (do_lat - pu_lat) * i / (n - 1),
         pu_lon + (do_lon - pu_lon) * i / (n - 1))
        for i in range(n)
    ]

    folium.PolyLine(
        locations  = route,
        color      = "#1a73e8",
        weight     = 3,
        opacity    = 0.75,
        dash_array = "8 5",
        tooltip    = f"Straight-line distance: {distance_km:.1f} km",
    ).add_to(m)

    # ── Pickup marker ─────────────────────────────────────────────────────
    folium.CircleMarker(
        location     = [pu_lat, pu_lon],
        radius       = 9,
        color        = "#1a73e8",
        fill         = True,
        fill_color   = "#1a73e8",
        fill_opacity = 1.0,
        popup        = folium.Popup(f"<b>Pickup</b><br>{pu_name[:80]}", max_width=260),
        tooltip      = f"📍 {pu_name[:55]}",
    ).add_to(m)

    folium.Marker(
        location = [pu_lat, pu_lon],
        icon     = folium.DivIcon(
            html = (
                '<div style="font-size:10px;font-weight:700;color:#1a73e8;'
                'white-space:nowrap;margin-top:-22px;margin-left:13px;'
                'text-shadow:0 1px 3px rgba(255,255,255,.9)">PICKUP</div>'
            ),
            icon_size=(60, 20), icon_anchor=(0, 0),
        ),
    ).add_to(m)

    # ── Dropoff marker ────────────────────────────────────────────────────
    folium.CircleMarker(
        location     = [do_lat, do_lon],
        radius       = 9,
        color        = "#e53935",
        fill         = True,
        fill_color   = "#e53935",
        fill_opacity = 1.0,
        popup        = folium.Popup(f"<b>Dropoff</b><br>{do_name[:80]}", max_width=260),
        tooltip      = f"🏁 {do_name[:55]}",
    ).add_to(m)

    folium.Marker(
        location = [do_lat, do_lon],
        icon     = folium.DivIcon(
            html = (
                '<div style="font-size:10px;font-weight:700;color:#e53935;'
                'white-space:nowrap;margin-top:-22px;margin-left:13px;'
                'text-shadow:0 1px 3px rgba(255,255,255,.9)">DROPOFF</div>'
            ),
            icon_size=(60, 20), icon_anchor=(0, 0),
        ),
    ).add_to(m)

    # ── Prediction badge at midpoint ──────────────────────────────────────
    mins = int(predicted_minutes)
    secs = int((predicted_minutes - mins) * 60)
    label_big  = str(mins)
    label_small = f"MIN{' {:02d}S'.format(secs) if secs else ''}"

    badge_html = f"""
    <div style="
        background: linear-gradient(145deg, #1a73e8, #0b57d0);
        color: #fff;
        border-radius: 50%;
        width: 70px; height: 70px;
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        box-shadow: 0 5px 18px rgba(26,115,232,.55);
        border: 3px solid #fff;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        margin-left: -35px; margin-top: -35px;
    ">
      <span style="font-size:20px;font-weight:900;line-height:1;">{label_big}</span>
      <span style="font-size:8px;font-weight:700;opacity:.85;letter-spacing:.6px;">{label_small}</span>
    </div>"""

    folium.Marker(
        location = [mid_lat, mid_lon],
        icon     = folium.DivIcon(
            html        = badge_html,
            icon_size   = (70, 70),
            icon_anchor = (35, 35),
        ),
        tooltip  = f"Predicted duration: {mins}m {secs:02d}s" if secs else f"Predicted: {mins} min",
    ).add_to(m)

    # Fit map to both markers
    m.fit_bounds(
        [[min(pu_lat, do_lat), min(pu_lon, do_lon)],
         [max(pu_lat, do_lat), max(pu_lon, do_lon)]],
        padding = (60, 60),
    )

    return m


# ══════════════════════════════════════════════════════════════════════════════
# Main UI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:

    # ── Dependency checks ──────────────────────────────────────────────────
    if not _GEOPY_OK:
        st.error("geopy is not installed.  Run:  `pip install geopy`", icon="⚠️")
        return
    if not _FOLIUM_OK:
        st.error(
            "folium / streamlit-folium not installed.  Run:\n"
            "`pip install folium streamlit-folium`", icon="⚠️"
        )
        return

    # ── App header ─────────────────────────────────────────────────────────
    st.markdown(
        '<div class="app-title">🚕 Trip Duration Predictor</div>'
        '<div class="app-subtitle">'
        'NYC TLC model · live feature engineering · real-time prediction'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Load resources ─────────────────────────────────────────────────────
    available_models = _discover_models()
    scaler, scaler_loaded = _load_scaler()

    if not available_models:
        st.error(
            "No trained models found.  Run `python pipeline.py` first.",
            icon="⚠️",
        )
        return

    # ── Input + result columns ─────────────────────────────────────────────
    col_in, col_out = st.columns([1, 1.1], gap="large")

    with col_in:
        st.markdown('<div class="section-label">Locations</div>', unsafe_allow_html=True)
        pickup_txt  = st.text_input(
            "Pickup",
            placeholder="e.g. Empire State Building, New York",
            label_visibility="collapsed",
        )
        dropoff_txt = st.text_input(
            "Dropoff",
            placeholder="e.g. Brooklyn Bridge, New York",
            label_visibility="collapsed",
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-label" style="margin-top:.6rem;">Passengers</div>',
                        unsafe_allow_html=True)
            n_pax = st.slider("Passengers", 1, 6, 1, label_visibility="collapsed")
        with c2:
            st.markdown('<div class="section-label" style="margin-top:.6rem;">Model</div>',
                        unsafe_allow_html=True)
            model_label = st.selectbox(
                "Model", list(available_models.keys()),
                label_visibility="collapsed",
            )

        now = datetime.now()
        st.markdown(
            f'<div class="section-label" style="margin-top:.8rem;">Request Time (system clock)</div>'
            f'<div style="font-size:.88rem;color:#374151;font-weight:600;">'
            f'{now.strftime("%A %d %b %Y · %H:%M:%S")}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("Predict Trip Duration →", use_container_width=True)

    # ── Compute on button press ────────────────────────────────────────────
    result = None

    if predict_btn:
        if not pickup_txt or not dropoff_txt:
            st.warning("Please enter both a pickup and dropoff location.")
        else:
            with st.spinner("Geocoding …"):
                pu_geo = _geocode(pickup_txt)
                do_geo = _geocode(dropoff_txt)

            if pu_geo is None:
                st.error(f"Could not locate: **{pickup_txt}**")
            elif do_geo is None:
                st.error(f"Could not locate: **{dropoff_txt}**")
            else:
                pu_lat, pu_lon, pu_name = pu_geo
                do_lat, do_lon, do_name = do_geo
                dist_km = _haversine_km(pu_lat, pu_lon, do_lat, do_lon)

                pickup_time = datetime.now()
                model_obj   = _load_model_file(str(available_models[model_label]))

                features_df, display_df = _build_features(
                    trip_distance_km = dist_km,
                    passenger_count  = n_pax,
                    pickup_dt        = pickup_time,
                    scaler           = scaler,
                    scaler_loaded    = scaler_loaded,
                )

                pred_mins = float(model_obj.predict(features_df)[0])
                pred_mins = max(0.5, pred_mins)

                result = {
                    "pu_lat": pu_lat, "pu_lon": pu_lon, "pu_name": pu_name,
                    "do_lat": do_lat, "do_lon": do_lon, "do_name": do_name,
                    "dist_km":    dist_km,
                    "pred_mins":  pred_mins,
                    "pickup_dt":  pickup_time,
                    "display_df": display_df,
                    "scaler_ok":  scaler_loaded,
                }

    # ── Right column: prediction card ──────────────────────────────────────
    with col_out:
        if result is None:
            st.markdown(
                '<div class="empty-panel">'
                '<span style="font-size:1.8rem;">🗺️</span>'
                '<span>Enter locations and click Predict</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            p = result
            mins = int(p["pred_mins"])
            secs = int((p["pred_mins"] - mins) * 60)
            time_str = f"{mins}m {secs:02d}s" if secs else f"{mins} min"
            eta = p["pickup_dt"] + timedelta(minutes=p["pred_mins"])

            st.markdown(
                f'<div class="pred-card">'
                f'<div class="pred-unit">Predicted Duration</div>'
                f'<div class="pred-time">{time_str}</div>'
                f'<div class="pred-meta">'
                f'ETA &nbsp;{eta.strftime("%H:%M")}'
                f'&nbsp;&nbsp;·&nbsp;&nbsp;{p["dist_km"]:.1f} km straight-line'
                f'&nbsp;&nbsp;·&nbsp;&nbsp;{n_pax} pax'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # Quick-glance chips
            ph   = p["pickup_dt"].hour
            rush = 7 <= ph <= 9 or 16 <= ph <= 19
            st.markdown(
                f'<span class="chip">{"🚦 Rush Hour" if rush else "🟢 Off-Peak"}</span>'
                f'<span class="chip">{"🌙 Overnight" if ph < 6 else "☀️ Daytime" if ph < 20 else "🌆 Evening"}</span>'
                f'<span class="chip">{"📅 Weekend" if p["pickup_dt"].weekday() >= 5 else "📅 Weekday"}</span>'
                f'<span class="chip">{"✅ Fitted scaler" if p["scaler_ok"] else "⚠️ Fallback scaler"}</span>',
                unsafe_allow_html=True,
            )

    # ── Map (full width) ───────────────────────────────────────────────────
    if result:
        p = result
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Route Map</div>', unsafe_allow_html=True)

        fmap = _build_map(
            pu_lat = p["pu_lat"], pu_lon = p["pu_lon"],
            do_lat = p["do_lat"], do_lon = p["do_lon"],
            predicted_minutes = p["pred_mins"],
            pu_name    = p["pu_name"],
            do_name    = p["do_name"],
            distance_km = p["dist_km"],
        )
        st_folium(fmap, use_container_width=True, height=460, returned_objects=[])

        st.markdown(
            '<div class="disclaimer">'
            '🗺️  The blue badge shows the predicted trip duration at the route midpoint. '
            'The dashed line is straight-line distance — actual road distance will differ.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── Feature engineering breakdown (full width) ─────────────────────────
    if result:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-label">Feature Engineering Breakdown</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:.8rem;color:#9ca3af;margin-bottom:.5rem;">'
            'Every column the model received, and exactly how it was derived '
            'from the raw inputs.'
            '</div>',
            unsafe_allow_html=True,
        )

        st.dataframe(
            result["display_df"],
            use_container_width = True,
            hide_index           = True,
            column_config = {
                "Feature":           st.column_config.TextColumn("Feature",          width=200),
                "Model input":       st.column_config.NumberColumn("Model Input",    format="%.4f", width=130),
                "How it was derived": st.column_config.TextColumn("How it was derived", width=None),
            },
        )

        st.markdown(
            '<div class="disclaimer">'
            '⚠️  <b>PULocationID</b> and <b>DOLocationID</b> are fixed dummy values '
            f'({DUMMY_PU_LOCATION_ID} and {DUMMY_DO_LOCATION_ID} respectively). '
            'The model was trained on NYC TLC zone IDs; the geocoded coordinates '
            'are used only for distance calculation and map visualisation.  '
            'All other features are derived from real inputs.'
            '</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
