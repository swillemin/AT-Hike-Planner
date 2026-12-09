import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import json
import os
from datetime import date, timedelta

# -----------------------------------------------------------------------------
# PAGE CONFIG & FILE PATHS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Appalachian Trail Hike Planner",
    page_icon="🥾",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ITINERARY_STATE_FILE = os.path.join(BASE_DIR, "saved_itinerary.json")


# -----------------------------------------------------------------------------
# DATA LOADING & HELPERS
# -----------------------------------------------------------------------------
@st.cache_data
def load_trail_data():
    """Load the 0.1-mile AT centerline Parquet dataset."""
    excluded = {"at_shelters.parquet", "at_trailheads.parquet"}
    candidates = [
        f for f in os.listdir(BASE_DIR)
        if f.lower().endswith(".parquet") and f.lower() not in excluded
    ]
    if not candidates:
        return None

    df = pd.read_parquet(os.path.join(BASE_DIR, candidates[0]))
    df.columns = [c.lower() for c in df.columns]
    mile_col = next((c for c in df.columns if "mile" in c), "nobo_mile")
    elev_col = next((c for c in df.columns if "elev" in c), "elevation_ft")
    df = df.rename(columns={mile_col: "nobo_mile", elev_col: "elevation_ft"})
    return df.sort_values("nobo_mile").reset_index(drop=True)


@st.cache_data
def load_shelters():
    """Load at_shelters.parquet."""
    path = os.path.join(BASE_DIR, "at_shelters.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.columns = [c.lower() for c in df.columns]
    df["type"] = "Shelter"
    df["spur_miles"] = df.get("spur_miles", 0.0).fillna(0.0)
    return df.sort_values("nobo_mile").reset_index(drop=True)


@st.cache_data
def load_trailheads():
    """Load at_trailheads.parquet (Parking & Road Crossings)."""
    path = os.path.join(BASE_DIR, "at_trailheads.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.columns = [c.lower() for c in df.columns]
    if "type" not in df.columns:
        df["type"] = "Trailhead"
    df["spur_miles"] = df.get("spur_miles", 0.0).fillna(0.0)
    return df.sort_values("nobo_mile").reset_index(drop=True)


def compute_segment_stats(trail_df, start_mile, end_mile, start_spur=0.0, end_spur=0.0, base_pace_mph=2.5):
    """Calculate trail distance, spur distance, gain/loss, and grade-adjusted time."""
    low, high = min(start_mile, end_mile), max(start_mile, end_mile)
    seg = trail_df[(trail_df["nobo_mile"] >= low) & (trail_df["nobo_mile"] <= high)].copy()

    if len(seg) < 2:
        trail_dist = abs(end_mile - start_mile)
        gain_ft, loss_ft = 0.0, 0.0
    else:
        if start_mile > end_mile:
            seg = seg.iloc[::-1].reset_index(drop=True)
        trail_dist = abs(end_mile - start_mile)
        diffs = seg["elevation_ft"].diff().dropna()
        gain_ft = float(diffs[diffs > 0].sum())
        loss_ft = float(abs(diffs[diffs < 0].sum()))

    total_spur = float(start_spur + end_spur)
    total_dist = trail_dist + total_spur

    climb_hours = (gain_ft / 1000.0) * 0.5
    descent_hours = (loss_ft / 1000.0) * 0.15
    est_hours = (total_dist / base_pace_mph) + climb_hours + descent_hours

    return {
        "trail_miles": round(trail_dist, 1),
        "spur_miles": round(total_spur, 2),
        "total_miles": round(total_dist, 1),
        "gain_ft": int(round(gain_ft)),
        "loss_ft": int(round(loss_ft)),
        "est_hours": round(est_hours, 1),
    }


@st.cache_data(ttl=3600)
def fetch_open_meteo_forecast(lat, lon, target_date_str):
    """Fetch daily forecast from Open-Meteo for a given coordinate and date."""
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_probability_max",
                "wind_speed_10m_max",
            ],
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "timezone": "America/New_York",
            "forecast_days": 14,
        }
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        dates = daily.get("time", [])
        if target_date_str in dates:
            idx = dates.index(target_date_str)
            return {
                "high_f": daily["temperature_2m_max"][idx],
                "low_f": daily["temperature_2m_min"][idx],
                "precip_pct": daily["precipitation_probability_max"][idx],
                "wind_mph": daily["wind_speed_10m_max"][idx],
                "available": True,
            }
        if dates:
            return {
                "high_f": daily["temperature_2m_max"][0],
                "low_f": daily["temperature_2m_min"][0],
                "precip_pct": daily["precipitation_probability_max"][0],
                "wind_mph": daily["wind_speed_10m_max"][0],
                "available": False,
                "note": f"Outlook ({dates[0]}) — trip date >14 days out",
            }
    except Exception:
        pass
    return None


def save_itinerary_to_disk(payload):
    with open(ITINERARY_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_itinerary_from_disk():
    if os.path.exists(ITINERARY_STATE_FILE):
        try:
            with open(ITINERARY_STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def delete_saved_itinerary():
    if os.path.exists(ITINERARY_STATE_FILE):
        os.remove(ITINERARY_STATE_FILE)


# -----------------------------------------------------------------------------
# LOAD ALL DATASETS
# -----------------------------------------------------------------------------
trail_df = load_trail_data()
shelters_df = load_shelters()
trailheads_df = load_trailheads()

if trail_df is None:
    st.error("Trail centerline `.parquet` file not found in the app directory.")
    st.stop()

# Combine trailheads (Parking / Road Crossing) and shelters into a clean, deduplicated catalog
waypoints_list = [df for df in [trailheads_df, shelters_df] if not df.empty]
if waypoints_list:
    raw_wp = pd.concat(waypoints_list, ignore_index=True)
    raw_wp["name_clean"] = raw_wp["name"].astype(str).str.strip()

    # Priority order when the same feature appears in multiple layers
    type_priority = {"Shelter": 0, "Parking": 1, "Road Crossing": 2, "Trailhead": 3}
    raw_wp["_prio"] = raw_wp["type"].map(type_priority).fillna(9)

    all_waypoints_df = (
        raw_wp.sort_values(["nobo_mile", "_prio", "spur_miles"])
        .drop_duplicates(subset=["name_clean", "nobo_mile"], keep="first")
        .drop(columns=["name_clean", "_prio"])
        .reset_index(drop=True)
    )
    all_waypoints_df["label"] = all_waypoints_df.apply(
        lambda r: f"[{r['type']}] {r['name']} (Mi {r['nobo_mile']:.1f})", axis=1
    )
    all_waypoints_df = all_waypoints_df.drop_duplicates(subset=["label"], keep="first").reset_index(drop=True)
else:
    all_waypoints_df = pd.DataFrame()

min_trail_mile = float(trail_df["nobo_mile"].min())
max_trail_mile = float(trail_df["nobo_mile"].max())

if "active_itinerary" not in st.session_state:
    st.session_state.active_itinerary = load_itinerary_from_disk()


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.title("🥾 AT Hike Planner")

planning_mode = st.sidebar.radio(
    "Planning Mode",
    options=["Multi-Day Shelter Itinerary", "Open-Ended Section Explorer"],
    index=0 if not shelters_df.empty else 1,
)

st.sidebar.divider()
start_date = st.sidebar.date_input("Trip Start Date", value=date.today())
base_pace = st.sidebar.slider("Base Flat Pace (mph)", min_value=1.5, max_value=4.0, value=2.5, step=0.1)

# --- START OF REPLACED MIDDLE SECTION ---
st.sidebar.divider()
direction_choice = st.sidebar.radio(
    "Travel Direction",
    options=["Northbound (NOBO)", "Southbound (SOBO)"],
    index=0,
    horizontal=True,
    key="travel_direction_radio",
)
is_sobo = direction_choice == "Southbound (SOBO)"
direction = "SOBO" if is_sobo else "NOBO"

st.sidebar.subheader("📍 Route Endpoints")

default_start_val = 84.8 if is_sobo else 55.3
default_end_val = 55.3 if is_sobo else 84.8

target_start_mile = st.sidebar.number_input(
    f"Target Start Mile ({direction})",
    min_value=min_trail_mile,
    max_value=max_trail_mile,
    value=float(np.clip(default_start_val, min_trail_mile, max_trail_mile)),
    step=0.1,
    key=f"target_start_{direction}",
)
target_end_mile = st.sidebar.number_input(
    f"Target End Mile ({direction})",
    min_value=min_trail_mile,
    max_value=max_trail_mile,
    value=float(np.clip(default_end_val, min_trail_mile, max_trail_mile)),
    step=0.1,
    key=f"target_end_{direction}",
)

start_mile = target_start_mile
end_mile = target_end_mile
start_wp = None
end_wp = None

if not all_waypoints_df.empty:
    available_types = sorted(all_waypoints_df["type"].dropna().unique().tolist())
    type_filter = st.sidebar.multiselect(
        "Waypoint Types to Show",
        options=available_types,
        default=available_types,
        key="wp_type_filter",
    )
    typed_wp = (
        all_waypoints_df[all_waypoints_df["type"].isin(type_filter)].copy()
        if type_filter
        else all_waypoints_df.copy()
    )

    sort_asc = not is_sobo

    # Start Waypoint dropdown (±20 miles around target_start_mile)
    s_low, s_high = max(min_trail_mile, target_start_mile - 20.0), min(max_trail_mile, target_start_mile + 20.0)
    near_start = (
        typed_wp[(typed_wp["nobo_mile"] >= s_low) & (typed_wp["nobo_mile"] <= s_high)]
        .sort_values(["nobo_mile", "type"], ascending=[sort_asc, True])
        .reset_index(drop=True)
    )

    exact_start_label = f"Exact Mile Marker (Mi {target_start_mile:.1f})"
    start_options = [exact_start_label] + near_start["label"].tolist()
    start_lookup = {row["label"]: row for _, row in near_start.iterrows()}

    start_range_txt = f"Mi {s_high:.1f}→{s_low:.1f}" if is_sobo else f"Mi {s_low:.1f}→{s_high:.1f}"
    start_choice = st.sidebar.selectbox(
        f"Start Waypoint ({len(near_start)} found: {start_range_txt})",
        options=start_options,
        index=0,
        key=f"start_wp_{direction}_{target_start_mile:.1f}_{len(near_start)}",
    )
    if start_choice != exact_start_label:
        start_wp = start_lookup[start_choice]
        start_mile = float(start_wp["nobo_mile"])

    # End Waypoint dropdown (±20 miles around target_end_mile)
    e_low, e_high = max(min_trail_mile, target_end_mile - 20.0), min(max_trail_mile, target_end_mile + 20.0)
    near_end = (
        typed_wp[(typed_wp["nobo_mile"] >= e_low) & (typed_wp["nobo_mile"] <= e_high)]
        .sort_values(["nobo_mile", "type"], ascending=[sort_asc, True])
        .reset_index(drop=True)
    )

    exact_end_label = f"Exact Mile Marker (Mi {target_end_mile:.1f})"
    end_options = [exact_end_label] + near_end["label"].tolist()
    end_lookup = {row["label"]: row for _, row in near_end.iterrows()}

    end_range_txt = f"Mi {e_high:.1f}→{e_low:.1f}" if is_sobo else f"Mi {e_low:.1f}→{e_high:.1f}"
    end_choice = st.sidebar.selectbox(
        f"End Waypoint ({len(near_end)} found: {end_range_txt})",
        options=end_options,
        index=0,
        key=f"end_wp_{direction}_{target_end_mile:.1f}_{len(near_end)}",
    )
    if end_choice != exact_end_label:
        end_wp = end_lookup[end_choice]
        end_mile = float(end_wp["nobo_mile"])
# --- END OF REPLACED MIDDLE SECTION ---

st.sidebar.divider()
st.sidebar.subheader("🗂️ Itinerary Management")
if st.session_state.active_itinerary:
    saved_meta = st.session_state.active_itinerary
    st.sidebar.success(f"Active: {saved_meta.get('title', 'Saved Hike')}")
    if st.sidebar.button("✅ Complete & Clear Itinerary", use_container_width=True):
        delete_saved_itinerary()
        st.session_state.active_itinerary = None
        st.rerun()
else:
    st.sidebar.caption("No saved itinerary locked in yet.")


# -----------------------------------------------------------------------------
# HEADER & OVERALL TRIP METRICS
# -----------------------------------------------------------------------------
st.title("Appalachian Trail Hike Planner")

direction = "NOBO" if end_mile >= start_mile else "SOBO"
start_spur = float(start_wp["spur_miles"]) if start_wp is not None else 0.0
end_spur = float(end_wp["spur_miles"]) if end_wp is not None else 0.0

overall_stats = compute_segment_stats(
    trail_df, start_mile, end_mile, start_spur=start_spur, end_spur=end_spur, base_pace_mph=base_pace
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Direction", direction, f"Mi {start_mile:.1f} → {end_mile:.1f}")
m2.metric("Total Distance", f"{overall_stats['total_miles']:.1f} mi", f"Incl. {overall_stats['spur_miles']:.2f} mi spurs")
m3.metric("Cumulative Gain", f"{overall_stats['gain_ft']:,} ft")
m4.metric("Cumulative Loss", f"{overall_stats['loss_ft']:,} ft")
m5.metric("Est. Moving Time", f"{overall_stats['est_hours']:.1f} hrs", f"@ {base_pace} mph + grade")

st.divider()


# -----------------------------------------------------------------------------
# MULTI-DAY TRAILHEAD -> INTERMEDIATE STOPS -> TRAILHEAD ITINERARY
# -----------------------------------------------------------------------------
camp_stops_df = pd.DataFrame()
low_m, high_m = min(start_mile, end_mile), max(start_mile, end_mile)

if planning_mode == "Multi-Day Shelter Itinerary" and not all_waypoints_df.empty:
    st.subheader("⛺ Multi-Day Itinerary (Start → Stops → Exit)")

    # All waypoints (Shelters, Parking, Road Crossings) strictly between Start and Exit
    mid_waypoints = all_waypoints_df[
        (all_waypoints_df["nobo_mile"] > low_m + 0.05) & (all_waypoints_df["nobo_mile"] < high_m - 0.05)
    ].copy()
    if end_mile < start_mile:
        mid_waypoints = mid_waypoints.iloc[::-1].reset_index(drop=True)

    stop_options = mid_waypoints["label"].tolist()
    default_shelter_labels = mid_waypoints[mid_waypoints["type"] == "Shelter"]["label"].tolist()

    col_edit, col_save = st.columns([3, 1])
    with col_edit:
        if stop_options:
            default_stops = default_shelter_labels
            if st.session_state.active_itinerary:
                saved_stops = [s for s in st.session_state.active_itinerary.get("stops", []) if s in stop_options]
                if saved_stops:
                    default_stops = saved_stops

            selected_stop_labels = st.multiselect(
                "Intermediate Stops Between Start & Exit (Shelters, Parking & Road Crossings):",
                options=stop_options,
                default=default_stops,
                placeholder="Choose intermediate shelters or road crossings...",
            )
        else:
            selected_stop_labels = []
            st.info("No intermediate shelters or road crossings between your Start and Exit points (single-day hike).")

    ordered_mid_labels = [lbl for lbl in stop_options if lbl in selected_stop_labels]

    # Build full sequence: Start Point -> Selected Intermediate Stops -> End Point
    route_nodes = []
    if start_wp is not None:
        route_nodes.append(start_wp.to_dict())
    else:
        idx0 = (trail_df["nobo_mile"] - start_mile).abs().idxmin()
        r0 = trail_df.loc[idx0]
        route_nodes.append({
            "name": f"Mile {start_mile:.1f}",
            "type": "Start",
            "nobo_mile": start_mile,
            "spur_miles": 0.0,
            "lat": r0["lat"],
            "lon": r0["lon"],
            "elevation_ft": r0["elevation_ft"],
        })

    if ordered_mid_labels:
        mid_rows = mid_waypoints.set_index("label").loc[ordered_mid_labels].reset_index()
        for _, r in mid_rows.iterrows():
            route_nodes.append(r.to_dict())

    if end_wp is not None:
        route_nodes.append(end_wp.to_dict())
    else:
        idx1 = (trail_df["nobo_mile"] - end_mile).abs().idxmin()
        r1 = trail_df.loc[idx1]
        route_nodes.append({
            "name": f"Mile {end_mile:.1f}",
            "type": "End",
            "nobo_mile": end_mile,
            "spur_miles": 0.0,
            "lat": r1["lat"],
            "lon": r1["lon"],
            "elevation_ft": r1["elevation_ft"],
        })

    route_df = pd.DataFrame(route_nodes)
    camp_stops_df = route_df.copy()

    with col_save:
        st.write("")
        st.write("")
        if len(route_df) >= 2:
            if st.button("💾 Save Active Itinerary", use_container_width=True):
                payload = {
                    "title": f"{route_df.iloc[0]['name']} → {route_df.iloc[-1]['name']}",
                    "start_date": str(start_date),
                    "start_mile": start_mile,
                    "end_mile": end_mile,
                    "stops": ordered_mid_labels,
                }
                save_itinerary_to_disk(payload)
                st.session_state.active_itinerary = payload
                st.toast("Itinerary saved!")

    if len(route_df) >= 2:
        stage_records = []
        for i in range(len(route_df) - 1):
            s_from = route_df.iloc[i]
            s_to = route_df.iloc[i + 1]
            leg_date = start_date + timedelta(days=i)

            morning_spur = float(s_from.get("spur_miles", 0.0))
            evening_spur = float(s_to.get("spur_miles", 0.0))

            leg = compute_segment_stats(
                trail_df,
                float(s_from["nobo_mile"]),
                float(s_to["nobo_mile"]),
                start_spur=morning_spur,
                end_spur=evening_spur,
                base_pace_mph=base_pace,
            )

            stage_records.append({
                "Day": f"Day {i + 1}",
                "Date": leg_date.strftime("%a, %b %d"),
                "Start": f"[{s_from['type']}] {s_from['name']} (Mi {s_from['nobo_mile']:.1f})",
                "Destination": f"[{s_to['type']}] {s_to['name']} (Mi {s_to['nobo_mile']:.1f})",
                "Trail Mi": leg["trail_miles"],
                "Spur Mi": leg["spur_miles"],
                "Total Mi": leg["total_miles"],
                "Gain (ft)": leg["gain_ft"],
                "Loss (ft)": leg["loss_ft"],
                "Est. Time": leg["est_hours"],
            })

        st.dataframe(
            pd.DataFrame(stage_records),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Trail Mi": st.column_config.NumberColumn(format="%.1f"),
                "Spur Mi": st.column_config.NumberColumn(format="%.2f"),
                "Total Mi": st.column_config.NumberColumn(format="%.1f"),
                "Gain (ft)": st.column_config.NumberColumn(format="%d ft"),
                "Loss (ft)": st.column_config.NumberColumn(format="%d ft"),
                "Est. Time": st.column_config.NumberColumn(format="%.1f hrs"),
            },
        )
else:
    st.subheader("🧭 Open-Ended Section Explorer")
    st.caption("Inspecting trail elevation, road crossings, and weather freely without fixed overnight stops.")


# -----------------------------------------------------------------------------
# ELEVATION PROFILE WITH OVERNIGHT CAMPS & BAILOUT ROAD CROSSINGS
# -----------------------------------------------------------------------------
st.subheader("📈 Elevation Profile & Corridor Waypoints")

plot_df = trail_df[(trail_df["nobo_mile"] >= low_m) & (trail_df["nobo_mile"] <= high_m)].copy()

if not plot_df.empty:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=plot_df["nobo_mile"],
            y=plot_df["elevation_ft"],
            mode="lines",
            name="AT Elevation",
            line=dict(color="#2e7d32", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(46, 125, 50, 0.16)",
            hovertemplate="<b>Mile %{x:.1f}</b><br>Elevation: %{y:,.0f} ft<extra></extra>",
        )
    )

    if not trailheads_df.empty:
        corridor_th = trailheads_df[
            (trailheads_df["nobo_mile"] >= low_m) & (trailheads_df["nobo_mile"] <= high_m)
        ]
        if not corridor_th.empty:
            fig.add_trace(
                go.Scatter(
                    x=corridor_th["nobo_mile"],
                    y=corridor_th["elevation_ft"],
                    mode="markers",
                    name="Roads & Parking",
                    text=corridor_th.apply(lambda r: f"[{r['type']}] {r['name']} (Mi {r['nobo_mile']:.1f})", axis=1),
                    hovertemplate="%{text}<extra></extra>",
                    marker=dict(size=8, color="#1565c0", symbol="diamond"),
                )
            )

    if not camp_stops_df.empty and len(camp_stops_df) >= 2:
        for idx, row in camp_stops_df.iterrows():
            mile_val = float(row["nobo_mile"])
            if idx == 0:
                label, color = f"Start: {row['name']}", "#1565c0"
            elif idx == len(camp_stops_df) - 1:
                label, color = f"Exit: {row['name']}", "#2e7d32"
            else:
                label, color = f"Night {idx}: {row['name']}", "#d84315"

            fig.add_vline(x=mile_val, line_width=1.6, line_dash="dash", line_color=color)
            fig.add_annotation(
                x=mile_val,
                y=plot_df["elevation_ft"].max(),
                text=label,
                showarrow=False,
                yshift=14 if idx % 2 == 0 else 28,
                font=dict(size=10, color=color),
                bgcolor="rgba(255,255,255,0.85)",
            )

    xaxis_cfg = dict(title="AT Mile Marker (NOBO)", showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    if end_mile < start_mile:
        xaxis_cfg["autorange"] = "reversed"

    fig.update_layout(
        height=430,
        margin=dict(l=15, r=15, t=45, b=85),
        xaxis=xaxis_cfg,
        yaxis=dict(title="Elevation (ft)", showgrid=True, gridcolor="rgba(0,0,0,0.08)"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# INTERACTIVE 2D TRAIL MAP (PLOTLY 6 SCATTERMAP)
# -----------------------------------------------------------------------------
if "lat" in plot_df.columns and "lon" in plot_df.columns and not plot_df.empty:
    with st.expander("🗺️ Interactive Trail Map (Shelters, Parking & Road Crossings)", expanded=True):
        map_fig = go.Figure()

        map_fig.add_trace(
            go.Scattermap(
                lat=plot_df["lat"],
                lon=plot_df["lon"],
                mode="lines",
                name="AT Route",
                line=dict(width=3, color="#2e7d32"),
                hoverinfo="skip",
            )
        )

        if not shelters_df.empty:
            s_sub = shelters_df[(shelters_df["nobo_mile"] >= low_m) & (shelters_df["nobo_mile"] <= high_m)]
            if not s_sub.empty:
                map_fig.add_trace(
                    go.Scattermap(
                        lat=s_sub["lat"],
                        lon=s_sub["lon"],
                        mode="markers",
                        name="Shelters",
                        marker=dict(size=10, color="#d84315"),
                        text=s_sub.apply(
                            lambda r: f"Shelter: {r['name']} (Mi {r['nobo_mile']:.1f}, Spur {r['spur_miles']:.2f} mi)",
                            axis=1,
                        ),
                        hoverinfo="text",
                    )
                )

        if not trailheads_df.empty:
            th_sub = trailheads_df[(trailheads_df["nobo_mile"] >= low_m) & (trailheads_df["nobo_mile"] <= high_m)]
            if not th_sub.empty:
                map_fig.add_trace(
                    go.Scattermap(
                        lat=th_sub["lat"],
                        lon=th_sub["lon"],
                        mode="markers",
                        name="Parking & Roads",
                        marker=dict(size=10, color="#1565c0"),
                        text=th_sub.apply(lambda r: f"{r['type']}: {r['name']} (Mi {r['nobo_mile']:.1f})", axis=1),
                        hoverinfo="text",
                    )
                )

        map_fig.update_layout(
            map=dict(
                style="open-street-map",
                center=dict(lat=float(plot_df["lat"].mean()), lon=float(plot_df["lon"].mean())),
                zoom=9.5,
            ),
            height=450,
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(255,255,255,0.85)",
            ),
        )
        st.plotly_chart(map_fig, use_container_width=True)


# -----------------------------------------------------------------------------
# OPEN-METEO WEATHER FORECAST
# -----------------------------------------------------------------------------
st.subheader("🌦️ Trail Weather Forecast (Open-Meteo)")

if not camp_stops_df.empty and len(camp_stops_df) >= 2:
    st.caption("Forecast matched to each overnight shelter and exit point by arrival date.")
    stops_to_forecast = camp_stops_df.iloc[1:].reset_index(drop=True)
    cols = st.columns(min(len(stops_to_forecast), 4))

    for i, row in stops_to_forecast.iterrows():
        target_dt = start_date + timedelta(days=i)
        fc = fetch_open_meteo_forecast(float(row["lat"]), float(row["lon"]), str(target_dt))
        with cols[i % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**Day {i + 1} · {target_dt.strftime('%b %d')}**")
                st.caption(f"[{row['type']}] {row['name']} ({int(row['elevation_ft']):,} ft)")
                if fc:
                    st.write(f"🌡️ High **{fc['high_f']:.0f}°F** / Low **{fc['low_f']:.0f}°F**")
                    st.write(f"🌧️ Precip: **{fc['precip_pct']}%** · 💨 Wind: **{fc['wind_mph']:.0f} mph**")
                    if not fc.get("available", True):
                        st.caption(fc.get("note", ""))
                else:
                    st.caption("Forecast unavailable.")
else:
    if not plot_df.empty and "lat" in plot_df.columns and "lon" in plot_df.columns:
        peak_row = plot_df.loc[plot_df["elevation_ft"].idxmax()]
        points = [
            ("Start Point", plot_df.iloc[0]),
            ("Highest Peak", peak_row),
            ("End Point", plot_df.iloc[-1]),
        ]
        cols = st.columns(3)
        for idx, (label, pt) in enumerate(points):
            fc = fetch_open_meteo_forecast(float(pt["lat"]), float(pt["lon"]), str(start_date))
            with cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{label}** (Mi {pt['nobo_mile']:.1f})")
                    st.caption(f"Elevation: {int(pt['elevation_ft']):,} ft")
                    if fc:
                        st.write(f"🌡️ High **{fc['high_f']:.0f}°F** / Low **{fc['low_f']:.0f}°F**")
                        st.write(f"🌧️ Precip: **{fc['precip_pct']}%** · 💨 Wind: **{fc['wind_mph']:.0f} mph**")
                    else:
                        st.caption("Forecast unavailable.")