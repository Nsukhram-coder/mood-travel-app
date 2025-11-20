import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, datetime
import io
import random

# =============================
# Helpers
# =============================

def load_data(uploaded_file: io.BytesIO | None = None) -> pd.DataFrame | None:
    """
    Load the hotel bookings dataset from a local CSV named 'hotel_bookings_raw.csv'.
    If not found, attempt to read from the uploaded_file provided by st.file_uploader.
    Returns a pandas DataFrame or None if unavailable.
    """
    df = None
    local_path = 'hotel_bookings_raw.csv'
    try:
        df = pd.read_csv(local_path)
    except Exception:
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.warning(f"Could not read uploaded CSV: {e}")
                return None
        else:
            st.warning("hotel_bookings_raw.csv not found. Upload a CSV in the sidebar to proceed.")
            return None

    # Normalize column names to snake_case-like for robustness (lowercase only to keep expected names)
    df.columns = [c.strip() for c in df.columns]

    expected_cols = {
        'hotel',
        'stays_in_weekend_nights',
        'stays_in_week_nights',
        'adr',
        'arrival_date_year',
        'arrival_date_month',
        'arrival_date_day_of_month',
        'reserved_room_type',
        'assigned_room_type',
        'customer_type',
        'market_segment',
        'meal'
    }

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        st.warning(f"Dataset is missing expected columns: {missing}. The app will still attempt to work with available data.")

    return df


def compute_nights(start: date | None, end: date | None) -> int:
    """Compute number of nights between start and end dates. Returns 0 if invalid."""
    if not start or not end:
        return 0
    try:
        delta = (end - start).days
        return max(0, int(delta))
    except Exception:
        return 0


def _safe_num(series: pd.Series) -> pd.Series:
    """Convert a series to numeric, coercing errors to NaN."""
    return pd.to_numeric(series, errors='coerce')


def filter_and_score(df: pd.DataFrame, user_inputs: dict) -> pd.DataFrame:
    """
    Given a dataframe and user_inputs, compute a match_score per row using simple rules.
    Returns the top 10 rows sorted by match_score descending.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    work = df.copy()

    # Ensure key numeric fields
    if 'stays_in_weekend_nights' in work.columns:
        work['stays_in_weekend_nights'] = _safe_num(work['stays_in_weekend_nights']).fillna(0)
    else:
        work['stays_in_weekend_nights'] = 0

    if 'stays_in_week_nights' in work.columns:
        work['stays_in_week_nights'] = _safe_num(work['stays_in_week_nights']).fillna(0)
    else:
        work['stays_in_week_nights'] = 0

    if 'adr' in work.columns:
        work['adr'] = _safe_num(work['adr']).fillna(0)
    else:
        work['adr'] = 0

    work['dataset_nights'] = work['stays_in_weekend_nights'] + work['stays_in_week_nights']
    work['match_score'] = 0

    moods = user_inputs.get('moods', []) or []
    budget = user_inputs.get('budget', None)
    user_nights = user_inputs.get('nights', 0)
    activity_level = user_inputs.get('activity_level', None)

    # MOOD MATCHING
    # Relaxing -> Resort Hotel
    if 'Relaxing' in moods and 'hotel' in work.columns:
        work.loc[work['hotel'].str.contains('Resort', case=False, na=False), 'match_score'] += 1

    # Adventurous -> High activity (simulate)
    # We'll create a simulated activity score: High if random threshold passes or if hotel is Resort (proxy for outdoor options)
    rng = np.random.RandomState(42)
    if 'sim_activity_level' not in work.columns:
        # Baseline probabilities by hotel type
        prob_high = np.where(work.get('hotel', pd.Series(['']*len(work))).str.contains('Resort', case=False, na=False), 0.6, 0.3)
        sim_vals = rng.rand(len(work))
        work['sim_activity_level'] = np.where(sim_vals < prob_high, 'High', np.where(sim_vals < (prob_high + 0.25), 'Medium', 'Low'))
    if 'Adventurous' in moods:
        work.loc[work['sim_activity_level'] == 'High', 'match_score'] += 1

    # Romantic -> couple-friendly (customer_type == 'Transient' as proxy)
    if 'Romantic' in moods and 'customer_type' in work.columns:
        work.loc[work['customer_type'].str.contains('Transient', case=False, na=False), 'match_score'] += 1

    # Family-Friendly -> customer_type == 'Family' OR presence of children columns > 0
    if 'Family-Friendly' in moods:
        cond_family = pd.Series(False, index=work.index)
        if 'customer_type' in work.columns:
            cond_family = cond_family | work['customer_type'].str.contains('Family', case=False, na=False)
        for child_col in ['children', 'babies']:
            if child_col in work.columns:
                cond_family = cond_family | (_safe_num(work[child_col]).fillna(0) > 0)
        work.loc[cond_family, 'match_score'] += 1

    # Cultural -> use City Hotel as proxy
    if 'Cultural' in moods and 'hotel' in work.columns:
        work.loc[work['hotel'].str.contains('City', case=False, na=False), 'match_score'] += 1

    # Nature -> favor Resort Hotel as proxy
    if 'Nature' in moods and 'hotel' in work.columns:
        work.loc[work['hotel'].str.contains('Resort', case=False, na=False), 'match_score'] += 1

    # BUDGET
    if budget is not None and 'adr' in work.columns:
        work.loc[work['adr'] <= float(budget), 'match_score'] += 1

    # LENGTH OF STAY
    if user_nights and user_nights > 0:
        diff = (work['dataset_nights'] - user_nights).abs()
        work.loc[diff <= 2, 'match_score'] += 1

    # ACTIVITY LEVEL mapping
    # Low -> Resort Hotel (quiet/spa proxy)
    # Medium -> City Hotel
    # High -> simulated high
    if activity_level:
        if activity_level == 'Low' and 'hotel' in work.columns:
            work.loc[work['hotel'].str.contains('Resort', case=False, na=False), 'match_score'] += 1
        elif activity_level == 'Medium' and 'hotel' in work.columns:
            work.loc[work['hotel'].str.contains('City', case=False, na=False), 'match_score'] += 1
        elif activity_level == 'High':
            work.loc[work['sim_activity_level'] == 'High', 'match_score'] += 1

    # Rank and select top 10
    sort_cols = ['match_score']
    ascending = [False]
    # Use ADR as a tiebreaker if present
    if 'adr' in work.columns:
        sort_cols.append('adr')
        ascending.append(True)

    work = work.sort_values(by=sort_cols, ascending=ascending)

    # Select a cleaned subset of columns for display
    display_cols = [c for c in [
        'hotel', 'dataset_nights', 'adr', 'reserved_room_type', 'assigned_room_type',
        'customer_type', 'market_segment', 'meal', 'arrival_date_year',
        'arrival_date_month', 'arrival_date_day_of_month', 'match_score'
    ] if c in work.columns]

    top = work[display_cols].head(10).reset_index(drop=True)
    return top


def render_recommendations(df: pd.DataFrame, premium_mode: bool, extra_inputs: dict) -> None:
    """Render recommendations in the main area. If premium_mode, show booking cards."""
    if df is None or df.empty:
        st.warning("No recommendations found. Try relaxing filters or uploading a different dataset.")
        return

    if not premium_mode:
        st.subheader("Top Recommendations")
        st.dataframe(df)
        return

    # Premium Mode Rendering
    st.subheader("Premium Booking Options (Simulation)")
    traveler_count = extra_inputs.get('traveler_count', 1)
    preferred_room = extra_inputs.get('preferred_room', None)
    nights = extra_inputs.get('nights', 0)

    if preferred_room:
        st.info(f"Filtering premium options by preferred room type: {preferred_room}")
        if 'reserved_room_type' in df.columns:
            df = df[df['reserved_room_type'] == preferred_room]
        elif 'assigned_room_type' in df.columns:
            df = df[df['assigned_room_type'] == preferred_room]
        if df.empty:
            st.warning("No results match the selected room type. Showing unfiltered options.")
            df = extra_inputs.get('unfiltered_df', df)

    for i, row in df.iterrows():
        hotel_name = row.get('hotel', 'Hotel')
        adr = float(row.get('adr', 0))
        rn_type = row.get('reserved_room_type', row.get('assigned_room_type', 'N/A'))
        nights_est = nights if nights and nights > 0 else int(row.get('dataset_nights', 1) or 1)
        total_cost = adr * nights_est * max(1, int(traveler_count))

        with st.container(border=True):
            st.markdown(f"### {hotel_name}")
            cols = st.columns(4)
            cols[0].metric("Nights", value=nights_est)
            cols[1].metric("Cost per Night (ADR)", value=f"${adr:,.2f}")
            cols[2].metric("Travelers", value=str(traveler_count))
            cols[3].metric("Estimated Total", value=f"${total_cost:,.2f}")
            st.caption(f"Room Type: {rn_type} | Match Score: {row.get('match_score', 0)}")

            with st.expander("Enter Payment Details (Simulation)"):
                cc_name = st.text_input(f"Name on Card (Hotel: {hotel_name})", key=f"cc_name_{i}")
                cc_num = st.text_input("Card Number", type="password", key=f"cc_num_{i}")
                cc_exp = st.text_input("Expiration (MM/YY)", key=f"cc_exp_{i}")
                cc_cvv = st.text_input("CVV", type="password", key=f"cc_cvv_{i}")

            if st.button("Book Now", key=f"book_{i}"):
                # Only simulate success; no real booking
                st.success(f"Booking completed for this hotel! ({hotel_name})")


# =============================
# Streamlit App
# =============================

def main():
    st.set_page_config(page_title="Mood-Based U.S. Travel Planner (Prototype)", layout="wide")
    st.title("Mood-Based U.S. Travel Planner (Prototype)")

    # Sidebar Inputs
    with st.sidebar:
        st.header("Trip Preferences")

        st.markdown("Upload dataset if not available locally:")
        uploaded = st.file_uploader("Upload hotel_bookings_raw.csv", type=["csv"])  # optional

        moods = st.multiselect(
            "Mood",
            options=["Relaxing", "Adventurous", "Romantic", "Family-Friendly", "Cultural", "Nature"],
            help="Choose how you want this trip to feel."
        )

        budget_str = st.text_input("Budget per night (USD)")
        budget_val = None
        if budget_str.strip():
            try:
                budget_val = float(budget_str)
            except Exception:
                st.warning("Budget could not be parsed. It will be ignored.")
                budget_val = None

        st.markdown("Length of Stay")
        col_a, col_b = st.columns(2)
        with col_a:
            start_date = st.date_input("Start Date", value=None)
        with col_b:
            end_date = st.date_input("End Date", value=None)
        nights = compute_nights(start_date, end_date)
        st.caption(f"Number of nights: {nights}")

        activity_level = st.selectbox("Activity Level", options=["Low", "Medium", "High"])

        premium_mode = st.checkbox("Enable Premium Booking Mode")

        # Load dataset after inputs available (for room type list)
        df = load_data(uploaded)

        preferred_room = None
        traveler_count = 1
        room_options = []
        if df is not None:
            if 'reserved_room_type' in df.columns:
                room_options = sorted([str(x) for x in pd.Series(df['reserved_room_type']).dropna().unique().tolist()])
            elif 'assigned_room_type' in df.columns:
                room_options = sorted([str(x) for x in pd.Series(df['assigned_room_type']).dropna().unique().tolist()])

        if premium_mode:
            traveler_count = st.number_input("Number of Travelers", min_value=1, max_value=20, value=1, step=1)
            if room_options:
                preferred_room = st.selectbox("Preferred Room Type", options=["(Any)"] + room_options)
                if preferred_room == "(Any)":
                    preferred_room = None
            else:
                st.caption("No room type columns found; skipping room type filter.")

        submit = st.button("Find Trips")

    # Main Area
    if submit:
        if df is None or df.empty:
            st.warning("Dataset is not available or empty. Please upload a valid CSV.")
            return

        user_inputs = {
            'moods': moods,
            'budget': budget_val,
            'nights': nights,
            'activity_level': activity_level,
        }

        results = filter_and_score(df, user_inputs)

        if results.empty:
            st.warning("No results matched your preferences.")
            return

        if premium_mode:
            extra = {
                'traveler_count': traveler_count,
                'preferred_room': preferred_room,
                'nights': nights,
                'unfiltered_df': results.copy(),
            }
            render_recommendations(results, premium_mode=True, extra_inputs=extra)
        else:
            render_recommendations(results, premium_mode=False, extra_inputs={})
    else:
        st.info("Set your preferences in the sidebar and click 'Find Trips' to see recommendations.")


if __name__ == "__main__":
    main()
