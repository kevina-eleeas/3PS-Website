"""
Provider Group Performance Auto-Report Generator
Accommodation BU — Traveloka
------------------------------------------------
Input : pandas DataFrame (property × date grain) from BigQuery
Output: self-contained HTML report saved to disk

Required columns:
  publish_date_utc7, provider_group, accom_id,
  obp_price_gap_vs_other_3ps, obp_price_gap_vs_direct,
  total_win, total_event, total_win_direct, total_event_direct,
  cnt_order, total_gbv, total_net_rev,
  num_search_mapped, num_search_routing_open, num_search_logging_avail,
  num_pre_book_failure, num_pre_book_overall

Optional:
  provider_hotel_id  — included in CSV downloads if present
"""

import json
import calendar
import pandas as pd
import numpy as np
from datetime import datetime, date
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_PATH    = "provider_performance_report.html"
SHIFT_THRESH   = 0.05
CORR_THRESH    = 0.4
TREND_PVAL     = 0.10

# Hotel-level flag thresholds
BAD_AVAIL_THRESH   = 0.50   # avail routing < 50%  → bad
HIGH_PB_THRESH     = 0.10   # pb error > 10%        → high
PRICE_LOSING_THRESH = 0.50  # price comp < 50%      → always losing

# Direct providers — everything else is 3PS
DIRECT_PROVIDERS = {"traveloka", "accor", "ihg", "hilton", "wanderlust"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num.div(den.replace(0, np.nan))


def classify_provider(name: str) -> str:
    if name and str(name).lower() in DIRECT_PROVIDERS:
        return "direct"
    return "3ps"


def _clean_for_json(obj):
    """Recursively replace NaN/inf with None for JSON serialisation."""
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_for_json(i) for i in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (date, datetime)):
        return str(obj)
    return obj


NUMERIC_COLS = [
    "cnt_order", "total_gbv", "total_net_rev",
    "obp_price_gap_vs_other_3ps", "obp_price_gap_vs_direct",
    "total_win", "total_event",
    "total_win_direct", "total_event_direct",
    "num_search_mapped", "num_search_routing_open", "num_search_logging_avail",
    "num_pre_book_failure", "num_pre_book_overall",
]


# ─────────────────────────────────────────────────────────────────────────────
# 2. PREP
# ─────────────────────────────────────────────────────────────────────────────

def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["publish_date_utc7"] = pd.to_datetime(df["publish_date_utc7"]).dt.date

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["avail_routing"]     = _safe_div(df["num_search_logging_avail"], df["num_search_routing_open"])
    df["avail_live"]        = _safe_div(df["num_search_logging_avail"], df["num_search_mapped"])
    df["pb_error_rate"]     = _safe_div(df["num_pre_book_failure"],     df["num_pre_book_overall"])
    df["price_comp_3ps"]    = _safe_div(df["total_win"],                df["total_event"])
    df["price_comp_direct"] = _safe_div(df["total_win_direct"],         df["total_event_direct"])

    df["_gap_3ps_w"]    = df["obp_price_gap_vs_other_3ps"] * df["total_event"]
    df["_gap_direct_w"] = df["obp_price_gap_vs_direct"]    * df["total_event_direct"]
    df["provider_type"] = df["provider_group"].apply(classify_provider)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. PROVIDER PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

def provider_performance(df: pd.DataFrame) -> pd.DataFrame:
    count_agg = (
        df.groupby("provider_group", dropna=False)
        .agg(
            total_orders  = ("cnt_order",                "sum"),
            total_gbv     = ("total_gbv",                "sum"),
            total_net_rev = ("total_net_rev",            "sum"),
            _win_3ps      = ("total_win",                "sum"),
            _event_3ps    = ("total_event",              "sum"),
            _win_direct   = ("total_win_direct",         "sum"),
            _event_direct = ("total_event_direct",       "sum"),
            _logging      = ("num_search_logging_avail", "sum"),
            _routing      = ("num_search_routing_open",  "sum"),
            _mapped       = ("num_search_mapped",        "sum"),
            _pb_fail      = ("num_pre_book_failure",     "sum"),
            _pb_total     = ("num_pre_book_overall",     "sum"),
            _gap_3ps_w    = ("_gap_3ps_w",               "sum"),
            _gap_direct_w = ("_gap_direct_w",            "sum"),
            num_properties = ("accom_id",                "nunique"),
            provider_type  = ("provider_type",           "first"),
        )
        .reset_index()
    )

    count_agg["avail_routing_rate"] = _safe_div(count_agg["_logging"],   count_agg["_routing"])
    count_agg["avail_live_rate"]    = _safe_div(count_agg["_logging"],   count_agg["_mapped"])
    count_agg["pb_error_rate"]      = _safe_div(count_agg["_pb_fail"],   count_agg["_pb_total"])
    count_agg["price_comp_3ps"]     = _safe_div(count_agg["_win_3ps"],   count_agg["_event_3ps"])
    count_agg["price_comp_direct"]  = _safe_div(count_agg["_win_direct"],count_agg["_event_direct"])
    count_agg["avg_price_gap_3ps"]  = _safe_div(count_agg["_gap_3ps_w"], count_agg["_event_3ps"])
    count_agg["avg_price_gap_direct"] = _safe_div(count_agg["_gap_direct_w"], count_agg["_event_direct"])
    count_agg["nr_margin"]          = _safe_div(count_agg["total_net_rev"], count_agg["total_gbv"])

    # Portfolio-wide shares
    total_gbv    = count_agg["total_gbv"].sum()
    total_orders = count_agg["total_orders"].sum()
    count_agg["gbv_share"]   = count_agg["total_gbv"]    / total_gbv    if total_gbv    else np.nan
    count_agg["order_share"] = count_agg["total_orders"] / total_orders if total_orders else np.nan

    # ── Segment-level shares (3PS vs Direct) ────────────────────────────────
    # Each provider's share WITHIN its own type (3PS vs Direct)
    for seg_type in ["3ps", "direct"]:
        mask       = count_agg["provider_type"] == seg_type
        seg_gbv    = count_agg.loc[mask, "total_gbv"].sum()
        seg_orders = count_agg.loc[mask, "total_orders"].sum()
        count_agg.loc[mask, "gbv_share_in_segment"]   = (
            count_agg.loc[mask, "total_gbv"]    / seg_gbv    if seg_gbv    else np.nan
        )
        count_agg.loc[mask, "order_share_in_segment"] = (
            count_agg.loc[mask, "total_orders"] / seg_orders if seg_orders else np.nan
        )

    agg = count_agg.drop(columns=[c for c in count_agg.columns if c.startswith("_")])
    return agg.sort_values("total_gbv", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 4. HOTEL-LEVEL FLAGS
# ─────────────────────────────────────────────────────────────────────────────

def hotel_flags(df: pd.DataFrame) -> dict:
    """
    Per-provider hotel-level flags:
      bad_avail    — avail_routing_rate < BAD_AVAIL_THRESH
      high_pb      — pb_error_rate > HIGH_PB_THRESH
      price_losing — price_comp_3ps < PRICE_LOSING_THRESH (only hotels with events)

    Each flag list: [{accom_id, [provider_hotel_id,] metric_value}, ...]
    Sorted worst-first for easy triage.
    """
    grp_cols = ["provider_group", "accom_id"]
    if "provider_hotel_id" in df.columns:
        grp_cols = ["provider_group", "accom_id", "provider_hotel_id"]

    hotel = (
        df.groupby(grp_cols, dropna=False)
        .agg(
            _logging   = ("num_search_logging_avail", "sum"),
            _routing   = ("num_search_routing_open",  "sum"),
            _mapped    = ("num_search_mapped",         "sum"),
            _pb_fail   = ("num_pre_book_failure",      "sum"),
            _pb_total  = ("num_pre_book_overall",      "sum"),
            _win_3ps   = ("total_win",                 "sum"),
            _event_3ps = ("total_event",               "sum"),
        )
        .reset_index()
    )

    hotel["avail_routing_rate"] = _safe_div(hotel["_logging"], hotel["_routing"])
    hotel["pb_error_rate"]      = _safe_div(hotel["_pb_fail"], hotel["_pb_total"])
    hotel["price_comp_3ps"]     = _safe_div(hotel["_win_3ps"], hotel["_event_3ps"])

    id_cols = ["accom_id"] + (["provider_hotel_id"] if "provider_hotel_id" in df.columns else [])

    result = {}
    for prov, grp in hotel.groupby("provider_group", dropna=False):
        key = str(prov) if pd.notna(prov) else "unknown"

        bad_avail = (
            grp[grp["avail_routing_rate"].notna() & (grp["avail_routing_rate"] < BAD_AVAIL_THRESH)]
            [id_cols + ["avail_routing_rate"]]
            .sort_values("avail_routing_rate")
            .copy()
        )
        bad_avail["avail_routing_rate"] = (bad_avail["avail_routing_rate"] * 100).round(1)
        bad_avail = bad_avail.rename(columns={"avail_routing_rate": "avail_routing_pct"})

        high_pb = (
            grp[grp["pb_error_rate"].notna() & (grp["pb_error_rate"] > HIGH_PB_THRESH)]
            [id_cols + ["pb_error_rate"]]
            .sort_values("pb_error_rate", ascending=False)
            .copy()
        )
        high_pb["pb_error_rate"] = (high_pb["pb_error_rate"] * 100).round(1)
        high_pb = high_pb.rename(columns={"pb_error_rate": "pb_error_pct"})

        price_losing = (
            grp[
                grp["price_comp_3ps"].notna() &
                (grp["price_comp_3ps"] < PRICE_LOSING_THRESH) &
                (grp["_event_3ps"] > 0)
            ]
            [id_cols + ["price_comp_3ps"]]
            .sort_values("price_comp_3ps")
            .copy()
        )
        price_losing["price_comp_3ps"] = (price_losing["price_comp_3ps"] * 100).round(1)
        price_losing = price_losing.rename(columns={"price_comp_3ps": "price_comp_3ps_pct"})

        result[key] = {
            "bad_avail":    bad_avail.where(pd.notnull(bad_avail), None).to_dict("records"),
            "high_pb":      high_pb.where(pd.notnull(high_pb), None).to_dict("records"),
            "price_losing": price_losing.where(pd.notnull(price_losing), None).to_dict("records"),
        }

    return result


# ─────────────────────────────────────────────────────────────────────────────
# 5. LLM PROVIDER SUMMARIES  (requires anthropic SDK)
# ─────────────────────────────────────────────────────────────────────────────

def generate_provider_summaries(perf: pd.DataFrame, flags: dict) -> dict:
    """
    Call Anthropic API once per provider to generate a structured summary.
    Returns {} if anthropic is not installed or API call fails.
    Install: pip install anthropic
    """
    try:
        import anthropic
        client = anthropic.Anthropic()
    except ImportError:
        print("⚠️  anthropic SDK not installed — skipping LLM summaries (pip install anthropic)")
        return {}
    except Exception as e:
        print(f"⚠️  Anthropic client init failed: {e} — skipping LLM summaries")
        return {}

    summaries = {}
    total = len(perf)

    for i, (_, row) in enumerate(perf.iterrows(), 1):
        prov  = str(row["provider_group"])
        ptype = str(row.get("provider_type", "3ps")).upper()
        flag  = flags.get(prov, {})

        def fmt(v, as_pct=False):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "N/A"
            return f"{v:.1%}" if as_pct else str(v)

        prompt = f"""You are a supply performance analyst at Traveloka, an OTA. Analyse this accommodation provider and return ONLY a JSON object — no markdown, no preamble.

Provider: {prov} ({ptype})
Properties: {fmt(row.get('num_properties'))}
GBV share (portfolio): {fmt(row.get('gbv_share'), True)}
Order share (in segment): {fmt(row.get('order_share_in_segment'), True)}
NR Margin: {fmt(row.get('nr_margin'), True)}
Avail Routing Rate: {fmt(row.get('avail_routing_rate'), True)}
Avail Live Rate: {fmt(row.get('avail_live_rate'), True)}
PB Error Rate: {fmt(row.get('pb_error_rate'), True)}
Price Comp vs 3PS (win rate): {fmt(row.get('price_comp_3ps'), True)}
Price Comp vs Direct (win rate): {fmt(row.get('price_comp_direct'), True)}
Avg Price Gap vs 3PS: {fmt(row.get('avg_price_gap_3ps'), True)}
Hotels with poor avail routing (<{BAD_AVAIL_THRESH:.0%}): {len(flag.get('bad_avail', []))}
Hotels with high PB error (>{HIGH_PB_THRESH:.0%}): {len(flag.get('high_pb', []))}
Hotels always losing on price (<{PRICE_LOSING_THRESH:.0%} win rate): {len(flag.get('price_losing', []))}

Return JSON with exactly these keys:
{{
  "summary": "<1 sentence overall verdict>",
  "strengths": ["<point 1>", "<point 2>"],
  "improvements": ["<point 1>", "<point 2>"],
  "risk_level": "low" | "medium" | "high"
}}"""

        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}]
            )
            text  = response.content[0].text.strip()
            clean = text.replace("```json", "").replace("```", "").strip()
            summaries[prov] = json.loads(clean)
            print(f"   [{i}/{total}] ✅ {prov}")
        except Exception as e:
            print(f"   [{i}/{total}] ⚠️  {prov}: {e}")
            summaries[prov] = {
                "summary": "Summary generation failed.",
                "strengths": [],
                "improvements": [],
                "risk_level": "medium",
            }

    return summaries


# ─────────────────────────────────────────────────────────────────────────────
# 6. DAILY SHARE / SHIFT DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def daily_share(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(["publish_date_utc7", "provider_group"])
        ["total_gbv"].sum().reset_index()
    )
    day_total = daily.groupby("publish_date_utc7")["total_gbv"].transform("sum")
    daily["gbv_share"] = daily["total_gbv"] / day_total
    return daily


def detect_shifts(daily: pd.DataFrame, threshold=SHIFT_THRESH, pval=TREND_PVAL) -> list:
    results = []
    dates = sorted(daily["publish_date_utc7"].unique())
    if len(dates) < 3:
        return results

    date_idx = {d: i for i, d in enumerate(dates)}

    for provider, grp in daily.groupby("provider_group"):
        grp = grp.sort_values("publish_date_utc7")
        xi  = grp["publish_date_utc7"].map(date_idx).values
        yi  = grp["gbv_share"].values
        if len(xi) < 3 or np.isnan(yi).all():
            continue
        slope, _, r, p, _ = stats.linregress(xi, yi)
        delta = slope * (len(dates) - 1)
        if abs(delta) >= threshold and p <= pval:
            results.append({
                "provider_group": provider,
                "direction":   "▲ INCREASING" if slope > 0 else "▼ DECREASING",
                "share_swing": delta,
                "p_value":     p,
                "r_squared":   r ** 2,
                "start_share": float(grp["gbv_share"].iloc[0]),
                "end_share":   float(grp["gbv_share"].iloc[-1]),
            })

    results.sort(key=lambda x: abs(x["share_swing"]), reverse=True)
    return results


def detect_shift_pairs(shifts: list) -> list:
    rising  = [s for s in shifts if s["share_swing"] > 0]
    falling = [s for s in shifts if s["share_swing"] < 0]
    pairs = []
    for f in falling:
        for r in rising:
            pairs.append(
                f"<b>{f['provider_group']}</b> is losing share "
                f"(<span class='neg'>{f['share_swing']:+.1%}</span>) while "
                f"<b>{r['provider_group']}</b> is gaining "
                f"(<span class='pos'>{r['share_swing']:+.1%}</span>) — "
                f"possible production shift."
            )
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# 7. CORRELATION IMPACT
# ─────────────────────────────────────────────────────────────────────────────

def impact_analysis(df: pd.DataFrame) -> list:
    agg = (
        df.groupby(["publish_date_utc7", "provider_group"])
        .agg(
            orders        = ("cnt_order",     "sum"),
            gbv           = ("total_gbv",     "sum"),
            avail_routing = ("avail_routing", "mean"),
            avail_live    = ("avail_live",    "mean"),
            pb_error_rate = ("pb_error_rate", "mean"),
        )
        .reset_index()
        .dropna(subset=["orders"])
    )

    drivers  = ["avail_routing", "avail_live", "pb_error_rate"]
    outcomes = ["orders", "gbv"]
    d_labels = {"avail_routing": "Avail Routing", "avail_live": "Avail Live",
                "pb_error_rate": "PB Error Rate"}
    o_labels = {"orders": "Order Count", "gbv": "GBV"}

    findings = []
    for d in drivers:
        for o in outcomes:
            sub = agg[[d, o]].dropna()
            if len(sub) < 5:
                continue
            r, p = stats.pearsonr(sub[d], sub[o])
            if abs(r) >= CORR_THRESH and p <= TREND_PVAL:
                direction = "positive" if r > 0 else "negative"
                strength  = "strong" if abs(r) >= 0.7 else "moderate"
                findings.append({
                    "driver": d_labels[d], "outcome": o_labels[o],
                    "r": r, "p": p, "direction": direction, "strength": strength,
                    "narrative": (
                        f"<b>{d_labels[d]}</b> shows a {strength} {direction} correlation "
                        f"with <b>{o_labels[o]}</b> (r={r:.2f}, p={p:.3f}). "
                        + (f"A drop in {d_labels[d]} likely suppresses {o_labels[o]}."
                           if r > 0 else
                           f"Higher {d_labels[d]} is associated with lower {o_labels[o]}.")
                    )
                })
    findings.sort(key=lambda x: abs(x["r"]), reverse=True)
    return findings


# ─────────────────────────────────────────────────────────────────────────────
# 8. ADDITIONAL INSIGHTS (portfolio-wide)
# ─────────────────────────────────────────────────────────────────────────────

def additional_insights(df: pd.DataFrame, perf: pd.DataFrame) -> list:
    insights = []

    # Dark properties
    dark = df[df["avail_routing"] == 0]["accom_id"].nunique()
    total_props = df["accom_id"].nunique()
    if dark > 0:
        insights.append(
            f"<b>{dark:,} / {total_props:,} properties ({dark/total_props:.1%})</b> "
            f"have 0% avail routing — fully dark, zero sellable inventory."
        )

    # High PB error providers
    high_err = perf[perf["pb_error_rate"] > 0.10].sort_values("pb_error_rate", ascending=False)
    for _, row in high_err.iterrows():
        insights.append(
            f"<b>{row['provider_group']}</b> has a high PB error rate of "
            f"<span class='neg'>{row['pb_error_rate']:.1%}</span> — "
            f"may be suppressing bookable inventory."
        )

    # Best price comp vs 3PS
    best_comp = perf.dropna(subset=["price_comp_3ps"]).sort_values("price_comp_3ps", ascending=False).head(3)
    if not best_comp.empty:
        names = ", ".join(f"<b>{r}</b>" for r in best_comp["provider_group"])
        insights.append(
            f"Most price-competitive vs other 3PS: {names} "
            f"(win rate {best_comp['price_comp_3ps'].iloc[0]:.1%} – "
            f"{best_comp['price_comp_3ps'].iloc[-1]:.1%})."
        )

    # Beating direct
    beats_direct = perf[
        perf["price_comp_direct"].notna() & (perf["price_comp_direct"] > 0.5)
    ].sort_values("price_comp_direct", ascending=False)
    if not beats_direct.empty:
        names = ", ".join(
            f"<b>{r['provider_group']}</b> ({r['price_comp_direct']:.1%})"
            for _, r in beats_direct.iterrows()
        )
        insights.append(f"Providers consistently cheaper than direct rate: {names}.")

    # Routing–live gap
    perf2 = perf.dropna(subset=["avail_routing_rate", "avail_live_rate"])
    gap = perf2[perf2["avail_routing_rate"] - perf2["avail_live_rate"] > 0.15]
    for _, row in gap.iterrows():
        insights.append(
            f"<b>{row['provider_group']}</b>: avail routing "
            f"({row['avail_routing_rate']:.1%}) significantly higher than avail live "
            f"({row['avail_live_rate']:.1%}) — inventory is routed but not live/bookable."
        )

    return insights


# ─────────────────────────────────────────────────────────────────────────────
# 9. TREND JSON
# ─────────────────────────────────────────────────────────────────────────────

def build_trend_json(df: pd.DataFrame) -> str:
    daily = (
        df.groupby(["publish_date_utc7", "provider_group"], dropna=False)
        .agg(
            gbv          = ("total_gbv",                "sum"),
            orders       = ("cnt_order",                "sum"),
            net_rev      = ("total_net_rev",            "sum"),
            logging      = ("num_search_logging_avail", "sum"),
            routing      = ("num_search_routing_open",  "sum"),
            mapped       = ("num_search_mapped",        "sum"),
            pb_fail      = ("num_pre_book_failure",     "sum"),
            pb_total     = ("num_pre_book_overall",     "sum"),
            win_3ps      = ("total_win",                "sum"),
            event_3ps    = ("total_event",              "sum"),
            win_direct   = ("total_win_direct",         "sum"),
            event_direct = ("total_event_direct",       "sum"),
            gap_3ps_w    = ("_gap_3ps_w",               "sum"),
            gap_direct_w = ("_gap_direct_w",            "sum"),
        )
        .reset_index()
    )
    daily["publish_date_utc7"] = daily["publish_date_utc7"].astype(str)

    FIELDS = ["gbv","orders","net_rev","logging","routing","mapped","pb_fail","pb_total",
              "win_3ps","event_3ps","win_direct","event_direct","gap_3ps_w","gap_direct_w"]

    result = {}
    for row in daily.to_dict("records"):
        prov = str(row["provider_group"]) if pd.notna(row["provider_group"]) else "unknown"
        if prov not in result:
            result[prov] = []
        entry = {"date": row["publish_date_utc7"]}
        for f in FIELDS:
            v = row.get(f)
            entry[f] = None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
        result[prov].append(entry)

    for prov in result:
        result[prov].sort(key=lambda x: x["date"])

    return json.dumps(result)


# ─────────────────────────────────────────────────────────────────────────────
# 10. PERIOD COMPARISON JSON  (WoW / MoM / YoY)
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison_json(df: pd.DataFrame) -> str:
    """
    Per-provider WoW / MoM / YoY period comparisons.
    Uses the latest date present in the dataset as reference ("today").

    WoW  : last 7 days vs the 7 days before that
    MoM  : day-1 to day-N of current month vs same range of previous month
           e.g. Apr 1-15 vs Mar 1-15
    YoY  : Jan 1 to latest date of current year vs same date range of previous year
           e.g. Jan 1 – Apr 15 2026 vs Jan 1 – Apr 15 2025

    Each period includes:
      current / prev  — aggregate KPIs (gbv, orders, avail rates, pb error, price comp)
      pct             — % change current vs prev for each metric
      curr_series / prev_series — daily raw counts aligned by day_idx for overlay charts
      curr_label / prev_label  — human-readable period labels
    """
    RAW = ["gbv","orders","logging","routing","mapped",
           "pb_fail","pb_total","win_3ps","event_3ps","win_direct","event_direct"]

    daily = (
        df.groupby(["publish_date_utc7", "provider_group"], dropna=False)
        .agg(
            gbv          = ("total_gbv",                "sum"),
            orders       = ("cnt_order",                "sum"),
            logging      = ("num_search_logging_avail", "sum"),
            routing      = ("num_search_routing_open",  "sum"),
            mapped       = ("num_search_mapped",        "sum"),
            pb_fail      = ("num_pre_book_failure",     "sum"),
            pb_total     = ("num_pre_book_overall",     "sum"),
            win_3ps      = ("total_win",                "sum"),
            event_3ps    = ("total_event",              "sum"),
            win_direct   = ("total_win_direct",         "sum"),
            event_direct = ("total_event_direct",       "sum"),
        )
        .reset_index()
    )
    daily["publish_date_utc7"] = pd.to_datetime(daily["publish_date_utc7"])

    max_date = daily["publish_date_utc7"].max()

    def _agg(sub):
        if sub.empty:
            return None
        s = {f: float(sub[f].sum()) for f in RAW}
        s["avail_routing_rate"] = s["logging"] / s["routing"]  if s["routing"]   > 0 else None
        s["avail_live_rate"]    = s["logging"] / s["mapped"]   if s["mapped"]    > 0 else None
        s["pb_error_rate"]      = s["pb_fail"] / s["pb_total"] if s["pb_total"]  > 0 else None
        s["price_comp_3ps"]     = s["win_3ps"] / s["event_3ps"] if s["event_3ps"] > 0 else None
        return s

    def _slice(prov_df, start, end):
        mask = (prov_df["publish_date_utc7"] >= pd.Timestamp(start)) & \
               (prov_df["publish_date_utc7"] <= pd.Timestamp(end))
        return prov_df[mask]

    def _series(prov_df, start, end):
        sub = _slice(prov_df, start, end).sort_values("publish_date_utc7")
        rows = []
        for i, (_, row) in enumerate(sub.iterrows(), 1):
            entry = {"day_idx": i, "date": str(row["publish_date_utc7"].date())}
            for f in RAW:
                v = row.get(f)
                entry[f] = None if pd.isna(v) else float(v)
            rows.append(entry)
        return rows

    def _pct(curr, prev, key):
        c = curr.get(key) if curr else None
        p = prev.get(key) if prev else None
        if c is None or p is None or p == 0:
            return None
        return (c - p) / abs(p)

    METRICS = ["gbv","orders","avail_routing_rate","avail_live_rate","pb_error_rate","price_comp_3ps"]

    def _build(prov_df, cs, ce, ps, pe, cl, pl):
        curr_agg = _agg(_slice(prov_df, cs, ce))
        prev_agg = _agg(_slice(prov_df, ps, pe))
        return {
            "curr_label":   cl,
            "prev_label":   pl,
            "current":      _clean_for_json(curr_agg),
            "prev":         _clean_for_json(prev_agg),
            "pct":          _clean_for_json({m: _pct(curr_agg, prev_agg, m) for m in METRICS}),
            "curr_series":  _clean_for_json(_series(prov_df, cs, ce)),
            "prev_series":  _clean_for_json(_series(prov_df, ps, pe)),
        }

    result = {}
    for prov, prov_df in daily.groupby("provider_group", dropna=False):
        key = str(prov) if pd.notna(prov) else "unknown"

        # ── WoW ──────────────────────────────────────────────────────────────
        w_ce = max_date
        w_cs = max_date - pd.Timedelta(days=6)
        w_pe = w_cs    - pd.Timedelta(days=1)
        w_ps = w_pe    - pd.Timedelta(days=6)

        # ── MoM  (1 to day-N of current month vs same range prev month) ──────
        m_ce = max_date
        m_cs = max_date.replace(day=1)
        day_n = max_date.day
        prev_m = max_date.month - 1 if max_date.month > 1 else 12
        prev_y = max_date.year      if max_date.month > 1 else max_date.year - 1
        max_day_prev = calendar.monthrange(prev_y, prev_m)[1]
        m_ps = pd.Timestamp(prev_y, prev_m, 1)
        m_pe = pd.Timestamp(prev_y, prev_m, min(day_n, max_day_prev))

        # ── YoY  (Jan 1 – latest date this year vs same period last year) ────
        y_ce = max_date
        y_cs = pd.Timestamp(max_date.year, 1, 1)
        y_ps = pd.Timestamp(max_date.year - 1, 1, 1)
        # Handle Feb 29 edge case
        try:
            y_pe = pd.Timestamp(max_date.year - 1, max_date.month, max_date.day)
        except ValueError:
            y_pe = pd.Timestamp(max_date.year - 1, max_date.month,
                                calendar.monthrange(max_date.year - 1, max_date.month)[1])

        result[key] = {
            "wow": _build(prov_df, w_cs, w_ce, w_ps, w_pe,
                          f"{w_cs.strftime('%b %d')}–{w_ce.strftime('%b %d, %Y')}",
                          f"{w_ps.strftime('%b %d')}–{w_pe.strftime('%b %d, %Y')}"),
            "mom": _build(prov_df, m_cs, m_ce, m_ps, m_pe,
                          f"{m_cs.strftime('%b %d')}–{m_ce.strftime('%b %d, %Y')}",
                          f"{m_ps.strftime('%b %d')}–{m_pe.strftime('%b %d, %Y')}"),
            "yoy": _build(prov_df, y_cs, y_ce, y_ps, y_pe,
                          f"{y_cs.strftime('%b %d')}–{y_ce.strftime('%b %d, %Y')}",
                          f"{y_ps.strftime('%b %d')}–{y_pe.strftime('%b %d, %Y')}"),
        }

    return json.dumps(result)


# ─────────────────────────────────────────────────────────────────────────────
# 11. FORMAT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def pct(v, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    return f"{v:.{d}%}"

def num(v, d=0):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    return f"{v:,.{d}f}"

def currency(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    if abs(v) >= 1e9: return f"{v/1e9:.1f}B"
    if abs(v) >= 1e6: return f"{v/1e6:.1f}M"
    if abs(v) >= 1e3: return f"{v/1e3:.1f}K"
    return f"{v:.0f}"

def badge_shift(direction):
    cls = "badge-up" if "INCREAS" in direction else "badge-down"
    return f'<span class="badge {cls}">{direction}</span>'


# ─────────────────────────────────────────────────────────────────────────────
# 11. HTML RENDER
# ─────────────────────────────────────────────────────────────────────────────

def render_html(df, perf, daily, shifts, pairs, impacts, insights,
                trend_json, flags_json, summaries_json, comparison_json) -> str:

    date_range = f"{df['publish_date_utc7'].min()} → {df['publish_date_utc7'].max()}"
    generated  = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── Segment totals ────────────────────────────────────────────────────────
    seg = perf.groupby("provider_type").agg(
        gbv    = ("total_gbv",    "sum"),
        orders = ("total_orders", "sum"),
    ).to_dict("index")

    total_gbv_all    = perf["total_gbv"].sum()
    total_orders_all = perf["total_orders"].sum()

    seg_gbv_pct = lambda t: pct(seg.get(t,{}).get("gbv",0)/total_gbv_all) if total_gbv_all else "—"
    seg_ord_pct = lambda t: pct(seg.get(t,{}).get("orders",0)/total_orders_all) if total_orders_all else "—"

    tvlk_row       = perf[perf["provider_group"].str.lower() == "traveloka"]
    tvlk_ord_pct   = pct(float(tvlk_row["order_share"].iloc[0])) if not tvlk_row.empty else "—"

    avail_live_overall = (
        df["num_search_logging_avail"].sum() / df["num_search_mapped"].sum()
        if df["num_search_mapped"].sum() else np.nan
    )
    avail_live_cls = "pos" if (not pd.isna(avail_live_overall)) and avail_live_overall >= 0.7 else "neg"

    # ── Performance table rows ────────────────────────────────────────────────
    perf_rows = ""
    for i, (_, r) in enumerate(perf.iterrows(), 1):
        rank_cls = "rank-top" if i <= 3 else ""
        type_cls = "badge-direct" if r["provider_type"] == "direct" else "badge-3ps"
        type_lbl = "DIRECT" if r["provider_type"] == "direct" else "3PS"
        ar = r.get("avail_routing_rate"); av = r.get("avail_live_rate"); pb = r.get("pb_error_rate")
        av_cls = "pos" if (not pd.isna(ar) if ar is not None else False) and ar >= 0.7 else "neg"
        pb_cls = "neg" if (not pd.isna(pb) if pb is not None else False) and pb > 0.10 else ""
        seg_ord_share = r.get("order_share_in_segment")
        seg_lbl = "in 3PS" if r["provider_type"] == "3ps" else "in Direct"
        perf_rows += f"""
        <tr class="{rank_cls}">
          <td class="rank">#{i}</td>
          <td><b>{r['provider_group']}</b></td>
          <td><span class="badge {type_cls}">{type_lbl}</span></td>
          <td class="num">{num(r['num_properties'])}</td>
          <td class="num">{currency(r['total_gbv'])}</td>
          <td class="num">{pct(r.get('gbv_share'))}</td>
          <td class="num">{num(r['total_orders'])}</td>
          <td class="num" title="Order share {seg_lbl}">{pct(seg_ord_share)} <span style="font-size:9px;color:#64748b">{seg_lbl}</span></td>
          <td class="num {av_cls}">{pct(ar)}</td>
          <td class="num {av_cls}">{pct(av)}</td>
          <td class="num {pb_cls}">{pct(pb)}</td>
          <td class="num">{pct(r.get('price_comp_3ps'))}</td>
          <td class="num">{pct(r.get('price_comp_direct'))}</td>
          <td class="num">{pct(r.get('nr_margin'))}</td>
        </tr>"""

    # ── Shift table ───────────────────────────────────────────────────────────
    if shifts:
        shift_rows_html = "".join(f"""
        <tr>
          <td><b>{s['provider_group']}</b></td>
          <td>{badge_shift(s['direction'])}</td>
          <td class="num">{pct(s['start_share'])}</td>
          <td class="num">{pct(s['end_share'])}</td>
          <td class="num"><b>{s['share_swing']:+.1%}</b></td>
          <td class="num">{s['r_squared']:.2f}</td>
          <td class="num">{s['p_value']:.3f}</td>
        </tr>""" for s in shifts)
        shift_html = f"""<div style="overflow-x:auto"><table>
          <thead><tr>
            <th>Provider</th><th>Direction</th>
            <th>Start Share</th><th>End Share</th>
            <th>Δ Share</th><th>R²</th><th>p-value</th>
          </tr></thead>
          <tbody>{shift_rows_html}</tbody>
        </table></div>"""
    else:
        shift_html = '<p class="no-data">No statistically significant shifts detected (need ≥3 days &amp; ≥5pp swing).</p>'

    pair_callouts = "".join(
        f'<div class="callout shift-callout">⚠️ {p}</div>' for p in pairs
    )

    # ── Impact cards ──────────────────────────────────────────────────────────
    impact_cards = "".join(
        f'<div class="impact-card {"impact-pos" if i["direction"]=="positive" else "impact-neg"}">'
        f'{i["narrative"]}</div>'
        for i in impacts
    ) or '<p class="no-data">Insufficient data (need ≥5 provider-day observations).</p>'

    # ── Insights ──────────────────────────────────────────────────────────────
    insight_items = "".join(f"<li>{i}</li>" for i in insights) if insights else "<li>No additional flags.</li>"

    # ── Provider checkboxes ───────────────────────────────────────────────────
    top5_3ps = set(perf[perf["provider_type"] == "3ps"].head(5)["provider_group"].tolist())
    provider_checkboxes = ""
    for _, r in perf.iterrows():
        pg   = r["provider_group"]
        chk  = "checked" if pg in top5_3ps else ""
        tcls = "prov-direct" if r["provider_type"] == "direct" else "prov-3ps"
        type_badge = "D" if r["provider_type"] == "direct" else "3"
        provider_checkboxes += (
            f'<label class="prov-label {tcls}">'
            f'<input type="checkbox" class="prov-check" value="{pg}" {chk}>'
            f'<span class="prov-dot"></span>'
            f'{pg} <span class="prov-type-mini">{type_badge}</span>'
            f'</label>\n'
        )

    # ── Provider dropdown ─────────────────────────────────────────────────────
    provider_options = "\n".join(
        f'<option value="{r["provider_group"]}">'
        f'{r["provider_group"]} ({r["provider_type"].upper()})</option>'
        for _, r in perf.iterrows()
    )

    # ── Serialise perf + shifts for JS (used by Provider Detail & Analysis tabs)
    perf_cols = [
        "provider_group", "provider_type", "total_gbv", "total_orders", "total_net_rev",
        "num_properties", "gbv_share", "order_share", "gbv_share_in_segment",
        "order_share_in_segment", "avail_routing_rate", "avail_live_rate", "pb_error_rate",
        "price_comp_3ps", "price_comp_direct", "avg_price_gap_3ps", "avg_price_gap_direct",
        "nr_margin",
    ]
    perf_export = perf[[c for c in perf_cols if c in perf.columns]].copy()
    perf_export = perf_export.where(pd.notnull(perf_export), None)
    perf_json   = json.dumps(_clean_for_json(perf_export.to_dict("records")))
    shifts_json = json.dumps(_clean_for_json(shifts))

    html = _HTML_TEMPLATE
    replacements = {
        "__DATE_RANGE__":          date_range,
        "__GENERATED__":           generated,
        "__TOTAL_GBV__":           currency(total_gbv_all),
        "__TOTAL_ORDERS__":        num(total_orders_all),
        "__NUM_PROVIDERS__":       str(len(perf)),
        "__NUM_PROPERTIES__":      num(df["accom_id"].nunique()),
        "__3PS_GBV_SHARE__":       seg_gbv_pct("3ps"),
        "__DIRECT_GBV_SHARE__":    seg_gbv_pct("direct"),
        "__3PS_ORDER_SHARE__":     seg_ord_pct("3ps"),
        "__TVLK_ORDER_SHARE__":    tvlk_ord_pct,
        "__AVAIL_LIVE__":          pct(avail_live_overall),
        "__AVAIL_LIVE_CLS__":      avail_live_cls,
        "__SHIFTS_COUNT__":        str(len(shifts)),
        "__SHIFTS_CLS__":          "neg" if shifts else "pos",
        "__PERF_ROWS__":           perf_rows,
        "__SHIFT_HTML__":          shift_html,
        "__SHIFT_PAIRS__":         pair_callouts,
        "__IMPACT_CARDS__":        impact_cards,
        "__INSIGHT_ITEMS__":       insight_items,
        "__PROVIDER_CHECKBOXES__": provider_checkboxes,
        "__PROVIDER_OPTIONS__":    provider_options,
        "__TREND_JSON__":          trend_json,
        "__PERF_JSON__":           perf_json,
        "__SHIFTS_JSON__":         shifts_json,
        "__FLAGS_JSON__":          flags_json,
        "__SUMMARIES_JSON__":      summaries_json,
        "__COMPARISON_JSON__":     comparison_json,
        "__SHIFT_THRESH__":        f"{SHIFT_THRESH:.0%}",
        "__CORR_THRESH__":         str(CORR_THRESH),
        "__TREND_PVAL__":          str(TREND_PVAL),
        "__BAD_AVAIL_THRESH__":    f"{BAD_AVAIL_THRESH:.0%}",
        "__HIGH_PB_THRESH__":      f"{HIGH_PB_THRESH:.0%}",
        "__PRICE_LOSING_THRESH__": f"{PRICE_LOSING_THRESH:.0%}",
    }
    for k, v in replacements.items():
        html = html.replace(k, v)
    return html


# ─────────────────────────────────────────────────────────────────────────────
# 12. HTML TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Provider Performance Report</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
:root {
  --bg:#0d0f14; --surface:#151821; --border:#252a38;
  --text:#e2e8f0; --muted:#64748b;
  --accent:#3b82f6; --cyan:#06b6d4; --pos:#22c55e; --neg:#f43f5e; --warn:#f59e0b;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'IBM Plex Sans',sans-serif;background:var(--bg);color:var(--text);font-size:14px;line-height:1.6}

/* HEADER */
.header{background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 50%,#0f172a 100%);border-bottom:1px solid var(--border);padding:28px 48px 22px}
.header-meta{color:var(--muted);font-family:'IBM Plex Mono',monospace;font-size:11px;letter-spacing:.08em;margin-bottom:5px}
.header h1{font-size:24px;font-weight:700;letter-spacing:-.02em}
.header h1 span{color:var(--cyan)}
.header-sub{color:var(--muted);margin-top:3px;font-size:13px}

/* KPI STRIP */
.kpi-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:1px;background:var(--border);border-bottom:1px solid var(--border)}
.kpi-card{background:var(--surface);padding:14px 18px}
.kpi-label{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:3px}
.kpi-value{font-size:20px;font-weight:700;font-family:'IBM Plex Mono',monospace}
.kpi-value.accent{color:var(--cyan)} .kpi-value.pos{color:var(--pos)} .kpi-value.neg{color:var(--neg)}
.kpi-value.warn{color:var(--warn)}

/* TABS */
.tab-nav{display:flex;background:var(--surface);border-bottom:1px solid var(--border);padding:0 48px;position:sticky;top:0;z-index:100}
.tab-btn{background:none;border:none;color:var(--muted);font-family:'IBM Plex Sans',sans-serif;font-size:13px;font-weight:600;padding:13px 18px;cursor:pointer;border-bottom:2px solid transparent;transition:all .15s;letter-spacing:.02em}
.tab-btn:hover{color:var(--text)} .tab-btn.active{color:var(--cyan);border-bottom-color:var(--cyan)}
.tab-pane{display:none;padding:32px 48px;max-width:1500px} .tab-pane.active{display:block}

/* SECTIONS */
section{margin-bottom:40px}
h2{font-size:15px;font-weight:600;margin-bottom:16px;padding-bottom:9px;border-bottom:1px solid var(--border)}
h2 .label{color:var(--cyan);font-family:'IBM Plex Mono',monospace;font-size:10px;margin-left:8px;font-weight:400}

/* TABLES */
table{width:100%;border-collapse:collapse;font-size:12px}
thead th{background:#1a1f2e;color:var(--muted);font-weight:600;font-size:10px;text-transform:uppercase;letter-spacing:.06em;padding:9px 11px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}
tbody tr{border-bottom:1px solid var(--border);transition:background .12s} tbody tr:hover{background:#1a1f2e}
tbody td{padding:9px 11px}
td.num{font-family:'IBM Plex Mono',monospace;text-align:right}
td.rank{font-family:'IBM Plex Mono',monospace;color:var(--muted);font-size:11px}
td.pos{color:var(--pos);font-weight:600} td.neg{color:var(--neg);font-weight:600}
tr.rank-top td:nth-child(2){color:var(--cyan)}

/* BADGES */
.badge{display:inline-block;padding:2px 7px;border-radius:4px;font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:600}
.badge-up{background:rgba(34,197,94,.15);color:var(--pos)} .badge-down{background:rgba(244,63,94,.15);color:var(--neg)}
.badge-3ps{background:rgba(6,182,212,.12);color:var(--cyan)} .badge-direct{background:rgba(245,158,11,.12);color:var(--warn)}

/* CALLOUTS */
.callout{background:rgba(59,130,246,.08);border-left:3px solid var(--accent);padding:11px 15px;margin-top:10px;border-radius:0 6px 6px 0;font-size:13px;line-height:1.7}
.shift-callout{border-color:var(--warn);background:rgba(245,158,11,.08)}

/* IMPACT / INSIGHTS */
.impact-card{padding:12px 16px;border-radius:6px;margin-bottom:10px;font-size:13px;line-height:1.7;border:1px solid transparent}
.impact-pos{background:rgba(34,197,94,.08);border-color:rgba(34,197,94,.2)}
.impact-neg{background:rgba(244,63,94,.08);border-color:rgba(244,63,94,.2)}
.insight-list{list-style:none}
.insight-list li{padding:10px 15px;border-left:2px solid var(--border);margin-bottom:7px;font-size:13px;line-height:1.7;background:var(--surface);border-radius:0 6px 6px 0}
.insight-list li:hover{border-left-color:var(--cyan)}

/* TREND TAB */
.trend-controls{display:flex;align-items:flex-start;gap:20px;margin-bottom:18px;flex-wrap:wrap}
.control-group{display:flex;flex-direction:column;gap:7px}
.control-label{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.pill-row{display:flex;gap:5px;flex-wrap:wrap}
.metric-pill,.gran-btn{background:var(--surface);border:1px solid var(--border);color:var(--muted);font-family:'IBM Plex Sans',sans-serif;font-size:11px;padding:4px 11px;border-radius:20px;cursor:pointer;transition:all .15s}
.metric-pill:hover,.gran-btn:hover{border-color:var(--cyan);color:var(--text)}
.metric-pill.active,.gran-btn.active{background:rgba(6,182,212,.15);border-color:var(--cyan);color:var(--cyan);font-weight:600}
.chart-wrap{position:relative;height:360px;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:18px}
.provider-filter{max-height:220px;overflow-y:auto;display:flex;flex-direction:column;gap:3px;min-width:170px;background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:9px}
.prov-filter-header{display:flex;gap:6px;margin-bottom:5px}
.prov-filter-header button{background:none;border:1px solid var(--border);color:var(--muted);font-size:10px;padding:2px 7px;border-radius:3px;cursor:pointer}
.prov-filter-header button:hover{color:var(--text)}
.prov-label{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--text);cursor:pointer;padding:2px 3px;border-radius:3px}
.prov-label:hover{background:rgba(255,255,255,.04)}
.prov-label input{accent-color:var(--cyan)}
.prov-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0}
.prov-type-mini{font-size:9px;font-family:'IBM Plex Mono',monospace;color:var(--muted);border:1px solid var(--border);padding:0 3px;border-radius:2px;margin-left:2px}

/* PROVIDER DETAIL */
.detail-header{display:flex;align-items:center;gap:12px;margin-bottom:20px;flex-wrap:wrap}
#provider-select{background:var(--surface);border:1px solid var(--border);color:var(--text);font-family:'IBM Plex Sans',sans-serif;font-size:14px;padding:8px 12px;border-radius:6px;min-width:240px}
.detail-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:1px;background:var(--border);border-radius:6px;overflow:hidden;margin-bottom:20px}
.detail-kpi{background:var(--surface);padding:13px 16px}

/* AI SUMMARY */
.summary-card{background:linear-gradient(135deg,rgba(59,130,246,.08) 0%,rgba(6,182,212,.05) 100%);border:1px solid rgba(59,130,246,.25);border-radius:8px;padding:18px 22px;margin-bottom:20px}
.summary-header{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:600;color:var(--cyan);text-transform:uppercase;letter-spacing:.08em;margin-bottom:12px}
.summary-text{font-size:13px;color:var(--text);margin-bottom:14px;line-height:1.7}
.summary-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.summary-label{font-size:10px;text-transform:uppercase;letter-spacing:.07em;font-weight:600;margin-bottom:7px}
.summary-label.pos-label{color:var(--pos)} .summary-label.neg-label{color:var(--neg)}
.summary-list{list-style:none}
.summary-list li{font-size:12px;padding:4px 0;border-bottom:1px solid var(--border);color:var(--text);line-height:1.6}
.summary-list li:last-child{border-bottom:none}
.risk-badge{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;border-radius:12px;font-size:11px;font-weight:600;font-family:'IBM Plex Mono',monospace;margin-left:8px}
.risk-low{background:rgba(34,197,94,.15);color:var(--pos)}
.risk-medium{background:rgba(245,158,11,.15);color:var(--warn)}
.risk-high{background:rgba(244,63,94,.15);color:var(--neg)}

/* MINI CHARTS */
.mini-chart-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:20px}
.mini-chart-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:13px}
.mini-chart-title{font-size:10px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin-bottom:9px}
.mini-chart-wrap{position:relative;height:110px}

/* HOTEL FLAGS */
.flags-section{margin-bottom:20px}
.flags-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:14px}
.flag-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:18px 20px}
.flag-count{font-size:32px;font-weight:700;font-family:'IBM Plex Mono',monospace;margin-bottom:6px}
.flag-count.flagged{color:var(--neg)} .flag-count.clear{color:var(--pos)}
.flag-label{font-size:12px;color:var(--muted);margin-bottom:14px;line-height:1.5}
.flag-sub{font-size:10px;color:var(--muted);margin-bottom:10px}
.dl-btn{background:rgba(59,130,246,.12);border:1px solid rgba(59,130,246,.3);color:var(--accent);font-family:'IBM Plex Sans',sans-serif;font-size:11px;padding:6px 14px;border-radius:5px;cursor:pointer;transition:all .15s;font-weight:600}
.dl-btn:hover{background:rgba(59,130,246,.22);border-color:var(--accent)}
.dl-btn:disabled{opacity:.35;cursor:not-allowed}

/* DETAIL DATE + GRAN CONTROLS */
.detail-controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 16px;margin-bottom:16px}
.detail-ctrl-label{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);white-space:nowrap}
.detail-date-input{background:var(--bg);border:1px solid var(--border);color:var(--text);font-family:'IBM Plex Mono',monospace;font-size:12px;padding:5px 9px;border-radius:5px;cursor:pointer}
.detail-date-input:focus{outline:none;border-color:var(--cyan)}
.detail-sep{color:var(--border);font-size:13px}
.detail-gran-pills{display:flex;gap:5px}
.detail-gran-btn{background:var(--bg);border:1px solid var(--border);color:var(--muted);font-family:'IBM Plex Sans',sans-serif;font-size:11px;padding:4px 12px;border-radius:16px;cursor:pointer;transition:all .15s}
.detail-gran-btn:hover{border-color:var(--cyan);color:var(--text)}
.detail-gran-btn.active{background:rgba(6,182,212,.15);border-color:var(--cyan);color:var(--cyan);font-weight:600}
.detail-preset-btns{display:flex;gap:5px}
.detail-preset{background:none;border:1px solid var(--border);color:var(--muted);font-size:10px;padding:3px 9px;border-radius:12px;cursor:pointer;font-family:'IBM Plex Sans',sans-serif;transition:all .15s}
.detail-preset:hover{border-color:var(--accent);color:var(--text)}

/* PERIOD COMPARISON */
.comp-section{margin-bottom:24px}
.comp-toggle{display:flex;gap:6px;margin-bottom:16px}
.comp-btn{background:var(--surface);border:1px solid var(--border);color:var(--muted);font-family:'IBM Plex Sans',sans-serif;font-size:12px;font-weight:600;padding:5px 16px;border-radius:20px;cursor:pointer;transition:all .15s}
.comp-btn:hover{border-color:var(--cyan);color:var(--text)}
.comp-btn.active{background:rgba(6,182,212,.15);border-color:var(--cyan);color:var(--cyan)}
.comp-period-labels{font-size:11px;color:var(--muted);font-family:'IBM Plex Mono',monospace;margin-bottom:14px;display:flex;gap:20px;align-items:center}
.comp-curr-dot{width:10px;height:3px;background:var(--cyan);display:inline-block;margin-right:4px;border-radius:2px}
.comp-prev-dot{width:10px;height:3px;background:var(--muted);display:inline-block;margin-right:4px;border-radius:2px;opacity:.6}
.comp-cards{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px}
.comp-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:13px 14px}
.comp-card-label{font-size:10px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin-bottom:8px}
.comp-card-curr{font-size:18px;font-weight:700;font-family:'IBM Plex Mono',monospace;margin-bottom:2px}
.comp-card-prev{font-size:11px;color:var(--muted);font-family:'IBM Plex Mono',monospace;margin-bottom:6px}
.comp-pct{font-size:12px;font-weight:700;font-family:'IBM Plex Mono',monospace;padding:2px 8px;border-radius:4px;display:inline-block}
.comp-pct.up{background:rgba(34,197,94,.15);color:var(--pos)}
.comp-pct.down{background:rgba(244,63,94,.15);color:var(--neg)}
.comp-pct.flat{background:rgba(100,116,139,.15);color:var(--muted)}
.comp-chart-controls{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.comp-metric-select{background:var(--surface);border:1px solid var(--border);color:var(--text);font-family:'IBM Plex Sans',sans-serif;font-size:12px;padding:5px 10px;border-radius:5px;cursor:pointer}
.comp-chart-wrap{position:relative;height:260px;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:16px}

/* MISC */
.pos{color:var(--pos);font-weight:600} .neg{color:var(--neg);font-weight:600}
.no-data{color:var(--muted);font-style:italic;font-size:13px}
.footer{border-top:1px solid var(--border);padding:14px 48px;color:var(--muted);font-size:11px;font-family:'IBM Plex Mono',monospace}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
</style>
</head>
<body>

<div class="header">
  <div class="header-meta">TRAVELOKA · ACCOMMODATION BU · 3PS PROVIDER PERFORMANCE</div>
  <h1>Provider Group <span>Performance Analysis</span></h1>
  <div class="header-sub">Period: __DATE_RANGE__ &nbsp;|&nbsp; Generated: __GENERATED__</div>
</div>

<div class="kpi-strip">
  <div class="kpi-card"><div class="kpi-label">Total GBV</div><div class="kpi-value accent">__TOTAL_GBV__</div></div>
  <div class="kpi-card"><div class="kpi-label">Total Orders</div><div class="kpi-value">__TOTAL_ORDERS__</div></div>
  <div class="kpi-card"><div class="kpi-label">3PS GBV Share</div><div class="kpi-value accent">__3PS_GBV_SHARE__</div></div>
  <div class="kpi-card"><div class="kpi-label">Direct GBV Share</div><div class="kpi-value warn">__DIRECT_GBV_SHARE__</div></div>
  <div class="kpi-card"><div class="kpi-label">3PS Order Share</div><div class="kpi-value accent">__3PS_ORDER_SHARE__</div></div>
  <div class="kpi-card"><div class="kpi-label">Traveloka Order Share</div><div class="kpi-value warn">__TVLK_ORDER_SHARE__</div></div>
  <div class="kpi-card"><div class="kpi-label">Avail Live (Overall)</div><div class="kpi-value __AVAIL_LIVE_CLS__">__AVAIL_LIVE__</div></div>
  <div class="kpi-card"><div class="kpi-label">Provider Groups</div><div class="kpi-value">__NUM_PROVIDERS__</div></div>
  <div class="kpi-card"><div class="kpi-label">Properties</div><div class="kpi-value">__NUM_PROPERTIES__</div></div>
  <div class="kpi-card"><div class="kpi-label">Shifts Detected</div><div class="kpi-value __SHIFTS_CLS__">__SHIFTS_COUNT__</div></div>
</div>

<div class="tab-nav">
  <button class="tab-btn active" data-tab="overview">Overview</button>
  <button class="tab-btn" data-tab="trends">Trends</button>
  <button class="tab-btn" data-tab="provider">Provider Detail</button>
  <button class="tab-btn" data-tab="analysis">Shifts &amp; Analysis</button>
</div>

<!-- ═══════════════════════════ TAB: OVERVIEW ═══════════════════════════ -->
<div id="pane-overview" class="tab-pane active">
  <section>
    <h2>🏆 Provider Group Performance <span class="label">RANKED BY GBV · ORDER SHARE = WITHIN SEGMENT TYPE</span></h2>
    <div style="overflow-x:auto">
    <table>
      <thead><tr>
        <th>#</th><th>Provider</th><th>Type</th><th>Properties</th>
        <th>GBV</th><th>GBV Share</th><th>Orders</th>
        <th>Order Share (Segment)</th>
        <th>Avail Routing</th><th>Avail Live</th><th>PB Error</th>
        <th>Price Comp 3PS</th><th>Price Comp Direct</th><th>NR Margin</th>
      </tr></thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>
    </div>
  </section>
</div>

<!-- ═══════════════════════════ TAB: TRENDS ════════════════════════════ -->
<div id="pane-trends" class="tab-pane">
  <div class="trend-controls">
    <div class="control-group">
      <div class="control-label">Metric</div>
      <div class="pill-row">
        <button class="metric-pill active" data-metric="gbv">GBV</button>
        <button class="metric-pill" data-metric="orders">Orders</button>
        <button class="metric-pill" data-metric="avail_routing">Avail Routing</button>
        <button class="metric-pill" data-metric="avail_live">Avail Live</button>
        <button class="metric-pill" data-metric="pb_error">PB Error</button>
        <button class="metric-pill" data-metric="price_comp_3ps">Price Comp 3PS</button>
        <button class="metric-pill" data-metric="price_comp_direct">Price Comp Direct</button>
        <button class="metric-pill" data-metric="price_gap_3ps">Price Gap 3PS</button>
        <button class="metric-pill" data-metric="price_gap_direct">Price Gap Direct</button>
      </div>
    </div>
    <div class="control-group">
      <div class="control-label">Granularity</div>
      <div class="pill-row">
        <button class="gran-btn active" data-gran="daily">Daily</button>
        <button class="gran-btn" data-gran="weekly">Weekly</button>
        <button class="gran-btn" data-gran="monthly">Monthly</button>
      </div>
    </div>
    <div class="control-group">
      <div class="control-label">Providers <span style="color:var(--cyan);font-size:9px">(top 5 = 3PS only)</span></div>
      <div class="provider-filter">
        <div class="prov-filter-header">
          <button id="check-all">All</button>
          <button id="check-none">None</button>
          <button id="check-3ps">3PS Top 5</button>
          <button id="check-direct">Direct</button>
        </div>
        __PROVIDER_CHECKBOXES__
      </div>
    </div>
  </div>
  <div class="chart-wrap"><canvas id="trend-canvas"></canvas></div>
</div>

<!-- ════════════════════════ TAB: PROVIDER DETAIL ══════════════════════ -->
<div id="pane-provider" class="tab-pane">
  <div class="detail-header">
    <select id="provider-select">
      <option value="">— Select a provider —</option>
      __PROVIDER_OPTIONS__
    </select>
    <span id="provider-type-badge" class="badge"></span>
    <span id="provider-risk-badge" class="risk-badge" style="display:none"></span>
  </div>

  <!-- AI Summary -->
  <div id="provider-summary" class="summary-card" style="display:none">
    <div class="summary-header">🤖 AI Analysis</div>
    <div id="summary-content"></div>
  </div>

  <!-- KPI date range + granularity controls -->
  <div class="detail-controls" id="detail-controls" style="display:none">
    <span class="detail-ctrl-label">Date Range</span>
    <input type="date" id="detail-start-date" class="detail-date-input">
    <span class="detail-sep">→</span>
    <input type="date" id="detail-end-date" class="detail-date-input">
    <div class="detail-preset-btns">
      <button class="detail-preset" data-days="7">7d</button>
      <button class="detail-preset" data-days="30">30d</button>
      <button class="detail-preset" data-days="90">90d</button>
      <button class="detail-preset" data-days="180">180d</button>
      <button class="detail-preset" data-days="365">1Y</button>
      <button class="detail-preset" data-days="0">All</button>
    </div>
    <span class="detail-ctrl-label" style="margin-left:8px">Granularity</span>
    <div class="detail-gran-pills">
      <button class="detail-gran-btn active" data-gran="daily">Daily</button>
      <button class="detail-gran-btn" data-gran="weekly">Weekly</button>
      <button class="detail-gran-btn" data-gran="monthly">Monthly</button>
    </div>
  </div>

  <!-- KPI cards -->
  <div id="provider-kpis"></div>

  <!-- Mini charts -->
  <div class="mini-chart-grid">
    <div class="mini-chart-card"><div class="mini-chart-title">GBV</div><div class="mini-chart-wrap"><canvas id="mini-gbv"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Orders</div><div class="mini-chart-wrap"><canvas id="mini-orders"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Avail Routing Rate</div><div class="mini-chart-wrap"><canvas id="mini-avail_routing"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Avail Live Rate</div><div class="mini-chart-wrap"><canvas id="mini-avail_live"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">PB Error Rate</div><div class="mini-chart-wrap"><canvas id="mini-pb_error"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Price Comp vs 3PS</div><div class="mini-chart-wrap"><canvas id="mini-price_comp_3ps"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Price Comp vs Direct</div><div class="mini-chart-wrap"><canvas id="mini-price_comp_direct"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Price Gap vs 3PS</div><div class="mini-chart-wrap"><canvas id="mini-price_gap_3ps"></canvas></div></div>
    <div class="mini-chart-card"><div class="mini-chart-title">Price Gap vs Direct</div><div class="mini-chart-wrap"><canvas id="mini-price_gap_direct"></canvas></div></div>
  </div>

  <!-- Hotel-level flags -->
  <div class="flags-section">
    <h2>🏨 Hotel-Level Flags</h2>
    <div class="flags-grid">
      <div class="flag-card">
        <div id="flag-count-avail" class="flag-count clear">—</div>
        <div class="flag-label">Hotels with poor avail routing<br>
          <span class="flag-sub">(threshold: &lt; __BAD_AVAIL_THRESH__)</span>
        </div>
        <button class="dl-btn" id="dl-avail" onclick="downloadFlag('bad_avail','avail_routing')" disabled>⬇ Download List</button>
      </div>
      <div class="flag-card">
        <div id="flag-count-pb" class="flag-count clear">—</div>
        <div class="flag-label">Hotels with high pre-book error rate<br>
          <span class="flag-sub">(threshold: &gt; __HIGH_PB_THRESH__)</span>
        </div>
        <button class="dl-btn" id="dl-pb" onclick="downloadFlag('high_pb','pb_error')" disabled>⬇ Download List</button>
      </div>
      <div class="flag-card">
        <div id="flag-count-price" class="flag-count clear">—</div>
        <div class="flag-label">Hotels always losing on price vs 3PS<br>
          <span class="flag-sub">(win rate &lt; __PRICE_LOSING_THRESH__ with &gt;0 events)</span>
        </div>
        <button class="dl-btn" id="dl-price" onclick="downloadFlag('price_losing','price_comp')" disabled>⬇ Download List</button>
      </div>
    </div>
  </div>

  <!-- Shift status -->
  <div id="provider-shift"></div>

  <!-- Period Comparison -->
  <div class="comp-section" id="comp-section" style="display:none">
    <h2>📅 Period-over-Period Comparison</h2>
    <div class="comp-toggle">
      <button class="comp-btn active" data-period="wow">WoW</button>
      <button class="comp-btn" data-period="mom">MoM</button>
      <button class="comp-btn" data-period="yoy">YoY</button>
    </div>
    <div class="comp-period-labels" id="comp-period-labels"></div>
    <div class="comp-cards" id="comp-cards"></div>
    <div class="comp-chart-controls">
      <span style="font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.07em">Chart metric:</span>
      <select class="comp-metric-select" id="comp-metric-select">
        <option value="gbv">GBV</option>
        <option value="orders">Orders</option>
        <option value="avail_routing_rate">Avail Routing Rate</option>
        <option value="avail_live_rate">Avail Live Rate</option>
        <option value="pb_error_rate">PB Error Rate</option>
        <option value="price_comp_3ps">Price Comp vs 3PS</option>
      </select>
    </div>
    <div class="comp-chart-wrap"><canvas id="comp-chart"></canvas></div>
  </div>
</div>

<!-- ══════════════════════ TAB: SHIFTS & ANALYSIS ══════════════════════ -->
<div id="pane-analysis" class="tab-pane">
  <section>
    <h2>📊 Production Shift Detection <span class="label">LINEAR TREND p ≤ __TREND_PVAL__</span></h2>
    __SHIFT_HTML__
    __SHIFT_PAIRS__
  </section>
  <section>
    <h2>🔗 Operational Impact Analysis <span class="label">PEARSON |r| ≥ __CORR_THRESH__</span></h2>
    __IMPACT_CARDS__
  </section>
</div>

<div class="footer">
  auto-generated · shift: ±__SHIFT_THRESH__ · corr: |r| ≥ __CORR_THRESH__ · avail flag: &lt;__BAD_AVAIL_THRESH__ · pb flag: &gt;__HIGH_PB_THRESH__
</div>

<script>
// ── Injected data ────────────────────────────────────────────────────────────
const TREND_DATA      = __TREND_JSON__;
const PERF_DATA       = __PERF_JSON__;
const SHIFTS          = __SHIFTS_JSON__;
const HOTEL_FLAGS     = __FLAGS_JSON__;
const SUMMARIES       = __SUMMARIES_JSON__;
const COMPARISON_DATA = __COMPARISON_JSON__;

// ── Constants ────────────────────────────────────────────────────────────────
const DIRECT_SET = new Set(['traveloka','accor','ihg','hilton','wanderlust']);
const COLOR_POOL = ['#06b6d4','#3b82f6','#8b5cf6','#f59e0b','#22c55e','#f43f5e',
                    '#ec4899','#14b8a6','#f97316','#a855f7','#84cc16','#e879f9',
                    '#38bdf8','#fb923c','#4ade80','#f472b6'];

// Pre-assign colours in GBV rank order
const provColors = {};
let colorIdx = 0;
function getColor(name) {
  if (!provColors[name]) provColors[name] = COLOR_POOL[colorIdx++ % COLOR_POOL.length];
  return provColors[name];
}
(PERF_DATA || []).forEach(r => getColor(r.provider_group));

// Top-5 within 3PS only
const TOP5_3PS = new Set(
  (PERF_DATA || []).filter(r => r.provider_type === '3ps').slice(0,5).map(r => r.provider_group)
);

// ── Metric definitions ───────────────────────────────────────────────────────
const METRICS = {
  gbv:               {label:'GBV',              fmt:'currency', fn:d=>d.gbv},
  orders:            {label:'Orders',           fmt:'number',   fn:d=>d.orders},
  avail_routing:     {label:'Avail Routing',    fmt:'pct',      fn:d=>d.routing  >0?d.logging/d.routing :null},
  avail_live:        {label:'Avail Live',       fmt:'pct',      fn:d=>d.mapped   >0?d.logging/d.mapped  :null},
  pb_error:          {label:'PB Error',         fmt:'pct',      fn:d=>d.pb_total >0?d.pb_fail/d.pb_total:null},
  price_comp_3ps:    {label:'Price Comp 3PS',   fmt:'pct',      fn:d=>d.event_3ps    >0?d.win_3ps/d.event_3ps      :null},
  price_comp_direct: {label:'Price Comp Direct',fmt:'pct',      fn:d=>d.event_direct >0?d.win_direct/d.event_direct:null},
  price_gap_3ps:     {label:'Price Gap 3PS',    fmt:'pct',      fn:d=>d.event_3ps    >0?d.gap_3ps_w/d.event_3ps    :null},
  price_gap_direct:  {label:'Price Gap Direct', fmt:'pct',      fn:d=>d.event_direct >0?d.gap_direct_w/d.event_direct:null},
};

const ROLLUP_KEYS = ['gbv','orders','logging','routing','mapped','pb_fail','pb_total',
                     'win_3ps','event_3ps','win_direct','event_direct','gap_3ps_w','gap_direct_w'];

// ── Format ───────────────────────────────────────────────────────────────────
function fmtVal(v, fmt) {
  if (v===null||v===undefined||Number.isNaN(v)) return '—';
  if (fmt==='currency') {
    if (Math.abs(v)>=1e9) return (v/1e9).toFixed(1)+'B';
    if (Math.abs(v)>=1e6) return (v/1e6).toFixed(1)+'M';
    if (Math.abs(v)>=1e3) return (v/1e3).toFixed(1)+'K';
    return v.toFixed(0);
  }
  if (fmt==='pct') return (v*100).toFixed(1)+'%';
  return Number(v).toLocaleString();
}

// ── Rollup ───────────────────────────────────────────────────────────────────
function getWeekKey(ds) {
  const d=new Date(ds+'T00:00:00'),jan1=new Date(d.getFullYear(),0,1);
  const wk=Math.ceil((((d-jan1)/86400000)+jan1.getDay()+1)/7);
  return d.getFullYear()+'-W'+String(wk).padStart(2,'0');
}
function rollup(data, gran) {
  if (gran==='daily') return data;
  const groups={};
  data.forEach(d=>{
    const key=gran==='weekly'?getWeekKey(d.date):d.date.substring(0,7);
    if (!groups[key]){groups[key]={date:key};ROLLUP_KEYS.forEach(k=>groups[key][k]=0);}
    ROLLUP_KEYS.forEach(k=>{if(d[k]!==null&&d[k]!==undefined)groups[key][k]+=d[k];});
  });
  return Object.values(groups).sort((a,b)=>a.date.localeCompare(b.date));
}

// ── State ────────────────────────────────────────────────────────────────────
let currentMetric='gbv', currentGran='daily';
let trendChart=null, miniCharts=[];
let currentProvider='';

// ── Tabs ─────────────────────────────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.toggle('active',p.id==='pane-'+name));
  if (name==='trends') renderTrend();
  if (name==='provider'&&currentProvider) renderProviderDetail(currentProvider);
}

// ── Trend chart ───────────────────────────────────────────────────────────────
function getSelectedProviders(){
  return Array.from(document.querySelectorAll('.prov-check:checked')).map(c=>c.value);
}
function renderTrend(){
  const providers=getSelectedProviders();
  const m=METRICS[currentMetric];
  const datasets=providers.filter(p=>TREND_DATA[p]).map(p=>{
    const rolled=rollup(TREND_DATA[p],currentGran);
    const color=getColor(p);
    return {
      label:p,
      data:rolled.map(d=>({x:d.date,y:m.fn(d)})),
      borderColor:color,backgroundColor:color+'18',
      borderWidth:2,pointRadius:currentGran==='daily'?2:4,pointHoverRadius:5,
      tension:0.3,spanGaps:true,fill:false
    };
  });
  if (trendChart){trendChart.destroy();trendChart=null;}
  const ctx=document.getElementById('trend-canvas').getContext('2d');
  trendChart=new Chart(ctx,{
    type:'line',data:{datasets},
    options:{
      responsive:true,maintainAspectRatio:false,
      interaction:{mode:'index',intersect:false},
      plugins:{
        legend:{labels:{color:'#94a3b8',font:{family:"'IBM Plex Mono'",size:11},boxWidth:12,padding:14}},
        tooltip:{backgroundColor:'#1a1f2e',borderColor:'#252a38',borderWidth:1,
          titleColor:'#e2e8f0',bodyColor:'#94a3b8',
          callbacks:{label:ctx=>' '+ctx.dataset.label+': '+fmtVal(ctx.parsed.y,m.fmt)}}
      },
      scales:{
        x:{type:'category',ticks:{color:'#64748b',maxRotation:45,font:{size:10}},grid:{color:'#1e2433'}},
        y:{ticks:{color:'#64748b',callback:v=>fmtVal(v,m.fmt),font:{size:10}},grid:{color:'#1e2433'}}
      }
    }
  });
}

// ── CSV download ──────────────────────────────────────────────────────────────
function downloadFlag(flagKey, fileTag) {
  const flags = HOTEL_FLAGS[currentProvider] || {};
  const data  = flags[flagKey] || [];
  if (!data.length) return;
  const headers = Object.keys(data[0]);
  const rows = data.map(r => headers.map(h => {
    const v = r[h]; return v===null||v===undefined ? '' : String(v);
  }).join(','));
  const csv = [headers.join(','), ...rows].join('\n');
  const blob = new Blob([csv],{type:'text/csv;charset=utf-8;'});
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href=url; a.download=currentProvider+'_'+fileTag+'_flags.csv';
  document.body.appendChild(a); a.click();
  document.body.removeChild(a); URL.revokeObjectURL(url);
}

// ── Detail-tab granularity state ─────────────────────────────────────────────
let currentDetailGran = 'daily';

// ── Aggregate raw daily series over a date range → KPI object ────────────────
function aggregateRange(provName, startDate, endDate) {
  const raw = TREND_DATA[provName] || [];
  const series = raw.filter(d => d.date >= startDate && d.date <= endDate);

  let gbv=0, orders=0, net_rev=0, logging=0, routing=0, mapped=0,
      pb_fail=0, pb_total=0, win_3ps=0, event_3ps=0, win_direct=0, event_direct=0;

  series.forEach(d => {
    gbv         += d.gbv         || 0;
    orders      += d.orders      || 0;
    net_rev     += d.net_rev     || 0;
    logging     += d.logging     || 0;
    routing     += d.routing     || 0;
    mapped      += d.mapped      || 0;
    pb_fail     += d.pb_fail     || 0;
    pb_total    += d.pb_total    || 0;
    win_3ps     += d.win_3ps     || 0;
    event_3ps   += d.event_3ps   || 0;
    win_direct  += d.win_direct  || 0;
    event_direct+= d.event_direct|| 0;
  });

  // GBV share: this provider's GBV / all providers' GBV in same range
  let totalGBV = 0;
  Object.values(TREND_DATA).forEach(provData => {
    provData.filter(d => d.date >= startDate && d.date <= endDate)
            .forEach(d => totalGBV += d.gbv || 0);
  });

  // Order share within segment
  const perf     = (PERF_DATA || []).find(r => r.provider_group === provName) || {};
  const itype    = perf.provider_type || '3ps';
  const sameType = (PERF_DATA || []).filter(r => r.provider_type === itype).map(r => r.provider_group);
  let segOrders = 0;
  sameType.forEach(p => {
    (TREND_DATA[p] || []).filter(d => d.date >= startDate && d.date <= endDate)
                         .forEach(d => segOrders += d.orders || 0);
  });

  return {
    gbv,
    orders,
    net_rev,
    gbv_share:            totalGBV > 0 ? gbv / totalGBV : null,
    order_share_segment:  segOrders > 0 ? orders / segOrders : null,
    nr_margin:            gbv > 0 ? net_rev / gbv : null,
    avail_routing_rate:   routing   > 0 ? logging / routing   : null,
    avail_live_rate:      mapped    > 0 ? logging / mapped    : null,
    pb_error_rate:        pb_total  > 0 ? pb_fail / pb_total  : null,
    price_comp_3ps:       event_3ps > 0 ? win_3ps / event_3ps : null,
    price_comp_direct:    event_direct > 0 ? win_direct / event_direct : null,
    num_properties:       perf.num_properties || null,   // static — not date-filterable
    itype,
  };
}

// ── Re-render just KPI cards + mini charts (called when date/gran changes) ───
function renderDetailKPIsAndCharts(provName) {
  const startDate = document.getElementById('detail-start-date').value;
  const endDate   = document.getElementById('detail-end-date').value;
  if (!startDate || !endDate) return;

  const kpi    = aggregateRange(provName, startDate, endDate);
  const raw    = TREND_DATA[provName] || [];
  const series = raw.filter(d => d.date >= startDate && d.date <= endDate);

  // KPI cards
  const avCls = v => (v !== null && v !== undefined && v >= 0.7) ? 'kpi-value pos' : 'kpi-value neg';
  const pbCls = v => (v !== null && v !== undefined && v > 0.10) ? 'kpi-value neg' : 'kpi-value pos';
  const segLbl = kpi.itype === '3ps' ? 'in 3PS' : 'in Direct';

  document.getElementById('provider-kpis').innerHTML = `
    <div class="detail-kpis">
      <div class="detail-kpi"><div class="kpi-label">GBV</div><div class="kpi-value accent">${fmtVal(kpi.gbv,'currency')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">GBV Share</div><div class="kpi-value">${fmtVal(kpi.gbv_share,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Orders</div><div class="kpi-value">${fmtVal(kpi.orders,'number')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Net Revenue</div><div class="kpi-value">${fmtVal(kpi.net_rev,'currency')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">NR Margin</div><div class="kpi-value">${fmtVal(kpi.nr_margin,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Properties</div><div class="kpi-value" title="Full-period count">${fmtVal(kpi.num_properties,'number')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Order Share <span style="font-size:9px;color:var(--muted)">${segLbl}</span></div><div class="kpi-value">${fmtVal(kpi.order_share_segment,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Avail Routing</div><div class="${avCls(kpi.avail_routing_rate)}">${fmtVal(kpi.avail_routing_rate,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Avail Live</div><div class="${avCls(kpi.avail_live_rate)}">${fmtVal(kpi.avail_live_rate,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">PB Error</div><div class="${pbCls(kpi.pb_error_rate)}">${fmtVal(kpi.pb_error_rate,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Price Comp 3PS</div><div class="kpi-value">${fmtVal(kpi.price_comp_3ps,'pct')}</div></div>
      <div class="detail-kpi"><div class="kpi-label">Price Comp Direct</div><div class="kpi-value">${fmtVal(kpi.price_comp_direct,'pct')}</div></div>
    </div>`;

  // Mini charts — filtered + rolled
  miniCharts.forEach(c=>c.destroy()); miniCharts=[];
  const rolled  = rollup(series, currentDetailGran);
  const color   = getColor(provName);
  const nPoints = rolled.length;

  Object.entries(METRICS).forEach(([key, m]) => {
    const canvas = document.getElementById('mini-' + key);
    if (!canvas) return;
    const step = Math.max(1, Math.ceil(nPoints / 7));
    miniCharts.push(new Chart(canvas.getContext('2d'), {
      type: 'line',
      data: {datasets:[{
        data: rolled.map(d => ({x: d.date, y: m.fn(d)})),
        borderColor: color, backgroundColor: color + '20',
        borderWidth: 2, pointRadius: nPoints <= 30 ? 2 : 0,
        pointHoverRadius: 4, tension: 0.3, fill: true, spanGaps: true,
      }]},
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: {display: false},
          tooltip: {
            backgroundColor:'#1a1f2e', borderColor:'#252a38', borderWidth:1,
            titleColor:'#e2e8f0', bodyColor:'#94a3b8',
            callbacks: {
              title: items => items[0].label,
              label: ctx  => ' ' + fmtVal(ctx.parsed.y, m.fmt),
            }
          }
        },
        scales: {
          x: {
            type: 'category',
            ticks: {
              color: '#64748b', maxRotation: 45, font: {size: 8},
              callback: (val, idx) => idx % step === 0 ? val : '',
            },
            grid: {display: false},
          },
          y: {
            ticks: {color:'#64748b', callback: v => fmtVal(v, m.fmt), maxTicksLimit: 4, font:{size:9}},
            grid: {color:'#1e2433'},
          }
        }
      }
    }));
  });
}

// ── Provider detail ───────────────────────────────────────────────────────────
function renderProviderDetail(provName) {
  currentProvider = provName;
  const raw  = TREND_DATA[provName] || [];
  const perf = (PERF_DATA || []).find(r => r.provider_group === provName) || {};
  const itype = perf.provider_type || (DIRECT_SET.has(provName.toLowerCase()) ? 'direct' : '3ps');

  // Type badge
  const typeBadge = document.getElementById('provider-type-badge');
  typeBadge.textContent = itype.toUpperCase();
  typeBadge.className   = 'badge '+(itype==='direct'?'badge-direct':'badge-3ps');

  // ── AI Summary ────────────────────────────────────────────────────────────
  const sum = SUMMARIES[provName];
  const summaryEl = document.getElementById('provider-summary');
  const riskBadge = document.getElementById('provider-risk-badge');
  if (sum) {
    const strengthsList = (sum.strengths||[]).map(s=>`<li>${s}</li>`).join('');
    const impList       = (sum.improvements||[]).map(s=>`<li>${s}</li>`).join('');
    const riskCls = {low:'risk-low',medium:'risk-medium',high:'risk-high'}[sum.risk_level]||'risk-medium';
    document.getElementById('summary-content').innerHTML = `
      <p class="summary-text">${sum.summary}</p>
      <div class="summary-grid">
        <div>
          <div class="summary-label pos-label">✓ Strengths</div>
          <ul class="summary-list">${strengthsList||'<li>—</li>'}</ul>
        </div>
        <div>
          <div class="summary-label neg-label">⚠ Needs Improvement</div>
          <ul class="summary-list">${impList||'<li>—</li>'}</ul>
        </div>
      </div>`;
    summaryEl.style.display = 'block';
    riskBadge.textContent   = '● Risk: '+(sum.risk_level||'—').toUpperCase();
    riskBadge.className     = 'risk-badge '+riskCls;
    riskBadge.style.display = 'inline-flex';
  } else {
    summaryEl.style.display = 'none';
    riskBadge.style.display = 'none';
  }

  // ── Show controls and initialise date range on first load ───────────────
  const ctrlEl = document.getElementById('detail-controls');
  ctrlEl.style.display = 'flex';

  // Compute data min/max across all providers for date boundaries
  const allDates = raw.map(d => d.date).sort();
  const dataMax  = allDates[allDates.length - 1] || '';
  const dataMin  = allDates[0] || '';

  // Default: last 30 days
  if (!document.getElementById('detail-end-date').value || currentProvider !== provName) {
    document.getElementById('detail-end-date').value = dataMax;
    const d30 = new Date(dataMax);
    d30.setDate(d30.getDate() - 29);
    document.getElementById('detail-start-date').value = d30.toISOString().split('T')[0];
  }

  renderDetailKPIsAndCharts(provName);

  // ── Hotel flags ───────────────────────────────────────────────────────────
  const flags    = HOTEL_FLAGS[provName] || {bad_avail:[],high_pb:[],price_losing:[]};
  const badAvail = flags.bad_avail    || [];
  const highPb   = flags.high_pb      || [];
  const priceL   = flags.price_losing || [];

  function setFlag(countId, dlId, count) {
    const el = document.getElementById(countId);
    const dl = document.getElementById(dlId);
    el.textContent = count;
    el.className   = 'flag-count '+(count>0?'flagged':'clear');
    dl.disabled    = count===0;
  }
  setFlag('flag-count-avail','dl-avail',  badAvail.length);
  setFlag('flag-count-pb',   'dl-pb',     highPb.length);
  setFlag('flag-count-price','dl-price',  priceL.length);

  // ── Shift status ──────────────────────────────────────────────────────────
  const shift = SHIFTS.find(s=>s.provider_group===provName);
  document.getElementById('provider-shift').innerHTML = shift
    ? `<div class="callout shift-callout" style="margin-top:16px">⚠️ <b>${provName}</b> shows a <b>${shift.direction}</b> trend in GBV share &nbsp;(Δ${(shift.share_swing*100).toFixed(1)}pp &nbsp;|&nbsp; R²=${shift.r_squared.toFixed(2)} &nbsp;|&nbsp; p=${shift.p_value.toFixed(3)})</div>`
    : `<div class="callout" style="border-color:var(--pos);background:rgba(34,197,94,.05);margin-top:16px">✓ No significant production shift detected for <b>${provName}</b>.</div>`;

  // ── Period comparison ─────────────────────────────────────────────────────
  renderComparison(provName, currentCompPeriod);
}

// ── Period comparison ─────────────────────────────────────────────────────────
let currentCompPeriod = 'wow';
let compChart = null;

const COMP_METRIC_META = {
  gbv:               {label:'GBV',             fmt:'currency'},
  orders:            {label:'Orders',          fmt:'number'},
  avail_routing_rate:{label:'Avail Routing',   fmt:'pct'},
  avail_live_rate:   {label:'Avail Live',      fmt:'pct'},
  pb_error_rate:     {label:'PB Error',        fmt:'pct'},
  price_comp_3ps:    {label:'Price Comp 3PS',  fmt:'pct'},
};

// Derive metric from raw series row
function compMetricFromRow(row, metric) {
  if (!row) return null;
  if (metric === 'gbv')                return row.gbv;
  if (metric === 'orders')             return row.orders;
  if (metric === 'avail_routing_rate') return row.routing > 0 ? row.logging / row.routing : null;
  if (metric === 'avail_live_rate')    return row.mapped  > 0 ? row.logging / row.mapped  : null;
  if (metric === 'pb_error_rate')      return row.pb_total > 0 ? row.pb_fail / row.pb_total : null;
  if (metric === 'price_comp_3ps')     return row.event_3ps > 0 ? row.win_3ps / row.event_3ps : null;
  return null;
}

function renderComparison(provName, period) {
  const compData = COMPARISON_DATA[provName];
  const section  = document.getElementById('comp-section');
  if (!compData) { section.style.display = 'none'; return; }
  section.style.display = 'block';

  const pd = compData[period];
  if (!pd) return;

  // Period labels
  const lbl = document.getElementById('comp-period-labels');
  lbl.innerHTML = `
    <span><span class="comp-curr-dot"></span><b>${pd.curr_label}</b></span>
    <span style="color:var(--border)">vs</span>
    <span><span class="comp-prev-dot"></span>${pd.prev_label}</span>`;

  // Cards
  const pctBadge = (v) => {
    if (v === null || v === undefined) return '<span class="comp-pct flat">—</span>';
    const sign = v >= 0 ? '+' : '';
    const cls  = Math.abs(v) < 0.005 ? 'flat' : v > 0 ? 'up' : 'down';
    const arrow = v > 0.005 ? '▲' : v < -0.005 ? '▼' : '→';
    return `<span class="comp-pct ${cls}">${arrow} ${sign}${(v*100).toFixed(1)}%</span>`;
  };

  const cards = document.getElementById('comp-cards');
  cards.innerHTML = Object.entries(COMP_METRIC_META).map(([key, meta]) => {
    const curr = pd.current ? pd.current[key] : null;
    const prev = pd.prev    ? pd.prev[key]    : null;
    const pct  = pd.pct     ? pd.pct[key]     : null;
    return `<div class="comp-card">
      <div class="comp-card-label">${meta.label}</div>
      <div class="comp-card-curr">${fmtVal(curr, meta.fmt)}</div>
      <div class="comp-card-prev">prev: ${fmtVal(prev, meta.fmt)}</div>
      ${pctBadge(pct)}
    </div>`;
  }).join('');

  // Render overlay chart
  renderCompChart(provName, period);
}

function renderCompChart(provName, period) {
  const pd     = (COMPARISON_DATA[provName] || {})[period];
  if (!pd) return;
  const metric = document.getElementById('comp-metric-select').value;
  const meta   = COMP_METRIC_META[metric] || {label: metric, fmt: 'number'};
  const color  = getColor(provName);

  const currSeries = (pd.curr_series || []).map(r => ({
    x: r.day_idx, y: compMetricFromRow(r, metric), date: r.date
  }));
  const prevSeries = (pd.prev_series || []).map(r => ({
    x: r.day_idx, y: compMetricFromRow(r, metric), date: r.date
  }));

  if (compChart) { compChart.destroy(); compChart = null; }
  const ctx = document.getElementById('comp-chart').getContext('2d');
  compChart = new Chart(ctx, {
    type: 'line',
    data: {
      datasets: [
        {
          label: pd.curr_label,
          data: currSeries.map(r => ({x: r.x, y: r.y})),
          borderColor: color, backgroundColor: color + '18',
          borderWidth: 2.5, pointRadius: 3, pointHoverRadius: 5,
          tension: 0.3, spanGaps: true, fill: false,
        },
        {
          label: pd.prev_label,
          data: prevSeries.map(r => ({x: r.x, y: r.y})),
          borderColor: '#64748b', backgroundColor: 'rgba(100,116,139,.08)',
          borderWidth: 1.5, pointRadius: 2, pointHoverRadius: 4,
          borderDash: [4, 3], tension: 0.3, spanGaps: true, fill: false,
        }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: {mode: 'index', intersect: false},
      plugins: {
        legend: {labels: {color:'#94a3b8', font:{family:"'IBM Plex Mono'",size:11}, boxWidth:14, padding:16}},
        tooltip: {
          backgroundColor:'#1a1f2e', borderColor:'#252a38', borderWidth:1,
          titleColor:'#e2e8f0', bodyColor:'#94a3b8',
          callbacks: {
            title: items => `Day ${items[0].label}`,
            label: ctx => {
              const series = ctx.datasetIndex === 0 ? currSeries : prevSeries;
              const point  = series.find(r => r.x === ctx.parsed.x);
              const date   = point ? ` (${point.date})` : '';
              return ` ${ctx.dataset.label}${date}: ${fmtVal(ctx.parsed.y, meta.fmt)}`;
            }
          }
        }
      },
      scales: {
        x: {
          type: 'linear',
          title: {display: true, text: 'Day in Period', color: '#64748b', font:{size:10}},
          ticks: {color:'#64748b', stepSize:1, font:{size:10}},
          grid: {color:'#1e2433'}
        },
        y: {
          ticks: {color:'#64748b', callback: v => fmtVal(v, meta.fmt), font:{size:10}},
          grid: {color:'#1e2433'}
        }
      }
    }
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  Chart.defaults.color='#94a3b8';
  Chart.defaults.borderColor='#252a38';

  // Colour dots in checkboxes
  document.querySelectorAll('.prov-label').forEach(lbl=>{
    const name=lbl.querySelector('input').value;
    const dot=lbl.querySelector('.prov-dot');
    if (dot) dot.style.background=getColor(name);
  });

  // Tabs
  document.querySelectorAll('.tab-btn').forEach(btn=>
    btn.addEventListener('click',()=>switchTab(btn.dataset.tab))
  );

  // Metric pills
  document.querySelectorAll('.metric-pill').forEach(pill=>{
    pill.addEventListener('click',()=>{
      document.querySelectorAll('.metric-pill').forEach(p=>p.classList.remove('active'));
      pill.classList.add('active');
      currentMetric=pill.dataset.metric;
      if (document.getElementById('pane-trends').classList.contains('active')) renderTrend();
    });
  });

  // Granularity
  document.querySelectorAll('.gran-btn').forEach(btn=>{
    btn.addEventListener('click',()=>{
      document.querySelectorAll('.gran-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      currentGran=btn.dataset.gran;
      if (document.getElementById('pane-trends').classList.contains('active')) renderTrend();
      if (currentProvider && document.getElementById('pane-provider').classList.contains('active'))
        renderProviderDetail(currentProvider);
    });
  });

  // Provider select
  document.getElementById('provider-select').addEventListener('change',e=>{
    if (e.target.value) renderProviderDetail(e.target.value);
  });

  // Checkbox helpers
  document.querySelectorAll('.prov-check').forEach(cb=>
    cb.addEventListener('change',()=>{
      if (document.getElementById('pane-trends').classList.contains('active')) renderTrend();
    })
  );
  document.getElementById('check-all').addEventListener('click',()=>{
    document.querySelectorAll('.prov-check').forEach(c=>c.checked=true); renderTrend();
  });
  document.getElementById('check-none').addEventListener('click',()=>{
    document.querySelectorAll('.prov-check').forEach(c=>c.checked=false); renderTrend();
  });
  document.getElementById('check-3ps').addEventListener('click',()=>{
    document.querySelectorAll('.prov-check').forEach(c=>{c.checked=TOP5_3PS.has(c.value);});
    renderTrend();
  });
  document.getElementById('check-direct').addEventListener('click',()=>{
    document.querySelectorAll('.prov-check').forEach(c=>{
      c.checked=DIRECT_SET.has(c.value.toLowerCase());
    }); renderTrend();
  });

  // Detail tab — date inputs
  ['detail-start-date','detail-end-date'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', () => { if (currentProvider) renderDetailKPIsAndCharts(currentProvider); });
  });

  // Detail tab — preset buttons (7d, 30d, 90d, 180d, 1Y, All)
  document.querySelectorAll('.detail-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const raw     = TREND_DATA[currentProvider] || [];
      const allDts  = raw.map(d => d.date).sort();
      const maxDate = allDts[allDts.length - 1] || new Date().toISOString().split('T')[0];
      const days    = parseInt(btn.dataset.days);
      document.getElementById('detail-end-date').value = maxDate;
      if (days === 0) {
        document.getElementById('detail-start-date').value = allDts[0] || maxDate;
      } else {
        const s = new Date(maxDate);
        s.setDate(s.getDate() - (days - 1));
        document.getElementById('detail-start-date').value = s.toISOString().split('T')[0];
      }
      if (currentProvider) renderDetailKPIsAndCharts(currentProvider);
    });
  });

  // Detail tab — granularity pills
  document.querySelectorAll('.detail-gran-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.detail-gran-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentDetailGran = btn.dataset.gran;
      if (currentProvider) renderDetailKPIsAndCharts(currentProvider);
    });
  });
  document.querySelectorAll('.comp-btn').forEach(btn=>{
    btn.addEventListener('click',()=>{
      document.querySelectorAll('.comp-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      currentCompPeriod = btn.dataset.period;
      if (currentProvider) renderComparison(currentProvider, currentCompPeriod);
    });
  });

  // Comparison metric select
  const compMetricSel = document.getElementById('comp-metric-select');
  if (compMetricSel) {
    compMetricSel.addEventListener('change',()=>{
      if (currentProvider) renderCompChart(currentProvider, currentCompPeriod);
    });
  }
});
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# 13. GENERATE REPORT
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(df: pd.DataFrame,
                    output_path: str = OUTPUT_PATH,
                    generate_summaries: bool = True) -> str:
    """
    Parameters
    ----------
    df                  : Raw property×date DataFrame from BigQuery.
    output_path         : Output HTML file path.
    generate_summaries  : Set False to skip Anthropic API calls (faster, no cost).
    """
    print("⏳ Prepping data...")
    df = prep(df)

    print("⏳ Aggregating provider performance...")
    perf = provider_performance(df)

    print("⏳ Building hotel-level flags...")
    flags = hotel_flags(df)

    print("⏳ Building daily share + shift detection...")
    daily  = daily_share(df)
    shifts = detect_shifts(daily)
    pairs  = detect_shift_pairs(shifts)

    print("⏳ Running correlation analysis...")
    impacts = impact_analysis(df)
    extras  = additional_insights(df, perf)

    print("⏳ Building trend JSON...")
    trend_json = build_trend_json(df)

    print("⏳ Building period comparison JSON...")
    comparison_json = build_comparison_json(df)

    if generate_summaries:
        print("⏳ Generating LLM summaries via Anthropic API...")
        summaries = generate_provider_summaries(perf, flags)
    else:
        print("⏳ Skipping LLM summaries (generate_summaries=False)")
        summaries = {}

    flags_json    = json.dumps(_clean_for_json(flags))
    summaries_json = json.dumps(_clean_for_json(summaries))

    print("⏳ Rendering HTML...")
    html = render_html(df, perf, daily, shifts, pairs, impacts, extras,
                       trend_json, flags_json, summaries_json, comparison_json)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n✅ Report saved → {output_path}")
    seg   = perf.groupby("provider_type")["total_gbv"].sum()
    total = seg.sum()
    for t, v in seg.items():
        print(f"   {t.upper():8s}: {v/1e6:.1f}M GBV ({v/total:.1%})")

    # Flag summary
    all_bad   = sum(len(v.get("bad_avail",   [])) for v in flags.values())
    all_pb    = sum(len(v.get("high_pb",     [])) for v in flags.values())
    all_price = sum(len(v.get("price_losing",[])) for v in flags.values())
    print(f"   Flagged hotels — bad avail: {all_bad:,} | high PB: {all_pb:,} | price losing: {all_price:,}")
    print(f"   Shifts: {len(shifts)} | Summaries: {len(summaries)}")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from google.cloud import bigquery

    project_id = "tvlk-data-accom-prod"
    client = bigquery.Client(project=project_id)

    query = """
        SELECT * FROM `tvlk-data-accom-dev.kevina_playground.provider_hotel_corr`
    """

    print("⏳ Fetching data from BigQuery...")
    df = client.query(query).to_dataframe()
    print(f"✅ Loaded {len(df):,} rows, {df['accom_id'].nunique():,} properties")

    # Set generate_summaries=False to skip API calls during testing
    generate_report(df, "provider_performance_report.html", generate_summaries=True)