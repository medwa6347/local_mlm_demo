import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime, date
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from llama_cpp import Llama


MODEL_PATH_DEFAULT = r"C:\models\Phi-3-mini-4k-instruct-q4.gguf"


@dataclass(frozen=True)
class Preset:
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_tokens: int


PRESETS: Dict[str, Preset] = {
    # Faster/smaller generation (lower quality / less detail).
    "bronze": Preset(temperature=0.7, top_p=0.90, top_k=40, repeat_penalty=1.10, max_tokens=256),
    # Balanced default.
    "silver": Preset(temperature=0.5, top_p=0.90, top_k=40, repeat_penalty=1.15, max_tokens=384),
    # Slower/larger generation (higher quality / more detail).
    "gold": Preset(temperature=0.3, top_p=0.85, top_k=30, repeat_penalty=1.20, max_tokens=512),
}


TOP_TECH_TYPES = 5
TOP_CONTROL_TYPES = 5
TOP_STATUS_TYPES = 4
TOP_ENERGY_SOURCES = 5


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def _safe_str(v: Any) -> str:
    if _is_missing(v):
        return ""
    return str(v).strip()


def _years_since_bucket(years_since: pd.Series) -> pd.Series:
    """
    Bucket using years-since operating/inservice date.
    Buckets intentionally mirror "example" in your plan: <=10, 11-25, >25 years.
    """
    # We expect a float series; NaNs allowed.
    buckets = np.full(shape=len(years_since), fill_value="unknown", dtype=object)
    is_valid = ~pd.isna(years_since)
    y = years_since.to_numpy()
    buckets[is_valid & (y <= 10)] = "<=10"
    buckets[is_valid & (y > 10) & (y <= 25)] = "11-25"
    buckets[is_valid & (y > 25)] = ">25"
    return pd.Series(buckets, index=years_since.index)


def _top_counts_to_str(counts: Dict[str, int], top_n: int) -> str:
    if not counts:
        return ""
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    items_top = items[:top_n]
    parts = [f"{k} ({v})" for k, v in items_top]
    remaining = sum(v for _, v in items[top_n:])
    if remaining > 0:
        parts.append(f"other ({remaining})")
    return ", ".join(parts)


def _get_first_available_row(df: pd.DataFrame, col_candidates: List[str]) -> str:
    for c in col_candidates:
        if c in df.columns:
            v = _safe_str(df.iloc[0][c]) if len(df) else ""
            if v:
                return v
    return ""


def _select_usecols(df_path: str, desired_cols: List[str]) -> List[str]:
    # Helper that avoids hard failure if optional columns are not present.
    # We read only the header by taking a tiny read_csv.
    header = pd.read_csv(df_path, nrows=0).columns.tolist()
    return [c for c in desired_cols if c in header]


def read_dataframes():
    # Plant
    plant_path = os.path.join(os.getcwd(), "eia860_plant.csv")
    generator_path = os.path.join(os.getcwd(), "eia860_generator.csv")
    emissions_path = os.path.join(os.getcwd(), "eia860_emissions_control_equipment.csv")

    plant_usecols_desired = [
        "eiap_plant_id",
        "eiap_plant_name",
        "eiap_city",
        "eiap_state",
        "eiap_county",
        "eiap_latitude",
        "eiap_longitude",
        "eiap_nerc_region",
        "eiap_nerc_region_desc",
        "eiap_balancing_authority_code",
        "eiap_balancing_authority_name",
        "eiap_balancing_authority_code",
        "eiap_name_of_water_source",
        "eiap_primary_purpose_naics_code",
        "eiap_regulatory_status",
        "eiap_regulatory_status_desc",
        "eiap_sector",
        "eiap_sector_desc",
        "eiap_energy_storage",
        "eiap_grid_voltage_kv",
        "eiap_grid_voltage_2_kv",
        "eiap_grid_voltage_3_kv",
        "eiap_transmission_owner",
        "eiap_transmission_owner_state",
        "eiap_ash_impoundment",
        "eiap_ash_impoundment_lined",
        "eiap_ash_impoundment_status",
        "eiap_ash_impoundment_status_desc",
    ]
    plant_usecols = _select_usecols(plant_path, plant_usecols_desired)
    plant_df = pd.read_csv(plant_path, usecols=plant_usecols)

    # Generator
    generator_usecols_desired = [
        "eiag_plant_id",
        "eiag_nameplate_capacity_mw",
        "eiag_operating_date",
        "eiag_status",
        "eiag_status_desc",
        "eiag_technology_category",
        "eiag_technology_desc",
        "eiag_prime_mover_desc",
        "eiag_ownership_desc",
        "eiag_energy_source_1_desc",
        "eiag_energy_source_2_desc",
        "eiag_energy_source_3_desc",
        "eiag_energy_source_4_desc",
        "eiag_energy_source_5_desc",
        "eiag_energy_source_6_desc",
    ]
    generator_usecols = _select_usecols(generator_path, generator_usecols_desired)
    gen_df = pd.read_csv(generator_path, usecols=generator_usecols)

    # Emissions controls
    emissions_usecols_desired = [
        "eiaece_plant_id",
        "eiaece_equipment_type",
        "eiaece_equipment_type_desc",
        "eiaece_equipment_name",
        "eiaece_status",
        "eiaece_status_desc",
        "eiaece_inservice_date",
        "eiaece_steam_plant_type_desc",
        "eiaece_particulate_matter_ctrl_id",
        "eiaece_so2_control_id",
        "eiaece_nox_control_id",
        "eiaece_mercury_control_id",
    ]
    emissions_usecols = _select_usecols(emissions_path, emissions_usecols_desired)
    ctrl_df = pd.read_csv(emissions_path, usecols=emissions_usecols)

    return plant_df, gen_df, ctrl_df


def aggregate_generators(gen_df: pd.DataFrame, today: date) -> Dict[int, Dict[str, Any]]:
    if len(gen_df) == 0:
        return {}

    # Normalize required columns.
    plant_id_col = "eiag_plant_id"
    if plant_id_col not in gen_df.columns:
        raise ValueError(f"Missing required column {plant_id_col} in generator CSV.")

    nameplate_col = "eiag_nameplate_capacity_mw" if "eiag_nameplate_capacity_mw" in gen_df.columns else None
    if nameplate_col is not None:
        gen_df[nameplate_col] = pd.to_numeric(gen_df[nameplate_col], errors="coerce").fillna(0.0)

    # Create "technology label" per row (prefer desc).
    if "eiag_technology_desc" in gen_df.columns:
        gen_df["gen_technology"] = gen_df["eiag_technology_desc"]
    elif "eiag_technology_category" in gen_df.columns:
        gen_df["gen_technology"] = gen_df["eiag_technology_category"]
    else:
        gen_df["gen_technology"] = ""

    gen_df["gen_technology"] = gen_df["gen_technology"].map(_safe_str)

    # Status
    if "eiag_status_desc" in gen_df.columns:
        gen_df["gen_status"] = gen_df["eiag_status_desc"]
    else:
        gen_df["gen_status"] = gen_df.get("eiag_status", "")
    gen_df["gen_status"] = gen_df["gen_status"].map(_safe_str)

    # Energy sources (multi-column)
    energy_cols = [c for c in gen_df.columns if c.startswith("eiag_energy_source_") and c.endswith("_desc")]
    # Ensure stable ordering.
    energy_cols = sorted(energy_cols, key=lambda c: int(c.split("_")[3].split()[0]) if c.split("_")[3].isdigit() else c)

    # Age since operating date.
    operating_col = "eiag_operating_date" if "eiag_operating_date" in gen_df.columns else None
    if operating_col is None:
        gen_df["gen_years_since"] = np.nan
    else:
        operating_dt = pd.to_datetime(gen_df[operating_col], errors="coerce")
        gen_df["gen_years_since"] = (today.toordinal() - operating_dt.dt.date.map(date.toordinal)) / 365.25

    gen_df["gen_age_bucket"] = _years_since_bucket(gen_df["gen_years_since"])

    # Base counts per plant.
    grouped = gen_df.groupby(plant_id_col, dropna=False)
    generator_count = grouped.size().rename("generator_count")
    total_nameplate_mw = None
    if nameplate_col is not None:
        total_nameplate_mw = grouped[nameplate_col].sum().rename("total_nameplate_mw")

    # Top technologies by count.
    tech_counts = (
        gen_df.dropna(subset=["gen_technology"])
        .groupby([plant_id_col, "gen_technology"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Age buckets by plant+technology (for top teches).
    tech_age_counts = (
        gen_df.groupby([plant_id_col, "gen_technology", "gen_age_bucket"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Age buckets overall per plant.
    age_counts = (
        gen_df.groupby([plant_id_col, "gen_age_bucket"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Status mix per plant.
    status_counts = (
        gen_df.dropna(subset=["gen_status"])
        .groupby([plant_id_col, "gen_status"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Energy source counts per plant.
    energy_counts = None
    if energy_cols:
        energy_long = gen_df[[plant_id_col] + energy_cols].melt(
            id_vars=[plant_id_col], value_vars=energy_cols, value_name="energy_desc"
        )
        energy_long["energy_desc"] = energy_long["energy_desc"].map(_safe_str)
        energy_counts = (
            energy_long[energy_long["energy_desc"] != ""]
            .groupby([plant_id_col, "energy_desc"], dropna=False)
            .size()
            .reset_index(name="count")
        )

    # Materialize per plant dict.
    out: Dict[int, Dict[str, Any]] = {}

    plant_ids = generator_count.index.tolist()
    for pid in plant_ids:
        out[int(pid)] = {
            "generator_count": int(generator_count.loc[pid]),
            "total_nameplate_mw": float(total_nameplate_mw.loc[pid]) if total_nameplate_mw is not None else None,
        }

    # Attach top tech types.
    for pid, sub in tech_counts.sort_values(["count"], ascending=False).groupby(plant_id_col, dropna=False):
        sub2 = sub.sort_values(["count"], ascending=False).head(TOP_TECH_TYPES)
        top_tech = {row["gen_technology"]: int(row["count"]) for _, row in sub2.iterrows()}
        out[int(pid)]["top_generator_types"] = top_tech

    # Attach tech age buckets for top tech types.
    for pid, sub in tech_age_counts.groupby(plant_id_col, dropna=False):
        pid = int(pid)
        if pid not in out:
            continue
        top_tech = out[pid].get("top_generator_types", {})
        if not top_tech:
            continue
        tech_age: Dict[str, Dict[str, int]] = {}
        for _, row in sub.iterrows():
            tech = row["gen_technology"]
            if tech not in top_tech:
                continue
            tech_age.setdefault(tech, {})
            tech_age[tech][row["gen_age_bucket"]] = int(row["count"])
        out[pid]["generator_type_age_buckets"] = tech_age

    # Overall age buckets.
    for pid, sub in age_counts.groupby(plant_id_col, dropna=False):
        out[int(pid)]["age_buckets_generators"] = {r["gen_age_bucket"]: int(r["count"]) for _, r in sub.iterrows()}

    # Status mix.
    for pid, sub in status_counts.groupby(plant_id_col, dropna=False):
        pid = int(pid)
        out[pid]["operating_status_mix"] = {r["gen_status"]: int(r["count"]) for _, r in sub.iterrows()}

    # Energy sources.
    if energy_counts is not None:
        for pid, sub in energy_counts.groupby(plant_id_col, dropna=False):
            pid = int(pid)
            out[pid]["top_energy_sources"] = {
                r["energy_desc"]: int(r["count"]) for _, r in sub.sort_values(["count"], ascending=False).head(TOP_ENERGY_SOURCES).iterrows()
            }

    return out


def aggregate_controls(ctrl_df: pd.DataFrame, today: date) -> Dict[int, Dict[str, Any]]:
    if len(ctrl_df) == 0:
        return {}
    plant_id_col = "eiaece_plant_id"
    if plant_id_col not in ctrl_df.columns:
        raise ValueError(f"Missing required column {plant_id_col} in emissions controls CSV.")

    # Device label.
    if "eiaece_equipment_type_desc" in ctrl_df.columns:
        ctrl_df["ctrl_type"] = ctrl_df["eiaece_equipment_type_desc"]
    elif "eiaece_equipment_type" in ctrl_df.columns:
        ctrl_df["ctrl_type"] = ctrl_df["eiaece_equipment_type"]
    else:
        ctrl_df["ctrl_type"] = ""
    ctrl_df["ctrl_type"] = ctrl_df["ctrl_type"].map(_safe_str)

    # Status.
    if "eiaece_status_desc" in ctrl_df.columns:
        ctrl_df["ctrl_status"] = ctrl_df["eiaece_status_desc"]
    else:
        ctrl_df["ctrl_status"] = ctrl_df.get("eiaece_status", "")
    ctrl_df["ctrl_status"] = ctrl_df["ctrl_status"].map(_safe_str)

    # Age buckets from inservice.
    inservice_col = "eiaece_inservice_date" if "eiaece_inservice_date" in ctrl_df.columns else None
    if inservice_col is None:
        ctrl_df["ctrl_years_since"] = np.nan
    else:
        inservice_dt = pd.to_datetime(ctrl_df[inservice_col], errors="coerce")
        ctrl_df["ctrl_years_since"] = (today.toordinal() - inservice_dt.dt.date.map(date.toordinal)) / 365.25
    ctrl_df["ctrl_age_bucket"] = _years_since_bucket(ctrl_df["ctrl_years_since"])

    # Pollutant coverage (multi-possible per row).
    poll_id_cols = [
        c
        for c in [
            "eiaece_particulate_matter_ctrl_id",
            "eiaece_so2_control_id",
            "eiaece_nox_control_id",
            "eiaece_mercury_control_id",
        ]
        if c in ctrl_df.columns
    ]
    poll_map = {
        "eiaece_particulate_matter_ctrl_id": "PM",
        "eiaece_so2_control_id": "SO2",
        "eiaece_nox_control_id": "NOx",
        "eiaece_mercury_control_id": "Hg",
    }

    poll_long = None
    if poll_id_cols:
        poll_long = ctrl_df[[plant_id_col] + poll_id_cols].melt(
            id_vars=[plant_id_col], value_vars=poll_id_cols, value_name="ctrl_id"
        )
        poll_long["pollutant"] = poll_long["variable"].map(poll_map)
        # Filter to only rows where the control id is present.
        poll_long = poll_long[poll_long["ctrl_id"].notna() & (poll_long["ctrl_id"].astype(str).str.strip() != "")]

    # Base counts.
    grouped = ctrl_df.groupby(plant_id_col, dropna=False)
    control_device_count = grouped.size().rename("control_device_count")

    # Top control types.
    type_counts = (
        ctrl_df.dropna(subset=["ctrl_type"])
        .groupby([plant_id_col, "ctrl_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Age buckets by plant+control type.
    type_age_counts = (
        ctrl_df.groupby([plant_id_col, "ctrl_type", "ctrl_age_bucket"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Overall age buckets.
    age_counts = ctrl_df.groupby([plant_id_col, "ctrl_age_bucket"], dropna=False).size().reset_index(name="count")

    # Control status mix.
    status_counts = (
        ctrl_df.dropna(subset=["ctrl_status"])
        .groupby([plant_id_col, "ctrl_status"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Pollutant coverage counts.
    poll_counts = None
    if poll_long is not None and len(poll_long) > 0:
        poll_counts = poll_long.groupby([plant_id_col, "pollutant"], dropna=False).size().reset_index(name="count")

    out: Dict[int, Dict[str, Any]] = {}
    for pid in control_device_count.index.tolist():
        out[int(pid)] = {"control_device_count": int(control_device_count.loc[pid])}

    # Top device types.
    for pid, sub in type_counts.sort_values(["count"], ascending=False).groupby(plant_id_col, dropna=False):
        pid = int(pid)
        sub2 = sub.sort_values(["count"], ascending=False).head(TOP_CONTROL_TYPES)
        out[pid]["top_control_device_types"] = {r["ctrl_type"]: int(r["count"]) for _, r in sub2.iterrows()}

    # Device type age buckets.
    for pid, sub in type_age_counts.groupby(plant_id_col, dropna=False):
        pid = int(pid)
        top_types = out.get(pid, {}).get("top_control_device_types", {})
        if not top_types:
            continue
        ctrl_type_age: Dict[str, Dict[str, int]] = {}
        for _, r in sub.iterrows():
            t = r["ctrl_type"]
            if t not in top_types:
                continue
            ctrl_type_age.setdefault(t, {})
            ctrl_type_age[t][r["ctrl_age_bucket"]] = int(r["count"])
        out[pid]["control_type_age_buckets"] = ctrl_type_age

    # Overall age buckets.
    for pid, sub in age_counts.groupby(plant_id_col, dropna=False):
        out[int(pid)]["age_buckets_controls"] = {r["ctrl_age_bucket"]: int(r["count"]) for _, r in sub.iterrows()}

    # Status mix.
    for pid, sub in status_counts.groupby(plant_id_col, dropna=False):
        pid = int(pid)
        out[pid]["control_status_mix"] = {r["ctrl_status"]: int(r["count"]) for _, r in sub.iterrows()}

    # Pollutant coverage.
    if poll_counts is not None and len(poll_counts) > 0:
        for pid, sub in poll_counts.groupby(plant_id_col, dropna=False):
            pid = int(pid)
            out[pid]["control_coverage_by_pollutant"] = {r["pollutant"]: int(r["count"]) for _, r in sub.iterrows()}

    return out


def build_plant_context_bullets(
    plant_row: pd.Series,
    plant_id: int,
    gen_agg: Dict[int, Dict[str, Any]],
    ctrl_agg: Dict[int, Dict[str, Any]],
) -> Tuple[str, str]:
    """
    Returns (context_bullets_text, concise_features_text).
    concise_features_text is for prompt headers; context_bullets_text is longer.
    """
    # Plant categorical fields (choose whichever desc variants exist).
    sector_desc = _safe_str(plant_row.get("eiap_sector_desc", ""))
    sector = _safe_str(plant_row.get("eiap_sector", ""))
    reg_desc = _safe_str(plant_row.get("eiap_regulatory_status_desc", ""))
    reg = _safe_str(plant_row.get("eiap_regulatory_status", ""))
    nerc_region_desc = _safe_str(plant_row.get("eiap_nerc_region_desc", ""))
    nerc_region = _safe_str(plant_row.get("eiap_nerc_region", ""))
    ba_name = _safe_str(plant_row.get("eiap_balancing_authority_name", ""))
    water = _safe_str(plant_row.get("eiap_name_of_water_source", ""))
    purpose = _safe_str(plant_row.get("eiap_primary_purpose_naics_code", ""))

    plant_name = _safe_str(plant_row.get("eiap_plant_name", ""))
    city = _safe_str(plant_row.get("eiap_city", ""))
    state = _safe_str(plant_row.get("eiap_state", ""))
    county = _safe_str(plant_row.get("eiap_county", ""))
    grid_voltage_kv = _safe_str(plant_row.get("eiap_grid_voltage_kv", ""))
    transmission_owner = _safe_str(plant_row.get("eiap_transmission_owner", ""))
    energy_storage = _safe_str(plant_row.get("eiap_energy_storage", ""))

    ash_status_desc = _safe_str(plant_row.get("eiap_ash_impoundment_status_desc", ""))
    ash_status = _safe_str(plant_row.get("eiap_ash_impoundment_status", ""))
    ash_impounded = _safe_str(plant_row.get("eiap_ash_impoundment", ""))
    ash_lined = _safe_str(plant_row.get("eiap_ash_impoundment_lined", ""))

    # Generators summary.
    gen = gen_agg.get(int(plant_id), {})
    generator_count = int(gen.get("generator_count", 0) or 0)
    total_nameplate_mw = gen.get("total_nameplate_mw", None)
    total_nameplate_mw_str = ""
    if total_nameplate_mw is not None:
        total_nameplate_mw_str = f"{float(total_nameplate_mw):.2f} MW"

    top_gen_types = gen.get("top_generator_types", {}) or {}
    gen_age_buckets = gen.get("age_buckets_generators", {}) or {}
    status_mix = gen.get("operating_status_mix", {}) or {}
    energy_sources = gen.get("top_energy_sources", {}) or {}
    gen_type_age_buckets = gen.get("generator_type_age_buckets", {}) or {}

    # Controls summary.
    ctrl = ctrl_agg.get(int(plant_id), {})
    control_count = int(ctrl.get("control_device_count", 0) or 0)
    pollutant_coverage = ctrl.get("control_coverage_by_pollutant", {}) or {}
    top_ctrl_types = ctrl.get("top_control_device_types", {}) or {}
    ctrl_age_buckets = ctrl.get("age_buckets_controls", {}) or {}
    ctrl_status_mix = ctrl.get("control_status_mix", {}) or {}
    ctrl_type_age_buckets = ctrl.get("control_type_age_buckets", {}) or {}

    lines: List[str] = []
    # Plant header context.
    addr_bits = [x for x in [city, state, county] if x]
    addr = ", ".join(addr_bits)
    name_bit = f"'{plant_name}'" if plant_name else "Unknown name"
    lines.append(f"Plant ID {plant_id}: {name_bit} ({addr})" if addr else f"Plant ID {plant_id}: {name_bit}")

    plant_cat_bits = []
    if sector_desc:
        plant_cat_bits.append(f"sector={sector_desc}")
    elif sector:
        plant_cat_bits.append(f"sector={sector}")
    if reg_desc:
        plant_cat_bits.append(f"regulatory_status={reg_desc}")
    elif reg:
        plant_cat_bits.append(f"regulatory_status={reg}")
    if nerc_region_desc:
        plant_cat_bits.append(f"nerc_region={nerc_region_desc}")
    elif nerc_region:
        plant_cat_bits.append(f"nerc_region={nerc_region}")
    if ba_name:
        plant_cat_bits.append(f"balancing_authority={ba_name}")
    if water:
        plant_cat_bits.append(f"water_source={water}")
    if purpose:
        plant_cat_bits.append(f"primary_purpose_naics={purpose}")
    if grid_voltage_kv:
        plant_cat_bits.append(f"grid_voltage_kv={grid_voltage_kv}")
    if transmission_owner:
        plant_cat_bits.append(f"transmission_owner={transmission_owner}")
    if energy_storage:
        plant_cat_bits.append(f"energy_storage={energy_storage}")
    if ash_status_desc:
        plant_cat_bits.append(f"ash_impoundment_status={ash_status_desc}")
    elif ash_status:
        plant_cat_bits.append(f"ash_impoundment_status={ash_status}")
    if ash_impounded:
        plant_cat_bits.append(f"ash_impoundment_present={ash_impounded}")
    if ash_lined:
        plant_cat_bits.append(f"ash_impoundment_lined={ash_lined}")
    if plant_cat_bits:
        lines.append("Plant categorical attributes: " + "; ".join(plant_cat_bits))

    # Generator asset summary.
    if generator_count == 0:
        lines.append("Generators: no generator rows found for this plant in the input data.")
    else:
        lines.append(
            f"Generators: {generator_count} assets; total_nameplate_capacity={total_nameplate_mw_str or 'unknown'}."
        )
        if top_gen_types:
            lines.append(
                "Generator types (top counts): "
                + _top_counts_to_str({k: int(v) for k, v in top_gen_types.items()}, top_n=TOP_TECH_TYPES)
            )

        if gen_age_buckets:
            lines.append("Generator age buckets (overall): " + _top_counts_to_str({k: int(v) for k, v in gen_age_buckets.items()}, top_n=10))
        if status_mix:
            lines.append("Generator operating status mix: " + _top_counts_to_str(status_mix, top_n=TOP_STATUS_TYPES))
        if energy_sources:
            lines.append("Generator energy sources (top): " + _top_counts_to_str(energy_sources, top_n=TOP_ENERGY_SOURCES))

        if gen_type_age_buckets:
            # For each top type, add compact age distribution.
            compact_age_bits = []
            for tech, total in list(top_gen_types.items()):
                age_map = gen_type_age_buckets.get(tech, {})
                if not age_map:
                    continue
                # order: <=10, 11-25, >25, unknown
                ordered = [("<=10", 0), ("11-25", 0), (">25", 0), ("unknown", 0)]
                parts = []
                for b, _ in ordered:
                    if b in age_map and int(age_map[b]) > 0:
                        parts.append(f"{b}:{int(age_map[b])}")
                if parts:
                    compact_age_bits.append(f"{tech} ages({', '.join(parts)})")
            if compact_age_bits:
                lines.append("Generator type age detail: " + "; ".join(compact_age_bits))

    # Emissions controls summary.
    if control_count == 0:
        lines.append("Emissions controls: no emissions control rows found for this plant in the input data.")
    else:
        lines.append(f"Emissions controls: {control_count} device assets.")
        if pollutant_coverage:
            lines.append(
                "Pollutants covered (device counts by non-empty control IDs): "
                + _top_counts_to_str(pollutant_coverage, top_n=10)
            )
        if top_ctrl_types:
            lines.append(
                "Control device types (top counts): "
                + _top_counts_to_str({k: int(v) for k, v in top_ctrl_types.items()}, top_n=TOP_CONTROL_TYPES)
            )
        if ctrl_age_buckets:
            lines.append("Control age buckets (overall): " + _top_counts_to_str({k: int(v) for k, v in ctrl_age_buckets.items()}, top_n=10))
        if ctrl_status_mix:
            lines.append("Control operating status mix: " + _top_counts_to_str(ctrl_status_mix, top_n=TOP_STATUS_TYPES))
        if ctrl_type_age_buckets and top_ctrl_types:
            compact_ctrl_age_bits = []
            for ctrl_type, _ in list(top_ctrl_types.items()):
                age_map = ctrl_type_age_buckets.get(ctrl_type, {})
                if not age_map:
                    continue
                ordered = [("<=10", 0), ("11-25", 0), (">25", 0), ("unknown", 0)]
                parts = []
                for b, _ in ordered:
                    if b in age_map and int(age_map[b]) > 0:
                        parts.append(f"{b}:{int(age_map[b])}")
                if parts:
                    compact_ctrl_age_bits.append(f"{ctrl_type} ages({', '.join(parts)})")
            if compact_ctrl_age_bits:
                lines.append("Control type age detail: " + "; ".join(compact_ctrl_age_bits))

    # Long context bullets for model consumption.
    context_bullets_text = "\n".join([f"- {l}" for l in lines])

    concise_features = "; ".join([x for x in [plant_name, city + " " + state if city and state else "", addr_bits[0] if addr_bits else ""] if x])
    return context_bullets_text, concise_features


def build_phi3_prompt(plant_id: int, context_bullets: str, preset_name: str) -> str:
    system = (
        "You are a power-plant data analyst. Write for a technical audience. "
        "Use ONLY the provided CONTEXT. Do not invent equipment, pollutants, capacities, counts, or dates. "
        "Prefer concrete statements using the given counts and age buckets. "
        "Output must be a markdown bullet list. "
        "If some information is missing in CONTEXT, omit it rather than guessing."
    )
    user = (
        f"Preset: {preset_name}\n\n"
        f"CONTEXT (plant-by-plant structured facts):\n{context_bullets}\n\n"
        "TASK:\n"
        "1) Produce 6-12 concise markdown bullets describing the plant.\n"
        "2) Cover: plant categorical attributes; generator fleet composition (types, counts, age buckets, and status mix); "
        "3) Cover emissions controls (device types, pollutants covered, age buckets, and status mix).\n"
        "4) Use the facts exactly as stated in CONTEXT; no speculation.\n"
        "5) Start every bullet with '-' and do not include headings or code fences."
    )

    # We pass these as chat messages to llama-cpp-python. This function returns a single string
    # to store in the output CSV as the "prompt payload" (for reproducibility/debug).
    # Note: the actual model call will use messages, not this literal string formatting.
    return f"<|system|>\n{system}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>"


def run_model_on_plants(
    model: Llama,
    plant_df: pd.DataFrame,
    gen_agg: Dict[int, Dict[str, Any]],
    ctrl_agg: Dict[int, Dict[str, Any]],
    preset_name: str,
    preset: Preset,
    test_mode: bool,
    test_sample_size: int,
    test_seed: int,
    output_path: str,
    dry_run: bool = False,
):
    plant_ids = plant_df["eiap_plant_id"].dropna().astype(int).unique().tolist()
    if test_mode:
        rng = np.random.default_rng(test_seed)
        if len(plant_ids) > test_sample_size:
            plant_ids = rng.choice(plant_ids, size=test_sample_size, replace=False).tolist()
        else:
            plant_ids = sorted(plant_ids)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["eiap_plant_id", "preset", "prompt", "llm_output"])
        writer.writeheader()

        # Iterate in deterministic order for reproducibility.
        for i, pid in enumerate(sorted(plant_ids), start=1):
            plant_rows = plant_df[plant_df["eiap_plant_id"].astype(int) == int(pid)]
            if len(plant_rows) == 0:
                continue
            plant_row = plant_rows.iloc[0]

            context_bullets, _ = build_plant_context_bullets(plant_row, int(pid), gen_agg, ctrl_agg)
            prompt_payload = build_phi3_prompt(int(pid), context_bullets, preset_name)

            if dry_run:
                llm_text = ""
            else:
                system_text = (
                    "You are a power-plant data analyst. Write for a technical audience. "
                    "Use ONLY the provided CONTEXT. Do not invent equipment, pollutants, capacities, counts, or dates. "
                    "Prefer concrete statements using the given counts and age buckets. "
                    "Output must be a markdown bullet list. "
                    "If some information is missing in CONTEXT, omit it rather than guessing."
                )
                user_text = (
                    f"CONTEXT (plant-by-plant structured facts):\n{context_bullets}\n\n"
                    "TASK:\n"
                    "1) Produce 6-12 concise markdown bullets describing the plant.\n"
                    "2) Cover: plant categorical attributes; generator fleet composition (types, counts, age buckets, and status mix); "
                    "3) Cover emissions controls (device types, pollutants covered, age buckets, and status mix).\n"
                    "4) Use the facts exactly as stated in CONTEXT; no speculation.\n"
                    "5) Start every bullet with '-' and do not include headings or code fences."
                )

                resp = model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_text},
                        {"role": "user", "content": user_text},
                    ],
                    temperature=preset.temperature,
                    top_p=preset.top_p,
                    top_k=preset.top_k,
                    repeat_penalty=preset.repeat_penalty,
                    max_tokens=preset.max_tokens,
                    stop=["<|end|>"],
                )
                llm_text = resp["choices"][0]["message"]["content"] if resp else ""

            writer.writerow(
                {
                    "eiap_plant_id": int(pid),
                    "preset": preset_name,
                    "prompt": prompt_payload,
                    "llm_output": llm_text,
                }
            )

            if dry_run:
                print(f"[dry_run] {i}/{len(plant_ids)} plant_id={pid} prompt_len={len(prompt_payload)}")
            else:
                print(f"[{i}/{len(plant_ids)}] plant_id={pid} done (output_len={len(llm_text or '')})")


def main():
    parser = argparse.ArgumentParser(description="Local LLM plant descriptor (Phi-3 GGUF).")
    parser.add_argument("--model_path", default=MODEL_PATH_DEFAULT, help="Path to Phi-3 GGUF file.")
    parser.add_argument("--preset", choices=["bronze", "silver", "gold"], default="silver", help="Sampling/prompt preset.")
    parser.add_argument("--test_mode", action="store_true", help="Process a random sample of 100 plants.")
    parser.add_argument("--test_sample_size", type=int, default=100, help="Random sample size for --test_mode.")
    parser.add_argument("--test_seed", type=int, default=123, help="Seed for --test_mode sampling.")
    parser.add_argument("--n_ctx", type=int, default=4096, help="Model context length passed to llama-cpp-python.")
    parser.add_argument("--n_threads", type=int, default=None, help="Threads for generation. Default: auto.")
    parser.add_argument("--output_dir", default=".", help="Output directory for the resulting CSV.")
    parser.add_argument("--dry_run", action="store_true", help="Build prompts and write CSV without calling the model.")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    preset = PRESETS[args.preset]

    plant_df, gen_df, ctrl_df = read_dataframes()

    today = date.today()
    gen_agg = aggregate_generators(gen_df, today=today)
    ctrl_agg = aggregate_controls(ctrl_df, today=today)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"plant_descriptions_{args.preset}_{timestamp}.csv"
    output_path = os.path.join(args.output_dir, out_name)

    threads = args.n_threads
    if threads is None:
        threads = max(1, min(8, os.cpu_count() or 1))

    print(f"Loading model: {args.model_path}")
    model = Llama(
        model_path=args.model_path,
        n_ctx=args.n_ctx,
        n_threads=threads,
        verbose=False,
    )

    run_model_on_plants(
        model=model,
        plant_df=plant_df,
        gen_agg=gen_agg,
        ctrl_agg=ctrl_agg,
        preset_name=args.preset,
        preset=preset,
        test_mode=args.test_mode,
        test_sample_size=args.test_sample_size,
        test_seed=args.test_seed,
        output_path=output_path,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

