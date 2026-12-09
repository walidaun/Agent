"""
Mechanical properties calculation tools.

This module contains all the calculation functions from the Jupyter notebook:
- get_formation_and_tops
- select_curve
- Calculate_mechanical_Prop
- calculate_mechanical_properties_mean
- create_facies_plot
"""

import base64
import csv
import os
import uuid
import pandas as pd
import lasio
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for server/worker threads
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path
import json
import time
import re
from difflib import SequenceMatcher

from scipy import integrate
from langchain_core.tools import tool
from openai import OpenAI

from app.agent.context import emit_progress
from app.core.config import PLOTS_DIR, API_BASE_URL
from app.agent.memagent.measurements import (
    load_measurements, describe_measurements, best_pp_method, describe_validation,
    validate as validate_measurements,
)


# Path to MemAgent data folder
MEMAGENT_DIR = Path(__file__).parent
FORMATION_TOPS_PATH = MEMAGENT_DIR / "data" / "formation_tops.csv"
CURVE_ALIASES_FILE = MEMAGENT_DIR / "curve_aliases.json"

# Depth unit conversion: 1 ft = 0.3048 m, 1 m = 3.28084 ft
FT_TO_M = 0.3048
M_TO_FT = 3.28084

# LAS header unit strings we treat as feet or meters (after .strip().lower())
DEPTH_UNIT_FEET = ("f", "ft", "feet", "foot")
DEPTH_UNIT_METERS = ("m", "meter", "meters", "metre", "metres")

# LAS file cache: path -> (las, timestamp). Entries expire after this many seconds.
LAS_CACHE_MAX_AGE_SECONDS = 600  # 10 minutes
_las_cache: Dict[str, Tuple[lasio.LASFile, float]] = {}

# MechProp computation cache: key -> (MechProp, logData, timestamp).
MECHPROP_CACHE_MAX_AGE_SECONDS = 600  # 10 minutes
_mechprop_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, float]] = {}


def _get_or_read_las(las_file_path: str) -> lasio.LASFile:
    """
    Return cached LAS file for path or read and cache it. Entries expire after LAS_CACHE_MAX_AGE_SECONDS.
    """
    path = os.path.abspath(las_file_path)
    now = time.time()
    if path in _las_cache:
        las, ts = _las_cache[path]
        if now - ts <= LAS_CACHE_MAX_AGE_SECONDS:
            return las
        del _las_cache[path]
    las = lasio.read(las_file_path)
    _las_cache[path] = (las, now)
    return las


def _normalize_depth_unit(unit_raw: str) -> Optional[str]:
    unit = (unit_raw or "").strip().lower()
    if not unit:
        return None
    if unit in DEPTH_UNIT_FEET:
        return "ft"
    if unit in DEPTH_UNIT_METERS:
        return "m"
    return None


# Physical plausibility limits applied after unit normalization (DT/DTS µs/ft, RHOB g/cc, NPHI v/v).
QC_LOG_LIMITS: Dict[str, Tuple[float, float]] = {
    "DT": (40.0, 200.0),
    "DTS": (60.0, 500.0),
    "RHOB": (1.5, 3.1),
    "NPHI": (-0.15, 1.0),
}


def _is_per_meter_slowness(unit: Optional[str]) -> bool:
    u = (unit or "").strip().upper().replace("µ", "U").replace("μ", "U")
    return u in ("US/M", "USEC/M", "US/METER", "US/METRE")


def _is_kg_per_m3(unit: Optional[str]) -> bool:
    u = (unit or "").strip().upper().replace(" ", "")
    return u in ("KG/M3", "KG/M^3", "K/M3", "KGM3")


def _detect_depth_unit(las: lasio.LASFile, depth_curve_mnemonic: Optional[str] = None) -> str:
    """
    Detect LAS depth unit from ~Curve section only (same section as get_curves_information).
    Iterates las.curves, finds the depth curve (DEPT/DEPTH/MD or DEPT.FT/DEPT.M), returns "ft" or "m".
    """
    depth_names = ("DEPT", "DEPTH", "MD")
    try:
        for curve in las.curves:
            mn = (getattr(curve, "mnemonic", "") or "").upper().strip()
            is_depth = mn in depth_names or mn.startswith("DEPT") or mn.startswith("DEPTH") or mn == "MD" or mn.startswith("MD.")
            if not is_depth:
                continue
            # Same curve section as get_curves_information: read MNEM.UNIT directly
            if ".FT" in mn or mn.endswith(".F"):
                return "ft"
            if ".M" in mn or mn.endswith(".M"):
                return "m"
            unit_raw = (getattr(curve, "unit", "") or "").strip()
            u = _normalize_depth_unit(unit_raw)
            if u:
                return u
        # First curve as fallback (usually depth)
        if las.curves:
            c = las.curves[0]
            mn = (getattr(c, "mnemonic", "") or "").upper().strip()
            if ".FT" in mn or mn.endswith(".F"):
                return "ft"
            if ".M" in mn or mn.endswith(".M"):
                return "m"
            u = _normalize_depth_unit((getattr(c, "unit", "") or "").strip())
            if u:
                return u
    except (TypeError, AttributeError):
        pass
    return "m"


def get_well_information(las_file_path: str) -> str:
    """
    Read LAS file and return ~Well section metadata for the user.

    Args:
        las_file_path: Path to the LAS file.

    Returns:
        Plain text listing well header items: mnemonic, unit, value, description
        (e.g. STRT [FT] = 600.5 : START DEPTH). One line per item.
    """
    try:
        las = _get_or_read_las(las_file_path)
    except Exception as e:
        return f"ERROR: Could not read LAS file: {e}"
    lines = ["WELL INFORMATION (from LAS ~Well section)", ""]
    try:
        for item in las.well:
            mnemonic = getattr(item, "mnemonic", "") or ""
            unit = (getattr(item, "unit", "") or "").strip()
            value = getattr(item, "value", "")
            descr = (getattr(item, "descr", "") or "").strip()
            unit_str = f" [{unit}]" if unit else ""
            descr_str = f" : {descr}" if descr else ""
            lines.append(f"  {mnemonic}{unit_str} = {value}{descr_str}")
    except Exception as e:
        return f"ERROR: Could not read well section: {e}"
    return "\n".join(lines)


def get_curves_information(las_file_path: str) -> str:
    """
    Read LAS file and return ~Curve section metadata for the user.

    Args:
        las_file_path: Path to the LAS file.

    Returns:
        Plain text listing each curve: mnemonic, unit, description
        (e.g. DEPT [FT] : MEASURED DEPTH). One line per curve.
    """
    try:
        las = _get_or_read_las(las_file_path)
    except Exception as e:
        return f"ERROR: Could not read LAS file: {e}"
    lines = ["CURVES INFORMATION (from LAS ~Curve section)", ""]
    try:
        for curve in las.curves:
            mnemonic = getattr(curve, "mnemonic", "") or ""
            unit = (getattr(curve, "unit", "") or "").strip()
            descr = (getattr(curve, "descr", "") or "").strip()
            unit_str = f" [{unit}]" if unit else ""
            descr_str = f" : {descr}" if descr else ""
            lines.append(f"  {mnemonic}{unit_str}{descr_str}")
    except Exception as e:
        return f"ERROR: Could not read curves section: {e}"
    return "\n".join(lines)


# Maximally distinct formation colors (no similar blues/purples/oranges/neutrals).
# Cycle used if there are more formations than colors.
FACIES_COLOR_PALETTE = [
    "#E6194B", "#3CB44B", "#FFE119", "#4363D8", "#F58231", "#911EB4",
    "#42D4F4", "#F032E6", "#BFEF45", "#FABED4", "#469990", "#DCBEFF",
    "#9A6324", "#FFFAC8", "#800000", "#AAFFC3", "#808000", "#FFD8B1",
    "#000075", "#A9A9A9", "#E6BEFF", "#1F77B4", "#FF7F0E", "#2CA02C",
    "#D62728", "#9467BD", "#8C564B", "#17BECF",
]

# Lithology dictionary (from notebook)
LITHOLOGY_DICT = {
    3120: "SSH", 3000: "S", 7100: "SH", 1600: "SHS", 3360: "SSH", 6860: "SH",
    2180: "S", 1860: "SHS", 2060: "SH", 2480: "SSH", 7200: "LSSH", 6780: "LS",
    2140: "SSH", 6580: "LSSH", 3100: "SSH", 7280: "LS", 1400: "SSS", 2360: "SSH",
    1340: "S", 2800: "S", 7440: "LS", 6960: "LS", 3340: "SSH", 7320: "LS",
    7170: "SH", 3500: "S", 2440: "SSH", 2400: "SSH", 1000: "LS", 2420: "S",
    2600: "SSS", 2000: "S", 7200: "LS", 2810: "S"
}

# Single source of truth for curve aliases. Edit curve_aliases.json to add/change aliases.
_CURVE_ALIASES: Dict[str, Any] = {}
try:
    with open(CURVE_ALIASES_FILE, encoding="utf-8") as _f:
        _CURVE_ALIASES = json.load(_f)
except (FileNotFoundError, json.JSONDecodeError):
    pass


def load_curve_aliases() -> Dict[str, List[str]]:
    """Load curve type -> list of mnemonic aliases from curve_aliases.json."""
    if not CURVE_ALIASES_FILE.exists():
        return {}
    with open(CURVE_ALIASES_FILE, encoding="utf-8") as f:
        return json.load(f)


def detect_curve_duplicates(
    las_curves: List[str],
    alias_dict: Dict[str, Any],
) -> Dict[str, List[str]]:
    """
    For each curve family (e.g. DT, RHOB), find which aliases appear in the LAS file.

    Args:
        las_curves: List of curve mnemonics from the LAS file.
        alias_dict: Map of curve type -> alias config. Supports both:
                    - new format: {type: {primary:[...], secondary:[...], units:[...]}}
                    - legacy flat format: {type: [list of aliases]}

    Returns:
        Dict mapping curve type to list of matching curve names found in las_curves.
        Only includes types where at least one alias was found.
        Empty list for a type means no match; length 1 = single curve; length >= 2 = duplicates.
    """
    las_upper_to_original = {c.upper().strip(): c for c in las_curves}
    result: Dict[str, List[str]] = {}
    for curve_type, config in alias_dict.items():
        if isinstance(config, dict):
            aliases = config.get("primary", []) + config.get("secondary", [])
        else:
            aliases = config  # backwards compat: flat list
        found = []
        for alias in aliases:
            key = alias.upper().strip()
            if key in las_upper_to_original:
                original = las_upper_to_original[key]
                if original not in found:
                    found.append(original)
        if found:
            result[curve_type] = found
    return result


def create_curve_comparison_plot(
    las_file_path: str,
    curve_family: str,
    curve_mnemonics: List[str],
    output_path: str,
) -> str:
    """
    Plot multiple curves vs depth on the same axes for visual comparison (e.g. duplicate sonic curves).

    Args:
        las_file_path: Path to the LAS file.
        curve_family: Label for the curve type (e.g. "DT").
        curve_mnemonics: List of curve mnemonics to plot (e.g. ["DT", "DTCO"]).
        output_path: Path to save the PNG.

    Returns:
        output_path on success.
    """
    las = _get_or_read_las(las_file_path)
    df = las.df().reset_index()
    # Depth is typically the first column (index) after reset_index
    depth_col = df.columns[0]
    depth = df[depth_col].astype(float)

    fig, ax = plt.subplots(figsize=(8, 10))
    for mnem in curve_mnemonics:
        if mnem not in df.columns:
            # Try match by case-insensitive or prefix (lasio sometimes appends :1, :2)
            col = None
            for c in df.columns:
                if c.upper() == mnem.upper() or c.upper().startswith(mnem.upper() + ":"):
                    col = c
                    break
            if col is None:
                continue
            mnem = col
        series = df[mnem].astype(float)
        valid = series.notna()
        if valid.any():
            ax.plot(series[valid], depth[valid], "-", label=mnem, linewidth=1.2)
    ax.set_ylabel("Depth", fontsize=11)
    ax.set_xlabel(curve_family, fontsize=11)
    ax.invert_yaxis()
    ax.legend(loc="best", fontsize=10)
    ax.grid(True)
    ax.set_title(f"Comparison: {curve_family} curves", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def get_formation_and_tops(las_file_path: str) -> Tuple[lasio.LASFile, pd.DataFrame, str]:
    """
    Read LAS file and load formation data.

    Args:
        las_file_path: Path to LAS file

    Returns:
        Tuple of (las, formation_details, depth_unit)
        - las: lasio LASFile object
        - formation_details: DataFrame with columns [FormationName, MD_Top, FormationCode, MD_Bottom, LithoCode]
        - depth_unit: "ft" or "m" (detected from LAS header)

    Raises:
        FileNotFoundError: If LAS file or formation tops CSV not found
        ValueError: If well API not found in formation tops or unexpected depth unit
    """
    # Read LAS file (cached with time-based expiry)
    las = _get_or_read_las(las_file_path)

    # Load formation tops CSV
    if not FORMATION_TOPS_PATH.exists():
        raise FileNotFoundError(f"Formation tops CSV not found at {FORMATION_TOPS_PATH}")

    formationtops = pd.read_csv(FORMATION_TOPS_PATH)

    # Get well API from LAS
    well_name = las.well['API'].value

    # Filter formation tops by well API
    filtered_data = formationtops[formationtops['API_UWI_12'] == well_name]

    if filtered_data.empty:
        # Return empty DataFrame with correct columns if no formation data found
        depth_curve_mnemonic = None
        curve_names = [c.mnemonic for c in las.curves]
        for name in ["DEPT", "DEPTH", "MD"]:
            if name in curve_names:
                depth_curve_mnemonic = name
                break
        if depth_curve_mnemonic is None and las.curves:
            depth_curve_mnemonic = las.curves[0].mnemonic
        depth_unit = _detect_depth_unit(las, depth_curve_mnemonic)
        return (
            las,
            pd.DataFrame(columns=['FormationName', 'MD_Top', 'FormationCode', 'MD_Bottom', 'LithoCode']),
            depth_unit,
        )

    # Extract relevant columns
    formation_details = filtered_data[['FormationName', 'MD_Top', 'FormationCode']].copy()
    formation_details = formation_details.sort_values(by='MD_Top', ascending=True)

    # Calculate MD_Bottom (top of next formation)
    formation_details['MD_Bottom'] = formation_details['MD_Top'].shift(-1)

    # Map formation codes to lithology
    formation_details['LithoCode'] = formation_details['FormationCode'].map(LITHOLOGY_DICT).fillna('None')

    # Get depth unit from LAS (depth curve unit, fallback to ~Well STRT/STOP/STEP)
    depth_curve_mnemonic = None
    curve_names = [c.mnemonic for c in las.curves]
    for name in ["DEPT", "DEPTH", "MD"]:
        if name in curve_names:
            depth_curve_mnemonic = name
            break
    if depth_curve_mnemonic is None:
        depth_curve_mnemonic = las.curves[0].mnemonic
    depth_unit = _detect_depth_unit(las, depth_curve_mnemonic)

    if depth_unit == "ft":
        max_depth_native = las.depth_ft.max()
    else:
        max_depth_native = las.depth_m.max()

    # Set bottom of last formation to max depth (in native unit for now)
    formation_details.at[formation_details.index[-1], "MD_Bottom"] = max_depth_native

    # Normalize to meters internally (mechanical property correlations assume metric)
    if depth_unit == "ft":
        formation_details["MD_Top"] = formation_details["MD_Top"].astype(float) * FT_TO_M
        formation_details["MD_Bottom"] = formation_details["MD_Bottom"].astype(float) * FT_TO_M

    return las, formation_details, depth_unit


def select_curve(
    las,
    curve_type: str,
    curve_selections: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Select curve from LAS file based on priority matching or user override.
    Reads alias config from _CURVE_ALIASES (loaded from curve_aliases.json at import).

    Priority:
      1. User override (curve_selections) — exact mnemonic match
      2. Primary aliases — exact mnemonic + unit match
      3. Secondary aliases — exact mnemonic + unit match
      4. Primary aliases — exact mnemonic, any unit (blank-unit LAS fallback)
      5. Secondary aliases — exact mnemonic, any unit (blank-unit LAS fallback)
    """
    if not _CURVE_ALIASES:
        raise ValueError("curve_aliases.json not loaded. Cannot select curves.")

    # User override: check curve_selections first
    if curve_selections and curve_type in curve_selections:
        chosen = curve_selections[curve_type]
        for m in las.curves:
            if m.mnemonic.upper() == chosen.upper():
                return m.mnemonic
        # Fall through to auto-selection if chosen mnemonic not in LAS

    config = _CURVE_ALIASES.get(curve_type)
    if not config:
        raise ValueError(f"Unknown curve type: {curve_type}. Valid types: {list(_CURVE_ALIASES.keys())}")

    primary = config.get("primary", [])
    secondary = config.get("secondary", [])
    valid_units = [u.upper() for u in config.get("units", [])]

    # Priority 1: Primary aliases — exact mnemonic + unit match
    for mnemonic in primary:
        for curve in las.curves:
            if curve.mnemonic.upper() == mnemonic.upper() and curve.unit.upper() in valid_units:
                return curve.mnemonic

    # Priority 2: Secondary aliases — exact mnemonic + unit match
    for mnemonic in secondary:
        for curve in las.curves:
            if curve.mnemonic.upper() == mnemonic.upper() and curve.unit.upper() in valid_units:
                return curve.mnemonic

    # Priority 3: Primary aliases — exact mnemonic, any unit (blank-unit LAS fallback)
    for mnemonic in primary:
        for curve in las.curves:
            if curve.mnemonic.upper() == mnemonic.upper():
                return curve.mnemonic

    # Priority 4: Secondary aliases — exact mnemonic, any unit (blank-unit LAS fallback)
    for mnemonic in secondary:
        for curve in las.curves:
            if curve.mnemonic.upper() == mnemonic.upper():
                return curve.mnemonic

    return None


def Calculate_mechanical_Prop(
    las: lasio.LASFile,
    formation_details: pd.DataFrame,
    curve_selections: Optional[Dict[str, str]] = None,
    las_file_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate mechanical properties from LAS curves.

    Args:
        las: lasio LASFile object
        formation_details: DataFrame with formation information
        curve_selections: Optional dict mapping curve type -> mnemonic (e.g. {"DT": "DTCO"}) when user chose among duplicates.
        las_file_path: Optional path to LAS file, used as cache key.

    Returns:
        Tuple of (MechProp, logData)
        - MechProp: DataFrame with mechanical properties [DEPT, Formation Code, Formation, G, YM, PRa, K, UCS, Coh, FA]
        - logData: DataFrame with log data and calculated curves [DEPT, DT, RHOB, DTS, NPHI, VP, VS, VPVS, Formation, Lithology, Formation Code]

    Raises:
        ValueError: If no valid curves selected
        KeyError: If selected curves not found in LAS file
    """
    # Cache check
    if las_file_path:
        import json as _json
        _key = f"{os.path.abspath(las_file_path)}|{_json.dumps(curve_selections, sort_keys=True) if curve_selections else ''}"
        _now = time.time()
        if _key in _mechprop_cache:
            _mp, _ld, _ts = _mechprop_cache[_key]
            if _now - _ts <= MECHPROP_CACHE_MAX_AGE_SECONDS:
                return _mp.copy(), _ld.copy()
            del _mechprop_cache[_key]

    # Select curves (user override or auto-selection)
    DEPT = select_curve(las, "DEPT", curve_selections=curve_selections)
    DT = select_curve(las, "DT", curve_selections=curve_selections)
    RHOB = select_curve(las, "RHOB", curve_selections=curve_selections)
    DTS = select_curve(las, "DTS", curve_selections=curve_selections)
    NPHI = select_curve(las, "NPHI", curve_selections=curve_selections)
    # Never use the compressional log as shear (would give VS = VP and invalid moduli)
    if DTS and DT and DTS.upper() == DT.upper():
        DTS = None

    # Build selected logs dictionary
    selected_logs = {}
    if DEPT: selected_logs['DEPT'] = DEPT
    if DT: selected_logs['DT'] = DT
    if RHOB: selected_logs['RHOB'] = RHOB
    if DTS: selected_logs['DTS'] = DTS
    if NPHI: selected_logs['NPHI'] = NPHI

    if not selected_logs:
        raise ValueError("No valid curves selected. Cannot proceed with mechanical property calculations.")

    # Extract log data
    WellLogDf = las.df().reset_index()
    try:
        logData = WellLogDf[list(selected_logs.values())].copy()
    except KeyError as e:
        raise KeyError(f"Error selecting curves from LAS file: {e}")

    logData.columns = list(selected_logs.keys())

    # Normalize depth to meters (mechanical property correlations assume metric)
    depth_unit = _detect_depth_unit(las, DEPT)
    if depth_unit == "ft":
        logData["DEPT"] = logData["DEPT"].astype(float) * FT_TO_M

    # Normalize units: DT/DTS -> µs/ft, RHOB -> g/cc, NPHI -> v/v
    DT_unit = las.curves[DT].unit if DT else None
    DTS_unit = las.curves[DTS].unit if DTS else None
    RHOB_unit = las.curves[RHOB].unit if RHOB else None
    NPHI_unit = las.curves[NPHI].unit if NPHI else None

    for col in ("DEPT", "DT", "DTS", "RHOB", "NPHI"):
        if col in logData.columns:
            logData[col] = pd.to_numeric(logData[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    for col, unit in (("DT", DT_unit), ("DTS", DTS_unit)):
        if col in logData.columns and _is_per_meter_slowness(unit):
            logData[col] = logData[col] * FT_TO_M  # µs/m -> µs/ft
    if 'RHOB' in logData.columns:
        if _is_kg_per_m3(RHOB_unit) or logData['RHOB'].median() > 100:
            logData['RHOB'] = logData['RHOB'] * 0.001  # kg/m3 -> g/cc
    if 'NPHI' in logData.columns:
        nphi_u = (NPHI_unit or "").strip().upper()
        if nphi_u in ("%", "PU", "P.U.", "PERCENT") or logData['NPHI'].median() > 1.0:
            logData['NPHI'] = logData['NPHI'] / 100.0  # percent -> v/v

    # QC: null out physically implausible log samples
    qc_stats: Dict[str, int] = {"rows_total": int(len(logData))}
    for col, (lo, hi) in QC_LOG_LIMITS.items():
        if col in logData.columns:
            bad = logData[col].notna() & ~logData[col].between(lo, hi)
            qc_stats[f"{col}_out_of_range"] = int(bad.sum())
            logData.loc[bad, col] = np.nan

    # Calculate VP (P-wave velocity) in km/s: VP = 304.8 / DT (µs/ft)
    if 'DT' in logData.columns:
        logData['VP'] = 304.8 / logData['DT']

    # Calculate VS (S-wave velocity) in km/s: VS = 304.8 / DTS (µs/ft)
    if 'DTS' in logData.columns and logData['DTS'].notna().any():
        logData['VS'] = 304.8 / logData['DTS']
    elif 'VP' in logData.columns:
        # Use lithology-based correlations if DTS not available
        # NOTE: VP is in km/s, but correlations expect m/s, so multiply by 1000
        logData['VS'] = np.nan
        for index, row in logData.iterrows():
            # Find lithology for this depth
            matching_rows = formation_details.loc[
                (formation_details['MD_Top'] <= row['DEPT']) & (row['DEPT'] <= formation_details['MD_Bottom']),
                'LithoCode']

            if not matching_rows.empty:
                Lith = matching_rows.values[0]
            else:
                Lith = 'None'

            # Convert VP from km/s to m/s for correlations
            vp_ms = row['VP'] * 1000

            # Apply lithology-specific VS correlations (result in m/s, convert to km/s)
            if Lith in ['SS', 'SOG', 'S', 'SSS', 'SO', 'SCO', 'SG']:
                logData.at[index, 'VS'] = (0.8042 * vp_ms - 855.9) / 1000
            elif Lith == 'LS':
                logData.at[index, 'VS'] = (1.0168 * vp_ms - 0.00005509 * vp_ms**2 - 1030.5) / 1000
            elif Lith == 'DOL':
                logData.at[index, 'VS'] = (0.5832 * vp_ms - 77.76) / 1000
            elif Lith in ['SHOG', 'SH', 'SSH', 'SHS']:
                logData.at[index, 'VS'] = (0.77 * vp_ms - 867.4) / 1000

    # QC: a shear velocity must be positive and below VP
    if 'VS' in logData.columns:
        logData['VS'] = pd.to_numeric(logData['VS'], errors="coerce")
        bad_vs = logData['VS'].notna() & ((logData['VS'] <= 0) | (logData['VS'] >= logData['VP']))
        qc_stats["VS_invalid"] = int(bad_vs.sum())
        logData.loc[bad_vs, 'VS'] = np.nan

    # Calculate VP/VS ratio
    if 'VP' in logData.columns and 'VS' in logData.columns:
        logData['VPVS'] = logData['VP'] / logData['VS']

    # Assign formation information to each depth
    logData['Formation'] = None
    logData['Lithology'] = None
    logData['Formation Code'] = None

    for _, frow in formation_details.iterrows():
        mask = (logData['DEPT'] >= frow['MD_Top']) & (logData['DEPT'] <= frow['MD_Bottom'])
        logData.loc[mask, 'Formation'] = frow['FormationName']
        logData.loc[mask, 'Formation Code'] = frow['FormationCode']
        logData.loc[mask, 'Lithology'] = frow['LithoCode']

    # Filter out rows without lithology
    logData = logData[logData['Lithology'].notna()]

    # Calculate mechanical properties
    MechProp = pd.DataFrame()
    MechProp['DEPT'] = logData['DEPT'].copy()
    MechProp['Formation Code'] = logData['Formation Code'].copy()
    MechProp['Formation'] = logData['Formation'].copy()

    # Dynamic elastic moduli. RHOB [g/cc] * V^2 [(km/s)^2] = GPa.
    rho = logData['RHOB']
    vp2 = logData['VP'] ** 2
    vs2 = logData['VS'] ** 2

    # Shear modulus (G), GPa
    MechProp['G'] = rho * vs2

    # Young's modulus (YM), GPa
    MechProp['YM'] = (rho * vs2 * (3 * vp2 - 4 * vs2)) / (vp2 - vs2)

    # Poisson's ratio (PRa)
    MechProp['PRa'] = (vp2 - 2 * vs2) / (2 * (vp2 - vs2))

    # Bulk modulus (K), GPa
    MechProp['K'] = rho * (vp2 - (4 / 3) * vs2)

    # QC: Poisson's ratio outside [0, 0.5) means the VP/VS pair is unphysical — drop elastic props
    bad_pr = MechProp['PRa'].notna() & ((MechProp['PRa'] < 0) | (MechProp['PRa'] >= 0.5))
    qc_stats["PR_out_of_range"] = int(bad_pr.sum())
    MechProp.loc[bad_pr, ['G', 'YM', 'PRa', 'K']] = np.nan

    # Calculate UCS, Cohesion, and Friction Angle (lithology-dependent) — vectorized
    lith_vals = logData['Lithology'].values
    vp_vals = logData['VP'].values if 'VP' in logData.columns else np.full(len(logData), np.nan)
    dt_vals = logData['DT'].values if 'DT' in logData.columns else np.full(len(logData), np.nan)
    nphi_vals = logData['NPHI'].values if 'NPHI' in logData.columns else None

    is_shale = np.isin(lith_vals, ['SHOG', 'SH'])
    is_sand  = np.isin(lith_vals, ['SS', 'SOG', 'S', 'SSS', 'SO', 'SCO', 'SG'])

    # UCS (MPa). DT is in µs/ft (normalized above).
    with np.errstate(divide="ignore", invalid="ignore"):
        ucs_shale   = 1.35 * (304.8 / dt_vals) ** 2.6           # Chang et al. (2006), Gulf Coast shale
        ucs_sand    = 0.035 * (1000 * vp_vals) - 31.5           # Freyburg (1972), Vp in m/s
        ucs_default = ((7682 / dt_vals) ** 1.82) / 145          # Militzer & Stoll (1973), psi -> MPa
    ucs_arr = np.select([is_shale, is_sand], [ucs_shale, ucs_sand], default=ucs_default)
    ucs_arr = np.where(ucs_arr > 0, ucs_arr, np.nan)  # correlations can go negative at low Vp

    # Friction Angle (degrees) — clip arcsin arg to [-1, 1] to avoid domain errors on noisy logs
    arcsin_arg = np.clip((1000 * vp_vals - 1000) / (1000 * vp_vals + 1000), -1.0, 1.0)
    fa_generic = np.degrees(np.arcsin(arcsin_arg))
    fa_sand_arr = 57.8 - 105 * nphi_vals if nphi_vals is not None else fa_generic
    fa_arr = np.select([is_shale, is_sand], [fa_generic, fa_sand_arr], default=fa_generic)

    # Cohesion (MPa) — sand Coh depends on UCS and FA computed above
    coh_generic  = 0.02 * np.exp(0.002 * (1000 * vp_vals))
    coh_sand_arr = ucs_arr / (2 * np.tan(np.radians(45 + fa_arr / 2)))
    coh_arr = np.select([is_shale, is_sand], [coh_generic, coh_sand_arr], default=coh_generic)

    MechProp['UCS'] = ucs_arr
    MechProp['Coh'] = coh_arr
    MechProp['FA']  = fa_arr

    # Convert to numeric and handle errors
    numeric_cols = ['G', 'YM', 'PRa', 'K', 'UCS', 'Coh', 'FA']
    MechProp[numeric_cols] = (
        MechProp[numeric_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    )
    for col in ('VP', 'VS', 'VPVS'):
        if col in logData.columns:
            logData[col] = pd.to_numeric(logData[col], errors='coerce').replace([np.inf, -np.inf], np.nan)

    qc_stats["rows_in_formations"] = int(len(MechProp))
    qc_stats["rows_with_valid_YM"] = int(MechProp['YM'].notna().sum())
    logData.attrs["qc"] = qc_stats

    # Store in cache
    if las_file_path:
        _mechprop_cache[_key] = (MechProp.copy(), logData.copy(), time.time())

    return MechProp, logData


def calculate_mechanical_properties_mean(MechProp: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate mean mechanical properties per formation.

    Args:
        MechProp: DataFrame with mechanical properties

    Returns:
        DataFrame with mean properties per formation [DEPT, Formation Code, G, YM, PRa, K, UCS, Coh, FA]
    """
    MechPropMean = pd.DataFrame()
    MechPropMean['DEPT'] = MechProp['DEPT'].copy()

    # Calculate mean for each property grouped by Formation Code
    meanG = MechProp.groupby('Formation Code')['G'].transform('mean')
    meanYM = MechProp.groupby('Formation Code')['YM'].transform('mean')
    meanPRa = MechProp.groupby('Formation Code')['PRa'].transform('mean')
    meanK = MechProp.groupby('Formation Code')['K'].transform('mean')
    meanUCS = MechProp.groupby('Formation Code')['UCS'].transform('mean')
    meanCoh = MechProp.groupby('Formation Code')['Coh'].transform('mean')
    meanFA = MechProp.groupby('Formation Code')['FA'].transform('mean')

    MechPropMean['Formation Code'] = MechProp['Formation Code']
    MechPropMean['G'] = meanG
    MechPropMean['YM'] = meanYM
    MechPropMean['PRa'] = meanPRa
    MechPropMean['K'] = meanK
    MechPropMean['UCS'] = meanUCS
    MechPropMean['Coh'] = meanCoh
    MechPropMean['FA'] = meanFA

    return MechPropMean


def create_facies_plot(
    log_data: pd.DataFrame,
    formation_details: pd.DataFrame,
    output_path: Optional[str] = None,
    display_depth_unit: str = "m",
) -> str:
    """
    Generate facies plot visualization.

    Args:
        log_data: DataFrame with log data (must include 'DEPT' and 'Formation Code'); DEPT in meters
        formation_details: DataFrame with formation information (MD_Top, MD_Bottom in meters)
        output_path: Optional path to save the plot (if None, displays interactively)
        display_depth_unit: "m" or "ft" — unit for depth axis and labels (internal data must be in meters)

    Returns:
        Path to saved plot file if output_path provided, else empty string

    Raises:
        ValueError: If required columns missing from DataFrames
    """
    display_depth_unit = _normalize_depth_unit(display_depth_unit) or (
        display_depth_unit if display_depth_unit in ("m", "ft") else "m"
    )
    # Ensure Formation Code is integer
    log_data = log_data.copy()
    log_data["Formation Code"] = log_data["Formation Code"].astype("int")

    # Fixed palette (from experiment notebook): one distinct color per formation
    num_formations = len(formation_details)
    facies_colors = [FACIES_COLOR_PALETTE[i % len(FACIES_COLOR_PALETTE)] for i in range(num_formations)]

    # Map formation code -> 1-based display index (by formation_details order) so
    # the formation bar uses indices 1..N and shows one color per formation
    formation_codes_in_order = formation_details['FormationCode'].tolist()
    code_to_display_index = {code: i + 1 for i, code in enumerate(formation_codes_in_order)}

    # Create facies labels
    facies_labels = formation_details.FormationName.to_list()

    def label_facies(row, labels):
        """Assign formation label based on formation code (using display index mapping)."""
        idx = code_to_display_index.get(int(row['Formation Code']), 1) - 1
        if 0 <= idx < len(labels):
            return labels[idx]
        return 'Unknown'

    # Add facies labels
    log_data["FaciesLabels"] = log_data.apply(lambda row: label_facies(row, facies_labels), axis=1)

    def make_facies_log_plot(logs, facies_colors, code_to_display_index, display_depth_unit: str):
        """Create the actual facies plot. logs.DEPT must be in meters; convert to display unit if needed."""
        # Clean data
        logs = logs.dropna(subset=["Formation Code"]).copy()
        logs["Formation Code"] = logs["Formation Code"].astype(int)
        logs = logs.sort_values(by="DEPT")
        # Convert depth to display unit for plotting (internal data is in meters)
        if display_depth_unit == "ft":
            logs["DEPT"] = logs["DEPT"].astype(float) * M_TO_FT

        # Map formation code to display index 1..N so colormap shows one color per formation
        display_idx = logs["Formation Code"].map(code_to_display_index).fillna(1).astype(int)

        # Create colormap
        cmap_facies = colors.ListedColormap(facies_colors, "indexed")

        # Get depth range (in display unit)
        ztop = logs.DEPT.min()
        zbot = logs.DEPT.max()

        # Cluster array uses display index (1..N), not raw Formation Code
        cluster = np.repeat(np.expand_dims(display_idx.values, 1), 100, 1).astype(int)

        # Get numeric columns (excluding Formation Code and DEPT — depth is the shared y-axis)
        numeric_cols = logs.select_dtypes(include=np.number).columns.tolist()
        numeric_cols.remove('Formation Code')
        if 'DEPT' in numeric_cols:
            numeric_cols.remove('DEPT')
        num_plots = len(numeric_cols)
        ncols = num_plots + 1
        fig_w = max(14, ncols * 2.6)
        # Formation column narrower than log tracks (Option B: width_ratios)
        width_ratios = [1.0] * num_plots + [0.6]

        # Create figure (squeeze=False so ax is always a 2D array; flatten for 1D indexing)
        f, ax_arr = plt.subplots(
            nrows=1, ncols=ncols, figsize=(fig_w, 14), squeeze=False,
            gridspec_kw={"width_ratios": width_ratios},
        )
        ax = ax_arr.flatten()

        # Plot each numeric column (use thicker line so step-like MEAN curves are visible)
        for col_idx, col in enumerate(numeric_cols):
            # Drop NaN for this curve so partial data renders
            valid = logs[[col, "DEPT"]].dropna()
            if not valid.empty:
                ax[col_idx].plot(valid[col], valid["DEPT"], "-", linewidth=1.8)
            ax[col_idx].set_xlabel(col, fontsize=11)

            # Set x-axis limits (NaN-safe) with margin; use minimum span so narrow ranges (e.g. K) don't look like a single line
            x_vals = logs[col].dropna()
            if x_vals.empty:
                x_min, x_max = 0, 1
            else:
                x_min, x_max = float(x_vals.min()), float(x_vals.max())
            if x_min == x_max:
                ax[col_idx].set_xlim(x_min - 1, x_max + 1)
            else:
                span = x_max - x_min
                center = (x_min + x_max) * 0.5
                min_span = 0.05  # so tracks like K (e.g. 0.01–0.03) have visible width
                if span < min_span:
                    half = min_span * 0.5
                    ax[col_idx].set_xlim(center - half, center + half)
                else:
                    margin = max(span * 0.05, 1e-9)
                    ax[col_idx].set_xlim(x_min - margin, x_max + margin)

            ax[col_idx].locator_params(axis="x", nbins=3)
            ax[col_idx].set_ylim(ztop, zbot)
            ax[col_idx].invert_yaxis()
            ax[col_idx].grid()
            ax[col_idx].tick_params(axis="both", labelsize=10)

        # Plot facies column: set extent so y-axis is depth (aligns with log panels)
        im = ax[-1].imshow(
            cluster,
            interpolation='none',
            aspect='auto',
            cmap=cmap_facies,
            vmin=1,
            vmax=len(facies_colors),
            extent=[0, 100, zbot, ztop],
        )
        ax[-1].set_ylim(ztop, zbot)
        ax[-1].invert_yaxis()
        ax[-1].set_xlabel("Formation", fontsize=11)
        ax[-1].tick_params(axis="both", labelsize=10)

        # Depth axis label and tick params (first axis only)
        depth_label = "Depth (ft)" if display_depth_unit == "ft" else "Depth (m)"
        ax[0].set_ylabel(depth_label, fontsize=11)
        ax[0].tick_params(axis="y", labelsize=10)
        for i in range(1, len(ax)):
            ax[i].set_yticklabels([])

        # Reserve bottom space so legend fits inside figure (avoids clipping with fixed-size save)
        plt.subplots_adjust(bottom=0.12)
        # Legend at bottom: more columns and width so long names (e.g. LOWER MANNVILLE FORMATION) don't clip
        legend_handles = [
            Patch(facecolor=facies_colors[i], edgecolor="k", label=name)
            for i, name in enumerate(facies_labels)
        ]
        ncol = min(len(facies_labels), 4)
        leg = f.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=ncol,
            frameon=True,
            fontsize=11,
            handlelength=2.5,
            handleheight=1.2,
        )
        leg.get_frame().set_linewidth(1.0)
        leg.get_frame().set_clip_on(False)

        # Save or show — use fixed size (no bbox_inches='tight') so pixel bounds match exactly
        if output_path:
            f.canvas.draw()
            pos = ax[0].get_position()
            top_frac = float(pos.ymax)
            bottom_frac = float(pos.ymin)
            dpi = 150
            fig_height_px = int(f.get_size_inches()[1] * dpi)
            fig_width_px = int(f.get_size_inches()[0] * dpi)
            plt.savefig(output_path, dpi=dpi)
            # Figure coords: y=1 is top, y=0 is bottom. Image rows: 0=top → topPlotPx = (1-y)*height
            top_plot_px = (1.0 - top_frac) * fig_height_px
            bottom_plot_px = (1.0 - bottom_frac) * fig_height_px
            plot_bounds = {
                "imageHeightPx": fig_height_px,
                "imageWidthPx": fig_width_px,
                "topPlotPx": round(top_plot_px, 1),
                "bottomPlotPx": round(bottom_plot_px, 1),
            }
            plt.close()
            return output_path, plot_bounds
        else:
            plt.show()
            return ""

    result = make_facies_log_plot(log_data, facies_colors, code_to_display_index, display_depth_unit)
    if isinstance(result, tuple):
        return result
    return result


def get_facies_plot_data(
    log_data: pd.DataFrame,
    formation_details: pd.DataFrame,
    display_depth_unit: str = "m",
) -> Dict[str, Any]:
    """
    Build data dict for interactive hover: depth, curve values, formation name per row.
    Uses same cleaning as create_facies_plot so indices align with the PNG.
    Expects log_data DEPT in meters; converts to display_depth_unit for output.

    Returns:
        dict with keys: depth (list), curves, formation, ztop, zbot, curve_names, depth_unit
    """
    display_depth_unit = _normalize_depth_unit(display_depth_unit) or (
        display_depth_unit if display_depth_unit in ("m", "ft") else "m"
    )
    log_data = log_data.copy()
    log_data["Formation Code"] = log_data["Formation Code"].astype("int")
    formation_codes_in_order = formation_details["FormationCode"].tolist()
    code_to_display_index = {code: i + 1 for i, code in enumerate(formation_codes_in_order)}
    facies_labels = formation_details.FormationName.tolist()

    def label_facies(row: pd.Series, labels: List[str]) -> str:
        idx = code_to_display_index.get(int(row["Formation Code"]), 1) - 1
        return labels[idx] if 0 <= idx < len(labels) else "Unknown"

    log_data["FaciesLabels"] = log_data.apply(lambda row: label_facies(row, facies_labels), axis=1)
    logs = log_data.dropna(subset=["Formation Code"]).copy()
    logs["Formation Code"] = logs["Formation Code"].astype(int)
    logs = logs.sort_values(by="DEPT")

    numeric_cols = logs.select_dtypes(include=np.number).columns.tolist()
    numeric_cols.remove("Formation Code")
    if "DEPT" in numeric_cols:
        numeric_cols.remove("DEPT")

    ztop = float(logs.DEPT.min())
    zbot = float(logs.DEPT.max())
    depth = [float(x) for x in logs["DEPT"]]
    if display_depth_unit == "ft":
        depth = [x * M_TO_FT for x in depth]
        ztop = ztop * M_TO_FT
        zbot = zbot * M_TO_FT
    curves = {
        col: [float(v) if pd.notna(v) and np.isfinite(float(v)) else None for v in logs[col]]
        for col in numeric_cols
    }
    formation = logs["FaciesLabels"].tolist()

    # Standard units for tooltip (mechanical props and common log curves)
    curve_units_map = {
        "G": "GPa", "YM": "GPa", "PRa": "", "K": "GPa",
        "UCS": "MPa", "Coh": "MPa", "FA": "°",
        "DT": "µs/ft", "RHOB": "g/cc", "NPHI": "v/v", "DTS": "µs/ft",
        "VP": "km/s", "VS": "km/s", "VPVS": "—",
    }
    curve_units = {col: curve_units_map.get(col, "") for col in numeric_cols}

    return {
        "depth": depth,
        "curves": curves,
        "formation": formation,
        "ztop": ztop,
        "zbot": zbot,
        "curve_names": numeric_cols,
        "depth_unit": display_depth_unit,
        "curve_units": curve_units,
    }


# Category constants for by-category plots
_RESISTIVITY_UNITS_SET = {"ohmm", "ohm.m", "ohm*m", "ohm-m", "ohm·m"}
_CATEGORY_MAP: Dict[str, str] = {
    "gapi": "GR & SP", "api": "GR & SP", "mv": "GR & SP",
    "in": "Caliper", "inches": "Caliper", "mm": "Caliper", "cm": "Caliper",
    "g/cc": "Density", "g/cm3": "Density", "kg/m3": "Density", "g/c3": "Density",
    "v/v": "Porosity", "dec": "Porosity", "pu": "Porosity", "percent": "Porosity", "%": "Porosity",
    "us/ft": "Sonic", "usec/ft": "Sonic", "µs/ft": "Sonic",
    "us/m": "Sonic", "usec/m": "Sonic", "µs/m": "Sonic",
    "ohmm": "Resistivity", "ohm.m": "Resistivity", "ohm*m": "Resistivity",
    "ohm-m": "Resistivity", "ohm·m": "Resistivity",
    "bar": "Pressure", "psi": "Pressure", "mpa": "Pressure", "kpa": "Pressure",
    "deg": "Angle", "degrees": "Angle", "rad": "Angle",
}
_CATEGORY_ORDER = ["GR & SP", "Caliper", "Density", "Porosity", "Sonic", "Resistivity", "Pressure", "Angle", "Other"]


def create_all_curves_plot(
    las_file_path: str,
    formation_details: pd.DataFrame,
    output_path: str,
    display_depth_unit: str = "m",
) -> Tuple[str, dict, dict]:
    """
    Plot ALL curves from a LAS file grouped by unit — one track per unit group.

    Curves sharing the same unit (e.g. DT, DTCO, DTS all in us/ft) share one track
    with different line colors. Resistivity tracks use log scale automatically.
    Formation bands are overlaid as a rightmost column if formation_details is non-empty.

    Args:
        las_file_path: Path to the LAS file.
        formation_details: DataFrame with formation tops (MD_Top/MD_Bottom in meters). May be empty.
        output_path: Path to save the PNG.
        display_depth_unit: "m" or "ft" for the depth axis.

    Returns:
        Tuple of (output_path, plot_bounds, json_data).
        plot_bounds: pixel positions for tooltip alignment.
        json_data: depth/curve/formation arrays for hover interaction.
    """
    las = _get_or_read_las(las_file_path)
    df = las.df().reset_index()
    depth_col = df.columns[0]
    las_depth_arr = df[depth_col].astype(float)

    las_depth_unit = _detect_depth_unit(las)
    if display_depth_unit == "ft" and las_depth_unit == "m":
        depth = las_depth_arr * M_TO_FT
    elif display_depth_unit == "m" and las_depth_unit == "ft":
        depth = las_depth_arr * FT_TO_M
    else:
        depth = las_depth_arr.copy()

    DEPTH_NAMES_UPPER = {"DEPT", "DEPTH", "MD"}

    # Group curves by unit. Blank-unit curves each get their own track (keyed by mnemonic).
    group_order: List[str] = []
    groups: Dict[str, List[Tuple[str, pd.Series, str]]] = {}  # key -> [(mnem, data, raw_unit)]

    for curve in las.curves:
        mn = curve.mnemonic
        mn_up = mn.upper().strip()
        if mn_up in DEPTH_NAMES_UPPER or mn_up.startswith("DEPT") or mn_up == "MD":
            continue
        if mn not in df.columns:
            continue
        data = df[mn].astype(float)
        if not data.notna().any():
            continue
        raw_unit = (curve.unit or "").strip()
        key = raw_unit if raw_unit else f"\x00{mn}"
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((mn, data, raw_unit))

    group_order = [k for k in group_order if groups.get(k)]
    if not group_order:
        raise ValueError("No non-depth curves with data found in LAS file.")

    # Filter out sparse curves (< 5% valid samples) — removes completely empty tracks
    MIN_VALID_FRACTION = 0.05
    n_total = max(len(depth), 1)
    for key in list(group_order):
        filtered = [
            (mn, data, unit) for mn, data, unit in groups[key]
            if data.notna().sum() / n_total >= MIN_VALID_FRACTION
        ]
        if filtered:
            groups[key] = filtered
        else:
            group_order.remove(key)
            del groups[key]

    if not group_order:
        raise ValueError("No curves with sufficient data (≥15% valid samples) found in LAS file.")

    # Sort groups by known unit priority so GR/CALI/porosity/sonic/resistivity appear in order
    UNIT_PRIORITY = {
        "gapi": 1, "api": 1,
        "in": 2, "inches": 2,
        "mv": 3,
        "g/cc": 4, "g/cm3": 4, "kg/m3": 5,
        "v/v": 6, "dec": 6,
        "pu": 7, "percent": 8, "%": 8,
        "us/ft": 9, "usec/ft": 9, "µs/ft": 9,
        "us/m": 10, "usec/m": 10,
        "ohmm": 11, "ohm.m": 11, "ohm*m": 11, "ohm-m": 11,
        "bar": 12, "psi": 13, "mpa": 14,
        "deg": 15, "degrees": 15,
    }

    def _group_sort_key(k: str) -> int:
        if k.startswith("\x00"):
            return 99
        return UNIT_PRIORITY.get(k.lower().strip(), 50)

    group_order.sort(key=_group_sort_key)

    RESISTIVITY_UNITS = {"ohmm", "ohm.m", "ohm*m", "ohm-m", "ohm·m"}

    has_formations = not formation_details.empty
    n_groups = len(group_order)
    ncols = n_groups + (1 if has_formations else 0)
    # Tall narrow layout: fixed tall height, 2" per track — classic well log proportions
    fig_w = max(10, ncols * 2.0)
    fig_h = 32
    width_ratios = [1.0] * n_groups + ([0.4] if has_formations else [])

    fig, ax_arr = plt.subplots(
        1, ncols, figsize=(fig_w, fig_h), squeeze=False,
        gridspec_kw={"width_ratios": width_ratios},
    )
    ax = ax_arr.flatten()

    TRACK_COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#17becf",
    ]

    ztop = float(depth.min())
    zbot = float(depth.max())
    depth_arr = depth.values

    all_curves_json: Dict[str, list] = {}
    curve_units_json: Dict[str, str] = {}

    for ti, key in enumerate(group_order):
        curve_list = groups[key]
        a = ax[ti]
        raw_unit = key if not key.startswith("\x00") else ""

        for ci, (mn, data, unit) in enumerate(curve_list):
            valid = data.notna()
            if valid.any():
                color = TRACK_COLORS[ci % len(TRACK_COLORS)]
                lbl = mn if len(curve_list) > 1 else None
                a.plot(data[valid], depth[valid], "-", linewidth=1.5, color=color, label=lbl)
            all_curves_json[mn] = [None if (pd.isna(v) or not np.isfinite(float(v))) else float(v) for v in data]
            curve_units_json[mn] = raw_unit

        # X-axis label: curve name + unit for single curves; just unit for multi-curve tracks
        if len(curve_list) == 1:
            xlabel = curve_list[0][0] + (f"\n[{raw_unit}]" if raw_unit else "")
        else:
            xlabel = f"[{raw_unit}]" if raw_unit else "curves"
        a.set_xlabel(xlabel, fontsize=9)

        # Log scale for resistivity
        if raw_unit.lower() in RESISTIVITY_UNITS or "ohm" in raw_unit.lower():
            try:
                a.set_xscale("log")
            except Exception:
                pass
        else:
            all_vals = pd.concat([c[1].dropna() for c in curve_list])
            if not all_vals.empty:
                x_min, x_max = float(all_vals.min()), float(all_vals.max())
                if x_min == x_max:
                    a.set_xlim(x_min - 1, x_max + 1)
                else:
                    span = x_max - x_min
                    if span < 0.05:
                        half = 0.025
                        center = (x_min + x_max) * 0.5
                        a.set_xlim(center - half, center + half)
                    else:
                        margin = max(span * 0.05, 1e-9)
                        a.set_xlim(x_min - margin, x_max + margin)

        a.set_ylim(ztop, zbot)
        a.invert_yaxis()
        a.grid(True, alpha=0.4)
        a.tick_params(axis="both", labelsize=9)
        if a.get_xscale() != "log":
            a.locator_params(axis="x", nbins=3)

        if len(curve_list) > 1:
            a.legend(loc="upper right", fontsize=7, framealpha=0.7, handlelength=1.2)

    # Depth label on first track only; hide y-tick labels on others
    depth_label = "Depth (ft)" if display_depth_unit == "ft" else "Depth (m)"
    ax[0].set_ylabel(depth_label, fontsize=11)
    ax[0].tick_params(axis="y", labelsize=10)
    for i in range(1, ncols):
        ax[i].set_yticklabels([])

    # Formation column (rightmost)
    facies_labels: List[str] = []
    if has_formations:
        num_formations = len(formation_details)
        facies_colors_list = [FACIES_COLOR_PALETTE[i % len(FACIES_COLOR_PALETTE)] for i in range(num_formations)]
        formation_codes_in_order = formation_details["FormationCode"].tolist()
        code_to_disp = {code: i + 1 for i, code in enumerate(formation_codes_in_order)}
        facies_labels = formation_details.FormationName.tolist()

        formation_idx = np.ones(len(depth_arr), dtype=int)
        for _, frow in formation_details.iterrows():
            top_m = float(frow["MD_Top"])
            bot_m = float(frow["MD_Bottom"])
            top_d = top_m * M_TO_FT if display_depth_unit == "ft" else top_m
            bot_d = bot_m * M_TO_FT if display_depth_unit == "ft" else bot_m
            didx = code_to_disp.get(frow["FormationCode"], 1)
            formation_idx[(depth_arr >= top_d) & (depth_arr <= bot_d)] = didx

        cmap_facies = colors.ListedColormap(facies_colors_list, "indexed")
        cluster = np.repeat(np.expand_dims(formation_idx, 1), 100, 1)
        ax[-1].imshow(
            cluster, interpolation="none", aspect="auto",
            cmap=cmap_facies, vmin=1, vmax=len(facies_colors_list),
            extent=[0, 100, zbot, ztop],
        )
        ax[-1].set_ylim(ztop, zbot)
        ax[-1].invert_yaxis()
        ax[-1].set_xlabel("Formation", fontsize=11)
        ax[-1].tick_params(axis="both", labelsize=10)

    fig.suptitle("LAS File — All Curves", fontsize=13, fontweight="bold", y=0.995)

    if has_formations and facies_labels:
        plt.subplots_adjust(bottom=0.12, top=0.97)
        legend_handles = [
            Patch(facecolor=FACIES_COLOR_PALETTE[i % len(FACIES_COLOR_PALETTE)], edgecolor="k", label=name)
            for i, name in enumerate(facies_labels)
        ]
        ncol_leg = min(len(facies_labels), 4)
        leg = fig.legend(
            handles=legend_handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.01), ncol=ncol_leg,
            frameon=True, fontsize=10, handlelength=2.0,
        )
        leg.get_frame().set_linewidth(1.0)
        leg.get_frame().set_clip_on(False)
    else:
        plt.subplots_adjust(bottom=0.06, top=0.97)

    # Save and capture pixel bounds for tooltip alignment
    fig.canvas.draw()
    pos = ax[0].get_position()
    dpi = 150
    fig_h_px = int(fig.get_size_inches()[1] * dpi)
    fig_w_px = int(fig.get_size_inches()[0] * dpi)
    plt.savefig(output_path, dpi=dpi)
    plt.close(fig)

    plot_bounds = {
        "imageHeightPx": fig_h_px,
        "imageWidthPx": fig_w_px,
        "topPlotPx": round((1.0 - float(pos.ymax)) * fig_h_px, 1),
        "bottomPlotPx": round((1.0 - float(pos.ymin)) * fig_h_px, 1),
    }

    # Build formation name array per depth point for hover tooltip
    formation_names = np.array([""] * len(depth_arr), dtype=object)
    if has_formations:
        for _, frow in formation_details.iterrows():
            top_m = float(frow["MD_Top"])
            bot_m = float(frow["MD_Bottom"])
            top_d = top_m * M_TO_FT if display_depth_unit == "ft" else top_m
            bot_d = bot_m * M_TO_FT if display_depth_unit == "ft" else bot_m
            mask = (depth_arr >= top_d) & (depth_arr <= bot_d)
            formation_names[mask] = str(frow["FormationName"])

    json_data = {
        "depth": [float(d) for d in depth_arr],
        "curves": all_curves_json,
        "formation": formation_names.tolist(),
        "ztop": ztop,
        "zbot": zbot,
        "curve_names": list(all_curves_json.keys()),
        "depth_unit": display_depth_unit,
        "curve_units": curve_units_json,
    }

    return output_path, plot_bounds, json_data


def create_all_curves_plots_by_category(
    las_file_path: str,
    formation_details: pd.DataFrame,
    output_dir: str,
    display_depth_unit: str = "m",
) -> List[Tuple[str, dict, dict, str]]:
    """
    Plot LAS curves split into category sub-plots (GR & SP, Resistivity, Sonic, etc.)
    Each category with at least one valid curve gets its own tall PNG.

    Returns:
        List of (output_path, plot_bounds, json_data, category_label) tuples.
    """
    las = _get_or_read_las(las_file_path)
    df = las.df().reset_index()
    depth_col = df.columns[0]
    las_depth_arr = df[depth_col].astype(float)

    las_depth_unit = _detect_depth_unit(las)
    if display_depth_unit == "ft" and las_depth_unit == "m":
        depth = las_depth_arr * M_TO_FT
    elif display_depth_unit == "m" and las_depth_unit == "ft":
        depth = las_depth_arr * FT_TO_M
    else:
        depth = las_depth_arr.copy()

    DEPTH_NAMES_UPPER = {"DEPT", "DEPTH", "MD"}
    MIN_VALID_FRACTION = 0.05
    n_total = max(len(depth), 1)

    # Build per-unit-key groups and filter sparse curves
    all_groups: Dict[str, List[Tuple[str, pd.Series, str]]] = {}
    for curve in las.curves:
        mn = curve.mnemonic
        mn_up = mn.upper().strip()
        if mn_up in DEPTH_NAMES_UPPER or mn_up.startswith("DEPT") or mn_up == "MD":
            continue
        if mn not in df.columns:
            continue
        data = df[mn].astype(float)
        if data.notna().sum() / n_total < MIN_VALID_FRACTION:
            continue
        raw_unit = (curve.unit or "").strip()
        key = raw_unit if raw_unit else f"\x00{mn}"
        if key not in all_groups:
            all_groups[key] = []
        all_groups[key].append((mn, data, raw_unit))

    if not all_groups:
        raise ValueError("No curves with sufficient data (≥5% valid samples) found in LAS file.")

    # Map unit keys → categories
    cat_to_unit_keys: Dict[str, List[str]] = {cat: [] for cat in _CATEGORY_ORDER}
    for key in all_groups:
        if key.startswith("\x00"):
            cat = "Other"
        else:
            cat = _CATEGORY_MAP.get(key.lower().strip(), "Other")
        cat_to_unit_keys[cat].append(key)
    cat_to_unit_keys = {cat: keys for cat, keys in cat_to_unit_keys.items() if keys}

    if not cat_to_unit_keys:
        raise ValueError("No curve categories found.")

    ztop = float(depth.min())
    zbot = float(depth.max())
    depth_arr = depth.values
    depth_label = "Depth (ft)" if display_depth_unit == "ft" else "Depth (m)"
    has_formations = not formation_details.empty

    # Precompute formation data (shared across all sub-plots)
    facies_labels: List[str] = []
    formation_names = np.array([""] * len(depth_arr), dtype=object)
    formation_idx_arr = np.ones(len(depth_arr), dtype=int)
    facies_colors_list: List[str] = []
    if has_formations:
        num_formations = len(formation_details)
        facies_colors_list = [FACIES_COLOR_PALETTE[i % len(FACIES_COLOR_PALETTE)] for i in range(num_formations)]
        formation_codes_in_order = formation_details["FormationCode"].tolist()
        code_to_disp = {code: i + 1 for i, code in enumerate(formation_codes_in_order)}
        facies_labels = formation_details.FormationName.tolist()
        for _, frow in formation_details.iterrows():
            top_m = float(frow["MD_Top"])
            bot_m = float(frow["MD_Bottom"])
            top_d = top_m * M_TO_FT if display_depth_unit == "ft" else top_m
            bot_d = bot_m * M_TO_FT if display_depth_unit == "ft" else bot_m
            didx = code_to_disp.get(frow["FormationCode"], 1)
            formation_idx_arr[(depth_arr >= top_d) & (depth_arr <= bot_d)] = didx
            formation_names[(depth_arr >= top_d) & (depth_arr <= bot_d)] = str(frow["FormationName"])

    TRACK_COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#17becf",
    ]

    # Two super-groups: standard petrophysical suite and everything else
    STANDARD_CATS = ["GR & SP", "Caliper", "Density", "Porosity", "Sonic", "Resistivity"]
    OTHER_CATS    = ["Pressure", "Angle", "Other"]

    def _collect_entries(cat_names):
        """Collect (key, curve_list) pairs for a list of category names, in order."""
        entries = []
        for cat in cat_names:
            for key in cat_to_unit_keys.get(cat, []):
                entries.append((key, all_groups[key]))
        return entries

    super_groups = [
        ("Standard Log", _collect_entries(STANDARD_CATS)),
        ("Other Curves", _collect_entries(OTHER_CATS)),
    ]

    results: List[Tuple[str, dict, dict, str]] = []

    for plot_label, entries in super_groups:
        if not entries:
            continue

        # For "Other Curves", regroup many thin tracks into mnemonic families
        # using robust normalization + fuzzy similarity (e.g. GR_F/GR_S/GR_U together).
        if plot_label == "Other Curves":
            family_aliases: Dict[str, Tuple[str, ...]] = {
                "Gamma Ray": ("GR", "GAMMA", "GRC"),
                "SP": ("SP", "SPONT"),
                "Caliper": ("CALI", "CAL", "HCAL"),
                "Resistivity": ("RES", "RT", "RLL", "LLD", "LLS", "ILD", "ILM", "MSFL", "AT90", "AHT"),
                "Bulk Density": ("RHOB", "RHO", "DENS", "DEN"),
                "Density Correction": ("DRHO", "DRH", "DCOR"),
                "Neutron Porosity": ("NPHI", "PHIN", "NPOR", "TNPH"),
                "Sonic DT": ("DT", "DTCO", "DTC", "AC", "SLOW"),
                "Sonic DTS": ("DTS", "DTSH", "DTSM", "SHEAR"),
                "Photoelectric": ("PE", "PEF"),
                "Pressure": ("PRES", "PRESS", "PP", "BHP", "POREP"),
                "Temperature": ("TEMP", "TMP", "BHT"),
                "Dip": ("DIP", "DIPA", "DIPM"),
                "Azimuth": ("AZI", "AZIM", "AZM"),
                "Inclination": ("INC", "INCL", "DEV"),
            }

            def _normalize_mnemonic(mnemonic: str) -> str:
                # Remove common variant suffixes so families collapse naturally:
                # GR_F -> GR, RHOB_U -> RHOB, RES_LL_S -> RESLL, DT:1 -> DT
                mn = (mnemonic or "").upper().strip()
                mn = re.sub(r"[:\-]\d+$", "", mn)
                mn = re.sub(r"_[FSU]$", "", mn)
                mn = re.sub(r"[^A-Z0-9]", "", mn)
                return mn

            alias_to_family: Dict[str, str] = {}
            for family, aliases in family_aliases.items():
                for alias in aliases:
                    alias_to_family[_normalize_mnemonic(alias)] = family

            def _family_for_curve(mnemonic: str) -> str:
                normalized = _normalize_mnemonic(mnemonic)
                if not normalized:
                    return "Misc Other"

                # Fast path: direct alias/prefix matching
                for alias_norm, family_name in alias_to_family.items():
                    if normalized == alias_norm or normalized.startswith(alias_norm):
                        return family_name

                # Fuzzy fallback for previously unseen vendor mnemonics
                best_family = "Misc Other"
                best_score = 0.0
                for alias_norm, family_name in alias_to_family.items():
                    score = SequenceMatcher(None, normalized, alias_norm).ratio()
                    if score > best_score:
                        best_score = score
                        best_family = family_name
                return best_family if best_score >= 0.75 else "Misc Other"

            family_order = list(family_aliases.keys()) + ["Misc Other"]
            family_map: Dict[str, List[Tuple[str, pd.Series, str]]] = {name: [] for name in family_order}

            for _, curve_list in entries:
                for mn, data, unit in curve_list:
                    family = _family_for_curve(mn)
                    family_map.setdefault(family, []).append((mn, data, unit))

            # Keep families in deterministic order; within each family, strongest curves first.
            regrouped_entries: List[Tuple[str, List[Tuple[str, pd.Series, str]]]] = []
            for family in family_order:
                curves = family_map.get(family, [])
                if not curves:
                    continue
                curves = sorted(
                    curves,
                    key=lambda item: int(item[1].notna().sum()),
                    reverse=True,
                )
                regrouped_entries.append((f"__FAM__{family}", curves))

            entries = regrouped_entries

        n_tracks = len(entries)
        if n_tracks == 0:
            continue
        ncols = n_tracks + (1 if has_formations else 0)
        fig_w = max(12, n_tracks * 2.5 + (1.5 if has_formations else 0))
        fig_h = fig_w * 0.9
        width_ratios = [1.0] * n_tracks + ([0.4] if has_formations else [])

        fig, ax_arr = plt.subplots(
            1, ncols, figsize=(fig_w, fig_h), squeeze=False,
            gridspec_kw={"width_ratios": width_ratios},
        )
        ax = ax_arr.flatten()

        all_curves_json: Dict[str, list] = {}
        curve_units_json: Dict[str, str] = {}

        for ti, (key, curve_list) in enumerate(entries):
            a = ax[ti]
            is_family_track = key.startswith("__FAM__")
            family_label = key.replace("__FAM__", "") if is_family_track else ""
            raw_unit = key if (not key.startswith("\x00") and not is_family_track) else ""
            unit_labels_in_track: List[str] = []

            for ci, (mn, data, unit) in enumerate(curve_list):
                valid = data.notna()
                unit_clean = (unit or "").strip()
                if unit_clean and unit_clean not in unit_labels_in_track:
                    unit_labels_in_track.append(unit_clean)
                if valid.any():
                    color = TRACK_COLORS[ci % len(TRACK_COLORS)]
                    if len(curve_list) > 1:
                        lbl = f"{mn} [{unit_clean}]" if unit_clean else mn
                    else:
                        lbl = None
                    a.plot(data[valid], depth[valid], "-", linewidth=1.5, color=color, label=lbl)
                all_curves_json[mn] = [None if (pd.isna(v) or not np.isfinite(float(v))) else float(v) for v in data]
                curve_units_json[mn] = unit

            if is_family_track:
                if unit_labels_in_track:
                    xlabel = f"{family_label}\n[{', '.join(unit_labels_in_track[:3])}]"
                else:
                    xlabel = family_label
            elif len(curve_list) == 1:
                xlabel = curve_list[0][0] + (f"\n[{raw_unit}]" if raw_unit else "")
            else:
                xlabel = f"[{raw_unit}]" if raw_unit else "curves"
            a.set_xlabel(xlabel, fontsize=9)

            is_res_family = is_family_track and family_label == "Resistivity"
            if is_res_family or raw_unit.lower() in _RESISTIVITY_UNITS_SET or "ohm" in raw_unit.lower():
                try:
                    a.set_xscale("log")
                except Exception:
                    pass
            else:
                all_vals = pd.concat([c[1].dropna() for c in curve_list])
                if not all_vals.empty:
                    x_min, x_max = float(all_vals.min()), float(all_vals.max())
                    if x_min == x_max:
                        a.set_xlim(x_min - 1, x_max + 1)
                    else:
                        span = x_max - x_min
                        if span < 0.05:
                            center = (x_min + x_max) * 0.5
                            a.set_xlim(center - 0.025, center + 0.025)
                        else:
                            margin = max(span * 0.05, 1e-9)
                            a.set_xlim(x_min - margin, x_max + margin)

            a.set_ylim(ztop, zbot)
            a.invert_yaxis()
            a.grid(True, alpha=0.4)
            a.tick_params(axis="both", labelsize=9)
            if a.get_xscale() != "log":
                a.locator_params(axis="x", nbins=3)
            if len(curve_list) > 1:
                a.legend(loc="upper right", fontsize=7, framealpha=0.7, handlelength=1.2)

        ax[0].set_ylabel(depth_label, fontsize=11)
        ax[0].tick_params(axis="y", labelsize=10)
        for i in range(1, ncols):
            ax[i].set_yticklabels([])

        if has_formations:
            cmap_facies = colors.ListedColormap(facies_colors_list, "indexed")
            cluster = np.repeat(np.expand_dims(formation_idx_arr, 1), 100, 1)
            ax[-1].imshow(cluster, interpolation="none", aspect="auto",
                          cmap=cmap_facies, vmin=1, vmax=len(facies_colors_list),
                          extent=[0, 100, zbot, ztop])
            ax[-1].set_ylim(ztop, zbot)
            ax[-1].invert_yaxis()
            ax[-1].set_xlabel("Formation", fontsize=11)
            ax[-1].tick_params(axis="both", labelsize=10)

        fig.suptitle(f"LAS File — {plot_label}", fontsize=13, fontweight="bold", y=0.995)

        if has_formations and facies_labels:
            plt.subplots_adjust(bottom=0.12, top=0.97)
            legend_handles = [
                Patch(facecolor=FACIES_COLOR_PALETTE[i % len(FACIES_COLOR_PALETTE)], edgecolor="k", label=name)
                for i, name in enumerate(facies_labels)
            ]
            leg = fig.legend(handles=legend_handles, loc="lower center",
                             bbox_to_anchor=(0.5, 0.01), ncol=min(len(facies_labels), 4),
                             frameon=True, fontsize=10, handlelength=2.0)
            leg.get_frame().set_linewidth(1.0)
            leg.get_frame().set_clip_on(False)
        else:
            plt.subplots_adjust(bottom=0.06, top=0.97)

        fig.canvas.draw()
        pos = ax[0].get_position()
        dpi = 150
        fig_h_px = int(fig.get_size_inches()[1] * dpi)
        fig_w_px = int(fig.get_size_inches()[0] * dpi)

        output_path = os.path.join(output_dir, f"{uuid.uuid4()}.png")
        plt.savefig(output_path, dpi=dpi)
        plt.close(fig)

        plot_bounds = {
            "imageHeightPx": fig_h_px,
            "imageWidthPx": fig_w_px,
            "topPlotPx": round((1.0 - float(pos.ymax)) * fig_h_px, 1),
            "bottomPlotPx": round((1.0 - float(pos.ymin)) * fig_h_px, 1),
        }

        json_data = {
            "depth": [float(d) for d in depth_arr],
            "curves": all_curves_json,
            "formation": formation_names.tolist(),
            "ztop": ztop,
            "zbot": zbot,
            "curve_names": list(all_curves_json.keys()),
            "depth_unit": display_depth_unit,
            "curve_units": curve_units_json,
        }

        results.append((output_path, plot_bounds, json_data, plot_label))

    return results


def group_mnemonics_into_families_for_comparison(curves: List[str]) -> List[Tuple[str, List[str]]]:
    """
    Group raw LAS mnemonics into petrophysical families (same logic as
    "Other Curves" in create_all_curves_plots_by_category) so multi-well
    comparison does not create one ultra-thin track per curve.
    """
    family_aliases: Dict[str, Tuple[str, ...]] = {
        "Gamma Ray": ("GR", "GAMMA", "GRC"),
        "SP": ("SP", "SPONT"),
        "Caliper": ("CALI", "CAL", "HCAL"),
        "Resistivity": ("RES", "RT", "RLL", "LLD", "LLS", "ILD", "ILM", "MSFL", "AT90", "AHT"),
        "Bulk Density": ("RHOB", "RHO", "DENS", "DEN"),
        "Density Correction": ("DRHO", "DRH", "DCOR"),
        "Neutron Porosity": ("NPHI", "PHIN", "NPOR", "TNPH"),
        "Sonic DT": ("DT", "DTCO", "DTC", "AC", "SLOW"),
        "Sonic DTS": ("DTS", "DTSH", "DTSM", "SHEAR"),
        "Photoelectric": ("PE", "PEF"),
        "Pressure": ("PRES", "PRESS", "PP", "BHP", "POREP"),
        "Temperature": ("TEMP", "TMP", "BHT"),
        "Dip": ("DIP", "DIPA", "DIPM"),
        "Azimuth": ("AZI", "AZIM", "AZM"),
        "Inclination": ("INC", "INCL", "DEV"),
    }

    def _normalize_mnemonic(mnemonic: str) -> str:
        mn = (mnemonic or "").upper().strip()
        mn = re.sub(r"[:\-]\d+$", "", mn)
        mn = re.sub(r"_[FSU]$", "", mn)
        mn = re.sub(r"[^A-Z0-9]", "", mn)
        return mn

    alias_to_family: Dict[str, str] = {}
    for family, aliases in family_aliases.items():
        for alias in aliases:
            alias_to_family[_normalize_mnemonic(alias)] = family

    def _family_for_curve(mnemonic: str) -> str:
        normalized = _normalize_mnemonic(mnemonic)
        if not normalized:
            return "Misc Other"
        for alias_norm, family_name in alias_to_family.items():
            if normalized == alias_norm or normalized.startswith(alias_norm):
                return family_name
        best_family = "Misc Other"
        best_score = 0.0
        for alias_norm, family_name in alias_to_family.items():
            score = SequenceMatcher(None, normalized, alias_norm).ratio()
            if score > best_score:
                best_score = score
                best_family = family_name
        return best_family if best_score >= 0.75 else "Misc Other"

    family_order = list(family_aliases.keys()) + ["Misc Other"]
    bucket: Dict[str, List[str]] = {name: [] for name in family_order}
    for mn in curves:
        fam = _family_for_curve(mn)
        bucket.setdefault(fam, []).append(mn)

    out: List[Tuple[str, List[str]]] = []
    for fam in family_order:
        mns = sorted(set(bucket.get(fam, [])))
        if mns:
            out.append((fam, mns))
    return out


def create_well_comparison_plots(
    las_file_paths: list,
    formation_details_list: list,
    output_dir: str,
    display_depth_unit: str = "m",
) -> list:
    """
    Create overlaid depth plots comparing curves across multiple wells.
    One plot per curve category. Each well gets a distinct color.

    Args:
        las_file_paths: List of absolute paths to LAS files.
        formation_details_list: Reserved for future formation-band overlays; not currently used.
        output_dir: Directory to save PNG files.
        display_depth_unit: "m" or "ft".

    Returns:
        List of (output_path, category_label) tuples for each generated plot.
    """
    import uuid as _uuid
    from collections import defaultdict

    WELL_COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    # Load each LAS and build per-well data
    wells = []
    for i, path in enumerate(las_file_paths):
        try:
            las = _get_or_read_las(path)
            df = las.df().reset_index()
            depth_col = df.columns[0]
            depth_raw = df[depth_col].astype(float)  # keep as Series for index-aligned boolean indexing
            las_unit = _detect_depth_unit(las)
            if las_unit == "ft" and display_depth_unit == "m":
                depth = depth_raw * FT_TO_M
            elif las_unit == "m" and display_depth_unit == "ft":
                depth = depth_raw * M_TO_FT
            else:
                depth = depth_raw
            well_name = ""
            try:
                well_name = str(las.well["WELL"].value or "").strip()
            except Exception:
                pass
            if not well_name:
                well_name = f"Well {i + 1}"
            color = WELL_COLORS[i % len(WELL_COLORS)]
            wells.append({
                "name": well_name,
                "color": color,
                "depth": depth,
                "df": df,
                "las": las,
            })
        except Exception:
            continue

    if not wells:
        return []

    # Collect all curve mnemonics and their categories across all wells
    all_mnemonics: Dict[str, str] = {}
    for well in wells:
        df = well["df"]
        for col in df.columns[1:]:
            if col in all_mnemonics:
                continue
            mn_upper = col.upper()
            unit_raw = ""
            for curve in well["las"].curves:
                if (getattr(curve, "mnemonic", "") or "").upper() == mn_upper:
                    unit_raw = (getattr(curve, "unit", "") or "").lower().strip()
                    break
            cat = _CATEGORY_MAP.get(unit_raw, "Other")
            all_mnemonics[col] = cat

    # Group mnemonics by category
    cat_curves: Dict[str, list] = defaultdict(list)
    for mn, cat in all_mnemonics.items():
        cat_curves[cat].append(mn)

    results = []
    depth_label = "ft" if display_depth_unit == "ft" else "m"

    for cat in _CATEGORY_ORDER:
        curves = cat_curves.get(cat, [])
        if not curves:
            continue

        # Check that at least one well has at least one of these curves with valid data
        any_valid = False
        for mnem in curves:
            for well in wells:
                if mnem in well["df"].columns:
                    series = well["df"][mnem].replace([np.inf, -np.inf], np.nan).astype(float)
                    if series.notna().sum() > 2:
                        any_valid = True
                        break
            if any_valid:
                break
        if not any_valid:
            continue

        # "Other" category: group mnemonics into families (same idea as single-LAS Other Curves).
        # Other categories: one subplot per mnemonic (standard suite).
        if cat == "Other":
            plot_groups = group_mnemonics_into_families_for_comparison(curves)
        else:
            plot_groups = [(mn, [mn]) for mn in sorted(curves)]

        n_groups = len(plot_groups)
        fig_w = min(18.0, max(6.5, n_groups * 2.2 + 1.2))
        fig_h = min(12.0, fig_w * 0.82)
        fig, axes = plt.subplots(1, n_groups, figsize=(fig_w, fig_h), sharey=True)
        if n_groups == 1:
            axes = [axes]

        fig.suptitle(f"{cat} — Well Comparison", fontsize=11, y=0.96)

        linestyle_cycle = ["-", "--", ":", (0, (5, 3))]

        for ax, (track_title, mnems) in zip(axes, plot_groups):
            plotted = False
            for mi, mnem in enumerate(mnems):
                ls = linestyle_cycle[mi % len(linestyle_cycle)]
                for well in wells:
                    df = well["df"]
                    if mnem not in df.columns:
                        continue
                    series = df[mnem].replace([np.inf, -np.inf], np.nan).astype(float)
                    valid = series.notna()
                    if valid.sum() < max(1, int(len(series) * 0.02)):
                        continue
                    ax.plot(
                        series[valid].values,
                        well["depth"][valid].values,
                        "-",
                        color=well["color"],
                        linestyle=ls,
                        linewidth=1.0,
                        alpha=0.85,
                        label=f"{well['name']} — {mnem}",
                    )
                    plotted = True
            if not plotted:
                ax.set_visible(False)
                continue
            ax.set_title(track_title, fontsize=8)
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="x", labelsize=7, rotation=35)
            ax.tick_params(axis="y", labelsize=7)
            if ax is axes[0]:
                ax.set_ylabel(f"Depth ({depth_label})", fontsize=9)
            if cat == "Other" and track_title == "Resistivity":
                try:
                    ax.set_xscale("log")
                except Exception:
                    pass
            try:
                if ax.get_xscale() != "log":
                    ax.locator_params(axis="x", nbins=3)
            except Exception:
                pass

        for ax in reversed(axes):
            if ax.get_visible():
                ax.legend(fontsize=5, loc="upper left", framealpha=0.92, ncol=1)
                break

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.subplots_adjust(right=0.88, wspace=0.28)
        plot_id = str(_uuid.uuid4())
        out_path = os.path.join(output_dir, f"{plot_id}.png")
        try:
            fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.25)
        finally:
            plt.close(fig)
        results.append((out_path, cat))

    return results


# ---------------------------------------------------------------------------
# Stress profile calculation and plot
# ---------------------------------------------------------------------------

# Dynamic-to-static conversion factors (standard empirical corrections)
_DYN_TO_STATIC_PR  = 0.88
_DYN_TO_STATIC_YM  = 1.48
_GRAVITY = 9.80665              # m/s²
_GCC_TO_MPA_PER_M = _GRAVITY * 1000 / 1e6   # (g/cc) * m -> MPa
# Default stress-model inputs
_DEFAULT_BIOT = 1.0
_DEFAULT_RHO_OVERBURDEN = 2.10  # g/cc, used only above the first RHOB sample (glacial drift / shallow shale)
_DEFAULT_MU_FRICTION = 0.6      # Byerlee / Zoback (2007) frictional limit
# Pore pressure (log-based methods, fitted on shale points only)
PP_METHODS = ("hydrostatic", "eaton_sonic", "eaton_res", "bowers", "porosity")
_EATON_N_SONIC, _EATON_N_RES = 3.0, 1.2      # Eaton (1975) standard exponents
_BOWERS_V0 = 1524.0                          # m/s (5000 ft/s), Bowers (1995)
_RHO_MATRIX_SS = 2.65                        # g/cc, for density porosity when no DPHI curve
_VSH_SHALE_CUTOFF = 0.60
_SHALE_MAX_RHOB, _SHALE_MIN_NPHI = 2.65, 0.15  # reject tight / carbonate high-GR samples
_MIN_SHALE_POINTS_FOR_NCT = 30
_PP_SMOOTH_WINDOW_M = 12.0     # median filter length for shale-derived PP
# Sanity bands (kPa/m). WCSB: Sv max ≈ 23.8 (AGS); global range ~19–26.
_SV_GRAD_RANGE = (19.0, 26.0)


def _normalized_log(las: lasio.LASFile, df: pd.DataFrame, curve_type: str,
                    curve_selections: Optional[Dict[str, str]]) -> Optional[np.ndarray]:
    """Return a curve (unit-normalized, QC'd) as float array, or None if not available."""
    try:
        mn = select_curve(las, curve_type, curve_selections=curve_selections)
    except ValueError:
        return None
    if not mn or mn not in df.columns:
        return None
    unit = las.curves[mn].unit
    v = pd.to_numeric(df[mn], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float).values
    if not np.isfinite(v).any():
        return None
    med = float(np.nanmedian(v))
    if curve_type in ("DT", "DTS") and _is_per_meter_slowness(unit):
        v = v * FT_TO_M
    elif curve_type == "RHOB" and (_is_kg_per_m3(unit) or med > 100):
        v = v * 0.001
    elif curve_type in ("NPHI", "DPHI") and ((unit or "").strip().upper() in ("%", "PU", "P.U.", "PERCENT") or med > 1.0):
        v = v / 100.0
    if curve_type in QC_LOG_LIMITS:
        lo, hi = QC_LOG_LIMITS[curve_type]
        v = np.where((v >= lo) & (v <= hi), v, np.nan)
    if curve_type == "RES":
        v = np.where(v > 0, v, np.nan)
    return v


def build_stress_input_logs(
    las: lasio.LASFile,
    curve_selections: Optional[Dict[str, str]] = None,
    kb_m: float = 0.0,
) -> pd.DataFrame:
    """
    Full-length log table (whole LAS, NOT trimmed to formation tops) used for Sv and pore pressure.
    Columns: DEPT (MD, m), Z_m (depth below ground, m; vertical well assumed),
    RHOB, DT, NPHI, GR, RES, DPHI, VP (km/s).
    DPHI falls back to density porosity from RHOB (sandstone matrix 2.65 g/cc, fluid 1.0 g/cc).
    """
    df = las.df().reset_index()
    to_m = FT_TO_M if _detect_depth_unit(las) == "ft" else 1.0
    logs = pd.DataFrame({"DEPT": df[df.columns[0]].astype(float).values * to_m})
    for ctype in ("RHOB", "DT", "NPHI", "GR", "RES", "DPHI"):
        v = _normalized_log(las, df, ctype, curve_selections)
        logs[ctype] = v if v is not None else np.nan
    if logs["DPHI"].isna().all():
        logs["DPHI"] = (_RHO_MATRIX_SS - logs["RHOB"]) / (_RHO_MATRIX_SS - 1.0)
    logs["VP"] = 304.8 / logs["DT"]
    logs = (logs.dropna(subset=["DEPT"]).sort_values("DEPT")
                .drop_duplicates("DEPT").reset_index(drop=True))
    logs["Z_m"] = (logs["DEPT"] - kb_m).clip(lower=0.0)
    return logs


def _overburden(z_m: np.ndarray, rhob: np.ndarray, rho_unlogged: float) -> np.ndarray:
    """Sv (MPa) from ground surface. Gaps inside the log are interpolated; above the first
    RHOB sample rho_unlogged is used; below the last sample the last value is carried down."""
    rho = pd.Series(rhob, dtype=float).interpolate(limit_area="inside")
    valid = rho.notna().values
    if not valid.any():
        rho[:] = rho_unlogged
    else:
        rho.iloc[: int(np.argmax(valid))] = rho_unlogged
        rho = rho.ffill()
    z = np.concatenate([[0.0], z_m])
    r = np.concatenate([[rho_unlogged], rho.values])
    return integrate.cumulative_trapezoid(r * _GCC_TO_MPA_PER_M, z, initial=0)[1:]


def _shale_mask(logs: pd.DataFrame, interval: pd.Series) -> Tuple[pd.Series, Optional[Tuple[float, float]]]:
    """Shale points for compaction trends: GR-index Vsh ≥ cutoff, not tight/carbonate."""
    gr = logs["GR"].where(interval)
    none = pd.Series(False, index=logs.index)
    if gr.notna().sum() < _MIN_SHALE_POINTS_FOR_NCT:
        return none, None
    gr_clean, gr_shale = np.nanpercentile(gr, [5, 95])
    if gr_shale - gr_clean < 5:
        return none, None
    vsh = ((logs["GR"] - gr_clean) / (gr_shale - gr_clean)).clip(0, 1)
    mask = interval & (vsh >= _VSH_SHALE_CUTOFF) & (logs["RHOB"] < _SHALE_MAX_RHOB)
    if logs["NPHI"].notna().any():
        mask &= logs["NPHI"] > _SHALE_MIN_NPHI
    return mask.fillna(False), (float(gr_clean), float(gr_shale))


def _shale_to_curve(raw: np.ndarray, sv: np.ndarray, ph: np.ndarray, shale: pd.Series, z: np.ndarray) -> np.ndarray:
    """Notebook `shale_to_curve`: bound to [0, Sv], keep shale points, interpolate across sands,
    median-smooth (~12 m window), cap at Sv; gaps fall back to hydrostatic."""
    raw = np.clip(raw, 0, sv)
    s = pd.Series(np.where(shale.values, raw, np.nan)).interpolate(limit_direction="both")
    step = float(np.nanmedian(np.diff(z))) if len(z) > 1 else 1.0
    win = max(5, int(round(_PP_SMOOTH_WINDOW_M / max(step, 1e-3))) | 1)
    s = s.rolling(win, center=True, min_periods=3).median()
    pp = np.minimum(s.values, sv)
    return np.where(np.isfinite(pp), pp, ph)


def compute_pore_pressures(
    logs: pd.DataFrame, sv: np.ndarray, ph: np.ndarray, shale: pd.Series,
) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, str]]:
    """
    All pore-pressure methods from MEM_ExperimentingNewCalc_reviewed.ipynb (section 7).
    Every trend is fitted on shale points only; shale estimates are filled across sands.

      hydrostatic : Pp = ρw·g·z
      eaton_sonic : Pp = Sv − (Sv − Ph)(Δt_n/Δt)^3,  ln Δt_n = a + b·z          (Eaton, 1975)
      eaton_res   : Pp = Sv − (Sv − Ph)(R/R_n)^1.2,  ln R_n = a + b·z            (Eaton, 1975)
      bowers      : Vp = V0 + A·σ'^B fitted with σ' = Sv − Ph on shales,
                    Pp = Sv − ((Vp − V0)/A)^(1/B), V0 = 1524 m/s (loading curve)  (Bowers, 1995)
      porosity    : φ = φ0·exp(−β σ'), fitted on shale density porosity,
                    Pp = Sv − ln(φ0/φ)/β                                        (Athy; Flemings et al., 2002)

    Returns ({method: array or None if not computable}, {method: fit summary or reason it was skipped}).
    Unlike the notebook, a trend with a non-physical slope/coefficient is rejected (None) instead of used.
    """
    z = logs["Z_m"].values
    sig_hyd = sv - ph
    base_ok = shale.values & np.isfinite(sv) & (sig_hyd > 0)
    results: Dict[str, Optional[np.ndarray]] = {"hydrostatic": ph.copy()}
    info: Dict[str, str] = {"hydrostatic": f"rho_w*g*z"}

    def _enough(ok: np.ndarray, name: str) -> bool:
        if ok.sum() < _MIN_SHALE_POINTS_FOR_NCT:
            results[name] = None
            info[name] = f"skipped: only {int(ok.sum())} usable shale points (<{_MIN_SHALE_POINTS_FOR_NCT})"
            return False
        return True

    # 1-2) Eaton sonic / resistivity
    for name, col, n in (("eaton_sonic", "DT", _EATON_N_SONIC), ("eaton_res", "RES", _EATON_N_RES)):
        ok = base_ok & logs[col].notna().values
        if not _enough(ok, name):
            continue
        b, a = np.polyfit(z[ok], np.log(logs[col].values[ok]), 1)
        # Normal compaction: slowness decreases and resistivity increases with depth.
        if (col == "DT" and b >= 0) or (col == "RES" and b <= 0):
            results[name] = None
            info[name] = (f"skipped: shale NCT has the wrong slope (b={b:.2e}/m), typical of "
                          "exhumed/over-compacted or under-pressured shales")
            continue
        trend = np.exp(a + b * z)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = trend / logs[col].values if col == "DT" else logs[col].values / trend
            raw = sv - sig_hyd * ratio ** n
        results[name] = _shale_to_curve(raw, sv, ph, shale, z)
        info[name] = f"NCT ln({col}) = {a:.3f} + {b:.2e}*z on {int(ok.sum())} shale points, n={n}"

    # 3) Bowers loading curve
    vp_ms = logs["VP"].values * 1000.0
    ok = base_ok & np.isfinite(vp_ms) & (vp_ms > _BOWERS_V0)
    if _enough(ok, "bowers"):
        try:
            from scipy.optimize import curve_fit
            (A_b, B_b), _ = curve_fit(lambda s, A, B: _BOWERS_V0 + A * s ** B,
                                      sig_hyd[ok], vp_ms[ok], p0=[100.0, 0.8], maxfev=20000)
            if not (A_b > 0 and 0 < B_b < 2):
                raise ValueError(f"non-physical fit A={A_b:.3g}, B={B_b:.3g}")
            with np.errstate(invalid="ignore"):
                eff = (np.clip(vp_ms - _BOWERS_V0, 0, None) / A_b) ** (1.0 / B_b)
            results["bowers"] = _shale_to_curve(sv - eff, sv, ph, shale, z)
            info["bowers"] = f"Vp = {_BOWERS_V0:.0f} + {A_b:.1f}*sigma_eff^{B_b:.3f} (m/s, MPa) on {int(ok.sum())} shale points"
        except Exception as e:
            results["bowers"] = None
            info["bowers"] = f"skipped: fit failed ({e})"

    # 4) Porosity / compaction (density porosity)
    phi = logs["DPHI"].clip(0.01, 0.6).values
    ok = base_ok & np.isfinite(phi)
    if _enough(ok, "porosity"):
        slope, lnphi0 = np.polyfit(sig_hyd[ok], np.log(phi[ok]), 1)
        beta, phi0 = -slope, float(np.exp(lnphi0))
        if beta <= 0 or not (0.05 < phi0 < 0.9):
            results["porosity"] = None
            info["porosity"] = f"skipped: non-physical compaction fit (phi0={phi0:.3f}, beta={beta:.4f}/MPa)"
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = sv - np.log(phi0 / phi) / beta
            results["porosity"] = _shale_to_curve(raw, sv, ph, shale, z)
            info["porosity"] = f"phi0 = {phi0:.3f}, beta = {beta:.4f} 1/MPa on {int(ok.sum())} shale points"

    return results, info


def _calibrate_strains(
    z: np.ndarray, sv: np.ndarray, pp: np.ndarray, nu: np.ndarray, e_mpa: np.ndarray, alpha: float,
    points: List[List[float]], strain_ratio: float,
) -> Tuple[float, float]:
    """
    Least-squares tectonic strains (εh, εH) matching measured stresses.
    points: [[depth_m, shmin_MPa], ...] or [[depth_m, shmin_MPa, shmax_MPa], ...].
    With Shmin only, εH = strain_ratio·εh is assumed.
    """
    good = np.isfinite(nu) & np.isfinite(e_mpa) & np.isfinite(sv) & np.isfinite(pp)
    gi = np.flatnonzero(good)
    if gi.size == 0:
        raise ValueError("No valid elastic properties to calibrate strains against.")
    rows, rhs, has_shmax = [], [], False
    for p in points:
        i = gi[np.argmin(np.abs(z[gi] - float(p[0])))]
        c1 = e_mpa[i] / (1 - nu[i] ** 2)
        c2 = nu[i] * c1
        s0 = nu[i] / (1 - nu[i]) * (sv[i] - alpha * pp[i]) + alpha * pp[i]
        rows.append([c1, c2]); rhs.append(float(p[1]) - s0)
        if len(p) > 2 and p[2] is not None:
            rows.append([c2, c1]); rhs.append(float(p[2]) - s0); has_shmax = True
    M, y = np.array(rows), np.array(rhs)
    if not has_shmax:
        eh = np.linalg.lstsq((M[:, 0] + strain_ratio * M[:, 1])[:, None], y, rcond=None)[0][0]
        return float(eh), float(strain_ratio * eh)
    eh, eH = np.linalg.lstsq(M, y, rcond=None)[0]
    return float(eh), float(eH)


def compute_stress_profile_data(
    MechProp: pd.DataFrame,
    logData: pd.DataFrame,
    las: Optional[lasio.LASFile] = None,
    curve_selections: Optional[Dict[str, str]] = None,
    rhow: float = 1.0,
    biot: float = _DEFAULT_BIOT,
    rho_overburden: float = _DEFAULT_RHO_OVERBURDEN,
    kb_m: float = 0.0,
    pp_method: str = "hydrostatic",
    eps_h: float = 0.0,
    eps_H: float = 0.0,
    shmin_calibration: Optional[List[List[float]]] = None,
    strain_ratio: float = 1.0,
    mu: float = _DEFAULT_MU_FRICTION,
) -> pd.DataFrame:
    """
    In-situ stress profile.

      Sv     = ∫₀ᶻ ρb·g dz from ground surface over the WHOLE LAS (rho_overburden above the first RHOB sample)
      Phyd   = ρw·g·z
      PP     = hydrostatic | Eaton sonic | Eaton resistivity (shale NCT, falls back to hydrostatic)
      σh/σH  = ν/(1−ν)(Sv − αPP) + αPP + E/(1−ν²)·εh,H + νE/(1−ν²)·εH,h   (poroelastic horizontal strain)
      εh, εH = given, or least-squares calibrated to measured Shmin (DFIT/minifrac/LOT)
      Limits = frictional faulting, f = (√(μ²+1)+μ)²: Shmin ≥ (Sv−PP)/f + PP; SHmax ≤ f(Sv−PP)+PP
               and SHmax ≤ f(Shmin−PP)+PP. Stresses outside are clipped and counted.
      σ_eff  = σ − αPP
    The well is assumed vertical (MD = TVD). Depths in MechProp/logData are MD in meters.

    Returns a copy of MechProp with Sv, HydroStatic, PP, Sv_eff, PRaS, YMS, Sighmin, SigHmax,
    Sighmin_eff, SigHmax_eff, Shmin_lowerNF, SHmax_upperRF, Regime. Run metadata is in out.attrs["stress_info"].
    """
    notes: List[str] = []
    if pp_method not in PP_METHODS:
        notes.append(f"Unknown pp_method '{pp_method}'; used hydrostatic.")
        pp_method = "hydrostatic"
    if not 0.0 < biot <= 1.0:
        raise ValueError("biot must be in (0, 1].")

    # Full-length logs: whole LAS when available, otherwise the formation-trimmed log data
    if las is not None:
        logs = build_stress_input_logs(las, curve_selections, kb_m=kb_m)
    else:
        logs = pd.DataFrame({"DEPT": logData["DEPT"].astype(float).values,
                             "RHOB": logData["RHOB"].astype(float).values})
        for c in ("DT", "NPHI", "GR", "RES"):
            logs[c] = logData[c].astype(float).values if c in logData.columns else np.nan
        logs["DPHI"] = (_RHO_MATRIX_SS - logs["RHOB"]) / (_RHO_MATRIX_SS - 1.0)
        logs["VP"] = 304.8 / logs["DT"]
        logs = logs.sort_values("DEPT").drop_duplicates("DEPT").reset_index(drop=True)
        logs["Z_m"] = (logs["DEPT"] - kb_m).clip(lower=0.0)
        notes.append("LAS not supplied: Sv integrated over the analysed interval only.")

    z = logs["Z_m"].values
    sv_full = _overburden(z, logs["RHOB"].values, rho_overburden)
    ph_full = rhow * _GCC_TO_MPA_PER_M * z

    d_mech = MechProp["DEPT"].astype(float).values
    interval = logs["DEPT"].between(np.nanmin(d_mech), np.nanmax(d_mech)) if len(d_mech) else logs["DEPT"].notna()
    shale, gr_cut = _shale_mask(logs, interval)
    pp_all, pp_fit_info = compute_pore_pressures(logs, sv_full, ph_full, shale)
    if pp_all.get(pp_method) is None:
        notes.append(f"{pp_method}: {pp_fit_info.get(pp_method)}; used hydrostatic for stresses.")
        pp_used = "hydrostatic (fallback)"
        pp_full = pp_all["hydrostatic"]
    else:
        pp_used = pp_method
        pp_full = pp_all[pp_method]

    # Map full-length curves onto MechProp depths
    out = MechProp.copy()
    D = logs["DEPT"].values
    out["Sv"] = np.interp(d_mech, D, sv_full)
    out["HydroStatic"] = np.interp(d_mech, D, ph_full)
    out["PP"] = np.interp(d_mech, D, pp_full)
    for name, arr in pp_all.items():  # every method kept for comparison
        out[f"PP_{name}"] = np.interp(d_mech, D, arr) if arr is not None else np.nan
    z_mech = np.clip(d_mech - kb_m, 0.0, None)

    alpha_pp = biot * out["PP"]
    out["Sv_eff"] = out["Sv"] - alpha_pp

    # Static elastic properties (dynamic → static conversion)
    out["PRaS"] = _DYN_TO_STATIC_PR * out["PRa"]
    out["YMS"]  = out["YM"] / _DYN_TO_STATIC_YM
    nu = out["PRaS"]
    e_mpa = out["YMS"] * 1000.0  # GPa -> MPa so E·ε is in MPa

    strain_source = "user-supplied" if (eps_h or eps_H) else "none (uniaxial strain)"
    if shmin_calibration:
        eps_h, eps_H = _calibrate_strains(
            z_mech, out["Sv"].values, out["PP"].values, nu.values, e_mpa.values, biot,
            shmin_calibration, strain_ratio,
        )
        strain_source = f"calibrated to {len(shmin_calibration)} measured stress point(s)"
    if eps_h > eps_H:
        eps_h, eps_H = eps_H, eps_h

    def _poroelastic(e_h, e_H):
        """(B) Poroelastic horizontal-strain model — Thiercelin & Plumb (1994); Blanton & Olson (1999)."""
        base = (nu / (1 - nu)) * (out["Sv"] - alpha_pp) + alpha_pp
        s_min = base + (e_mpa / (1 - nu ** 2)) * e_h + (nu * e_mpa / (1 - nu ** 2)) * e_H
        s_max = base + (e_mpa / (1 - nu ** 2)) * e_H + (nu * e_mpa / (1 - nu ** 2)) * e_h
        return s_min, s_max

    # (A) Uniaxial strain / Eaton (1969) fracture-gradient model (no tectonics)
    out["Shmin_uniaxial"] = (nu / (1 - nu)) * (out["Sv"] - alpha_pp) + alpha_pp
    # (C) Original notebook's Sv-derived strains, with corrected Pp/alpha terms — comparison only
    #     (not traceable to a peer-reviewed source; never used for the main result)
    with np.errstate(divide="ignore", invalid="ignore"):
        eh_c = out["Sv"] * nu / e_mpa * (1 / (1 - nu) - 1)
        eH_c = out["Sv"] * nu / e_mpa * (1 - nu ** 2 / (1 - nu))
    out["Shmin_orig"], out["SHmax_orig"] = _poroelastic(eh_c, eH_c)
    # (B) Main result: poroelastic with given or calibrated strains
    shmin, shmax = _poroelastic(eps_h, eps_H)
    out["Shmin_pe_raw"], out["SHmax_pe_raw"] = shmin, shmax

    # (D) Frictional-faulting limits (Jaeger & Cook; Zoback 2007)
    f = (np.sqrt(mu ** 2 + 1) + mu) ** 2
    sv, pp = out["Sv"], out["PP"]
    out["Shmin_lowerNF"] = (sv - pp) / f + pp
    out["SHmax_upperRF"] = f * (sv - pp) + pp
    below_nf = shmin < out["Shmin_lowerNF"]
    shmin = shmin.where(~below_nf, out["Shmin_lowerNF"])
    upper = np.minimum(out["SHmax_upperRF"], f * (shmin - pp) + pp)
    above = shmax > upper
    shmax = shmax.where(~above, upper)
    shmax = np.maximum(shmax, shmin)

    out["Sighmin"], out["SigHmax"] = shmin, shmax
    out["SHmax_upperSS"] = f * (shmin - pp) + pp
    out["Sighmin_eff"] = shmin - alpha_pp
    out["SigHmax_eff"] = shmax - alpha_pp
    finite = np.isfinite(sv) & np.isfinite(shmin) & np.isfinite(shmax)
    out["Regime"] = np.where(~finite, None,
                     np.where(sv >= shmax, "Normal faulting",
                     np.where(shmin >= sv, "Reverse faulting", "Strike-slip")))

    # Sanity checks
    with np.errstate(divide="ignore", invalid="ignore"):
        sv_grad = float(np.nanmedian(out["Sv"] / z_mech * 1000)) if len(z_mech) else float("nan")
    if np.isfinite(sv_grad) and not (_SV_GRAD_RANGE[0] <= sv_grad <= _SV_GRAD_RANGE[1]):
        notes.append(f"Median Sv gradient {sv_grad:.1f} kPa/m is outside {_SV_GRAD_RANGE} — check RHOB, depth unit and KB.")
    if np.isfinite(logs["RHOB"]).sum() == 0:
        notes.append(f"No usable RHOB: Sv uses constant {rho_overburden} g/cc.")
    first_rhob = logs.loc[logs["RHOB"].notna(), "Z_m"]
    out.attrs["stress_info"] = {
        "pp_method_requested": pp_method,
        "pp_method_used": pp_used,
        "pp_methods": pp_fit_info,
        "biot": biot,
        "rhow": rhow,
        "rho_overburden": rho_overburden,
        "unlogged_top_m": float(first_rhob.iloc[0]) if len(first_rhob) else float("nan"),
        "kb_m": kb_m,
        "mu": mu,
        "eps_h": eps_h,
        "eps_H": eps_H,
        "strain_source": strain_source,
        "shale_points": int(shale.sum()),
        "gr_clean_shale": gr_cut,
        "sv_gradient_kpa_m": sv_grad,
        "n_shmin_raised_to_NF_limit": int(below_nf.sum()),
        "n_shmax_capped_at_limit": int(above.sum()),
        "notes": notes,
    }
    return out


def create_stress_plot(
    stress_df: pd.DataFrame,
    output_path: str,
    display_depth_unit: str = "m",
    measurements: Optional[pd.DataFrame] = None,
) -> str:
    """
    Plot in-situ stress profile: Sv, HydroStatic, PP, Sv_eff, SigHmax_eff, Sighmin_eff vs depth.

    Args:
        stress_df:          DataFrame from compute_stress_profile_data (DEPT in meters).
        output_path:        Path to save the PNG.
        display_depth_unit: "m" or "ft" for the depth axis label.

    Returns:
        output_path on success.
    """
    df = stress_df.copy()
    if display_depth_unit == "ft":
        df["DEPT"] = df["DEPT"].astype(float) * M_TO_FT

    depth = df["DEPT"].values
    z_m = stress_df["DEPT"].astype(float).values  # meters (for gradients)

    def _smooth(col):
        return pd.Series(df[col].values, dtype=float).rolling(window=20, min_periods=1, center=True).mean().values

    def _draw(ax, col, color, ls, label, lw=1.6, values=None):
        if values is None:
            if col not in df.columns:
                return
            values = _smooth(col)
        valid = np.isfinite(values)
        if valid.any():
            ax.plot(values[valid], depth[valid], color=color, linestyle=ls, linewidth=lw, label=label)

    fig, axs = plt.subplots(1, 3, figsize=(18, 12), sharey=True)

    # Panel 1 — pressures, every pore-pressure method
    ax = axs[0]
    _draw(ax, "Sv", "k", "-", "Sv", lw=2)
    _draw(ax, "HydroStatic", "#17becf", "--", "Hydrostatic")
    for name, color in (("eaton_sonic", "#d62728"), ("eaton_res", "#e377c2"),
                        ("bowers", "#2ca02c"), ("porosity", "#ff7f0e")):
        c = f"PP_{name}"
        if c in df.columns and np.isfinite(df[c].astype(float)).any():
            _draw(ax, c, color, "-", f"Pp {name}", lw=1.0)
    _draw(ax, "PP", "#9467bd", "-.", "Pp used for stresses", lw=2)
    ax.set_title("Pressures [MPa]", fontsize=12, fontweight="bold")

    # Panel 2 — total stresses with method comparison and frictional limits
    ax = axs[1]
    _draw(ax, "Sv", "k", "-", "Sv", lw=2)
    _draw(ax, "Shmin_uniaxial", "#17becf", "-", "Shmin uniaxial (A)", lw=1.0)
    _draw(ax, "SigHmax", "#d62728", "-", "SHmax poroelastic (B)", lw=2.6)
    _draw(ax, "Sighmin", "#1f77b4", "-", "Shmin poroelastic (B)", lw=1.4)
    _draw(ax, "Shmin_lowerNF", "#1f77b4", ":", "Shmin lower limit (NF)")
    _draw(ax, "SHmax_upperSS", "#d62728", ":", "SHmax upper limit (SS)")
    _draw(ax, "PP", "#9467bd", "-.", "Pp")
    ax.set_title("Total stresses [MPa]", fontsize=12, fontweight="bold")

    # Panel 3 — gradients vs AGS references
    ax = axs[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        for col, color in (("Sv", "k"), ("SigHmax", "#d62728"), ("Sighmin", "#1f77b4"),
                           ("HydroStatic", "#17becf"), ("PP", "#9467bd")):
            if col in df.columns:
                _draw(ax, col, color, "-", col, lw=1.2, values=_smooth(col) / np.where(z_m > 0, z_m, np.nan) * 1000)
    ax.axvline(16.6, color="#1f77b4", ls=":", lw=1, label="AGS Shmin avg 16.6")
    ax.axvline(23.8, color="k", ls=":", lw=1, label="AGS Sv max 23.8")
    ax.set_xlim(0, 45)
    ax.set_title("Gradients [kPa/m]", fontsize=12, fontweight="bold")

    # Measured data overlay (DST/RFT pore pressure, DFIT/minifrac/LOT stresses)
    if measurements is not None and not measurements.empty:
        md = measurements["depth_m"].astype(float) * (M_TO_FT if display_depth_unit == "ft" else 1.0)
        style = {"PP": ("o", "#9467bd", "Measured Pp"), "Shmin": ("^", "#1f77b4", "Measured Shmin"),
                 "SHmax": ("v", "#d62728", "Measured SHmax"), "Sv": ("s", "k", "Measured Sv")}
        for kind, (mk, color, label) in style.items():
            sel = (measurements["kind"] == kind).values
            if not sel.any():
                continue
            kw = dict(marker=mk, s=70, facecolor="white", edgecolor=color, linewidths=2, zorder=6, label=label)
            for a in ((axs[0], axs[1]) if kind == "PP" else (axs[1],)):
                a.scatter(measurements.loc[sel, "value_mpa"], md[sel], **kw)
            axs[2].scatter(measurements.loc[sel, "grad_kpa_m"], md[sel], **kw)

    axs[0].invert_yaxis()
    depth_label = "Depth (ft)" if display_depth_unit == "ft" else "Depth (m)"
    axs[0].set_ylabel(depth_label, fontsize=11)
    for a in axs:
        a.grid(True, alpha=0.35)
        a.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("In-Situ Stress Profile", fontsize=14, fontweight="bold")
    plt.tight_layout()

    fig.canvas.draw()
    pos = axs[0].get_position()
    dpi = 150
    fig_h_px = int(fig.get_size_inches()[1] * dpi)
    fig_w_px = int(fig.get_size_inches()[0] * dpi)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)

    plot_bounds = {
        "imageHeightPx": fig_h_px,
        "imageWidthPx":  fig_w_px,
        "topPlotPx":     round((1.0 - float(pos.ymax)) * fig_h_px, 1),
        "bottomPlotPx":  round((1.0 - float(pos.ymin)) * fig_h_px, 1),
    }
    return output_path, plot_bounds


def get_stress_plot_data(
    stress_df: pd.DataFrame,
    display_depth_unit: str = "m",
) -> Dict[str, Any]:
    """
    Build hover JSON for the stress plot — same structure as get_facies_plot_data
    so the existing frontend tooltip logic works without changes.
    """
    stress_curve_cols = ["Sv", "HydroStatic", "PP", "Sighmin", "SigHmax", "Shmin_uniaxial",
                         "PP_eaton_sonic", "PP_eaton_res", "PP_bowers", "PP_porosity",
                         "Sv_eff", "SigHmax_eff", "Sighmin_eff"]
    df = stress_df.copy()

    depth = df["DEPT"].astype(float)
    if display_depth_unit == "ft":
        depth = depth * M_TO_FT

    depth_vals = [float(d) for d in depth]
    ztop = float(depth.min())
    zbot = float(depth.max())

    curves_out: Dict[str, list] = {}
    for col in stress_curve_cols:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            curves_out[col] = [
                None if (pd.isna(v) or not np.isfinite(float(v))) else round(float(v), 4)
                for v in df[col]
            ]

    formation = df["Formation"].tolist() if "Formation" in df.columns else [""] * len(df)

    curve_units = {col: "MPa" for col in stress_curve_cols}

    return {
        "depth":       depth_vals,
        "curves":      curves_out,
        "formation":   formation,
        "ztop":        ztop,
        "zbot":        zbot,
        "curve_names": list(curves_out.keys()),
        "depth_unit":  display_depth_unit,
        "curve_units": curve_units,
    }


# ---------------------------------------------------------------------------
# LLM-facing tools (@tool decorated — called by the MemAgent)
# ---------------------------------------------------------------------------

@tool
def list_formations(las_file_path: str) -> str:
    """
    List formation names found in the LAS file.

    Args:
        las_file_path: Absolute path to the LAS file

    Returns:
        Plain text: FORMATION: name per line, or an ERROR line if no formations found.
    """
    try:
        emit_progress("Listing formations...")
        las, formation_details, depth_unit = get_formation_and_tops(las_file_path)
        if formation_details.empty:
            return f"ERROR: No formation data found for well API: {las.well['API'].value}"
        depth_human = "feet" if depth_unit == "ft" else "meters"
        lines = [f"Depth unit in LAS file: {depth_human}", f"formations_count: {len(formation_details)}", ""]
        for _, row in formation_details.iterrows():
            lines.append(f"FORMATION: {row['FormationName']}")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def get_well_info(las_file_path: str) -> str:
    """Return well header info: well name, depth range, units, API number. Use when the user wants to know what's in the file."""
    emit_progress("Reading well header...")
    return get_well_information(las_file_path)


@tool
def get_curves_info(las_file_path: str) -> str:
    """Return all curve mnemonics, units, and descriptions from the LAS file."""
    emit_progress("Reading curve information...")
    return get_curves_information(las_file_path)


@tool
def detect_curve_duplicates_tool(las_file_path: str) -> str:
    """
    Check if multiple curves exist for the same measurement type (e.g. DT vs DTCO).
    Returns a report and comparison plot URLs for any duplicates found.
    Always call this before compute_mechanical_properties.

    Args:
        las_file_path: Absolute path to the LAS file
    """
    try:
        emit_progress("Checking for duplicate curves...")
        las, _, _ = get_formation_and_tops(las_file_path)
        las_curves = [c.mnemonic for c in las.curves]
        alias_dict = load_curve_aliases()
        if not alias_dict:
            return "ERROR: curve_aliases.json not found."
        dup = detect_curve_duplicates(las_curves, alias_dict)
        required_for_mech = {"DT", "RHOB", "NPHI"}
        lines = ["CURVE_DUPLICATE_REPORT", ""]
        for curve_type in ["DT", "DTS", "RHOB", "NPHI", "GR"]:
            found = dup.get(curve_type, [])
            if not found:
                lines.append(f"{curve_type}: 0 curves found.")
                if curve_type in required_for_mech:
                    lines.append(f"  WARNING: {curve_type} is required for mechanical properties.")
            elif len(found) == 1:
                lines.append(f"{curve_type}: 1 curve — {found[0]} (will be used automatically).")
            else:
                lines.append(f"{curve_type}: Multiple curves — {', '.join(found)}")
                try:
                    plot_id = str(uuid.uuid4())
                    plot_path = os.path.join(PLOTS_DIR, f"{plot_id}.png")
                    create_curve_comparison_plot(las_file_path, curve_type, found, plot_path)
                    lines.append(f"CURVE_COMPARISON_{curve_type}_URL: {API_BASE_URL}/api/v1/files/plot/{plot_id}")
                except Exception as e:
                    lines.append(f"CURVE_COMPARISON_{curve_type}_ERROR: {e}")
            lines.append("")
        lines.append("If duplicates were found, ask the user which curve to use, then call compute_mechanical_properties with curve_selections.")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def compute_mechanical_properties(las_file_path: str, curve_selections: str = "") -> str:
    """
    Compute mean mechanical properties per formation: Young's Modulus, Poisson's Ratio,
    Bulk Modulus, UCS, Cohesion, Friction Angle. Returns numeric data only, no plots.

    Args:
        las_file_path: Absolute path to the LAS file
        curve_selections: Optional JSON mapping curve type to chosen mnemonic, e.g. '{"DT": "DTCO"}'
    """
    try:
        emit_progress("Computing mechanical properties...")
        las, formation_details, _depth_unit = get_formation_and_tops(las_file_path)
        if formation_details.empty:
            return f"ERROR: No formation data found for well API: {las.well['API'].value}"
        selections = None
        if curve_selections and curve_selections.strip():
            try:
                import json as _json
                selections = _json.loads(curve_selections.strip())
            except Exception:
                return 'ERROR: curve_selections must be valid JSON, e.g. {"DT": "DTCO"}'

        MechProp, logData = Calculate_mechanical_Prop(las, formation_details, curve_selections=selections, las_file_path=las_file_path)
        MechPropMean = calculate_mechanical_properties_mean(MechProp)
        mean_by_formation = MechPropMean.groupby("Formation Code").first()

        lines = [
            "MECHANICAL_PROPERTIES_ANALYSIS",
            "status: complete",
            f"formations_analyzed: {len(formation_details)}",
            f"total_data_points: {len(MechProp)}",
        ]
        qc = logData.attrs.get("qc") or {}
        if qc:
            qc_parts = [f"{k}={v}" for k, v in qc.items() if k.endswith(("_out_of_range", "_invalid")) and v]
            lines.append(f"valid_elastic_points: {qc.get('rows_with_valid_YM', 0)} of {qc.get('rows_in_formations', len(MechProp))}")
            lines.append("qc_samples_removed: " + (", ".join(qc_parts) if qc_parts else "none"))
        lines.append("")
        for idx, row in mean_by_formation.iterrows():
            formation_name = formation_details[formation_details["FormationCode"] == idx]["FormationName"].values[0]
            lines.append(f"FORMATION: {formation_name}")
            lines.append(f"  Youngs_Modulus_GPa: {row['YM']:.2f}")
            lines.append(f"  Poissons_Ratio: {row['PRa']:.3f}")
            lines.append(f"  Bulk_Modulus_GPa: {row['K']:.2f}")
            lines.append(f"  UCS_MPa: {row['UCS']:.2f}")
            lines.append(f"  Cohesion_MPa: {row['Coh']:.2f}")
            lines.append(f"  Friction_Angle_deg: {row['FA']:.1f}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def create_facies_plots(las_file_path: str, display_depth_unit: str = "auto", curve_selections: str = "") -> str:
    """
    Generate three depth-track plot images: log curves + formation, mechanical properties
    vs depth, and mean mechanical properties by formation. Returns image URLs.

    Args:
        las_file_path: Absolute path to the LAS file
        display_depth_unit: "m", "ft", or "auto" to match the LAS file's native unit
        curve_selections: Optional JSON mapping curve type to chosen mnemonic (same as used in compute_mechanical_properties)
    """
    try:
        emit_progress("Generating facies plots...")
        las, formation_details, depth_unit = get_formation_and_tops(las_file_path)
        if formation_details.empty:
            return f"ERROR: No formation data found for well API: {las.well['API'].value}"
        normalized = _normalize_depth_unit(display_depth_unit) if display_depth_unit else None
        if normalized is not None:
            display_depth_unit = normalized
        elif display_depth_unit not in ("m", "ft"):
            display_depth_unit = depth_unit
        selections = None
        if curve_selections and curve_selections.strip():
            try:
                import json as _json
                selections = _json.loads(curve_selections.strip())
            except Exception:
                pass
        import json as _json
        MechProp, logData = Calculate_mechanical_Prop(las, formation_details, curve_selections=selections, las_file_path=las_file_path)
        MechPropMean = calculate_mechanical_properties_mean(MechProp)
        lines = []
        for label, data in [("LOG", logData.copy()), ("MECHPROP", MechProp.copy()), ("MEAN", MechPropMean.copy())]:
            try:
                plot_id = str(uuid.uuid4())
                plot_path = os.path.join(PLOTS_DIR, f"{plot_id}.png")
                data_path = os.path.join(PLOTS_DIR, f"{plot_id}.json")
                result = create_facies_plot(data, formation_details, output_path=plot_path, display_depth_unit=display_depth_unit)
                plot_bounds = result[1] if isinstance(result, tuple) else {}
                plot_data = get_facies_plot_data(data, formation_details, display_depth_unit=display_depth_unit)
                plot_data.update(plot_bounds)
                with open(data_path, "w", encoding="utf-8") as f:
                    _json.dump(plot_data, f, allow_nan=False)
                caption = {"LOG": "Log Curves and Formation", "MECHPROP": "Mechanical Properties vs Depth", "MEAN": "Mean Mechanical Properties by Formation"}.get(label, label)
                lines.append(f'FACIES_PLOT_{label}_URL (use for "{caption}"): {API_BASE_URL}/api/v1/files/plot/{plot_id}')
            except Exception as e:
                lines.append(f"FACIES_PLOT_{label}_ERROR: {e}")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def plot_all_curves(las_file_path: str, display_depth_unit: str = "ft") -> str:
    """
    Plot every curve in the LAS file grouped by category (GR & SP, Sonic, Density, etc.).
    Each category gets its own PNG with formation bands overlaid. Returns one URL per category.

    Args:
        las_file_path: Absolute path to the LAS file
        display_depth_unit: "ft" for feet or "m" for meters
    """
    import json as _json
    try:
        emit_progress("Plotting all curves by category...")
        try:
            _, formation_details, _ = get_formation_and_tops(las_file_path)
        except Exception:
            import pandas as _pd
            formation_details = _pd.DataFrame(columns=["FormationName", "MD_Top", "FormationCode", "MD_Bottom", "LithoCode"])

        normalized = _normalize_depth_unit(display_depth_unit) if display_depth_unit else None
        unit = normalized if normalized else ("ft" if "ft" in (display_depth_unit or "").lower() else "m")

        results = create_all_curves_plots_by_category(las_file_path, formation_details, PLOTS_DIR, display_depth_unit=unit)

        lines = []
        for output_path, plot_bounds, json_data, cat_label in results:
            plot_id = os.path.splitext(os.path.basename(output_path))[0]
            data_path = os.path.join(PLOTS_DIR, f"{plot_id}.json")
            json_data.update(plot_bounds)
            with open(data_path, "w", encoding="utf-8") as f:
                _json.dump(json_data, f, allow_nan=False)
            lines.append(f"ALL_CURVES_PLOT_URL ({cat_label}): {API_BASE_URL}/api/v1/files/plot/{plot_id}")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def compare_wells(las_file_paths_json: str, display_depth_unit: str = "m") -> str:
    """
    Compare 2+ LAS wells side by side. Computes mechanical properties for each well,
    builds a shared formations table, and generates overlaid curve plots per category.

    Args:
        las_file_paths_json: JSON array of absolute LAS file paths, e.g. '["/a.las", "/b.las"]'
        display_depth_unit: "m" for meters, "ft" for feet
    """
    import json as _json
    try:
        paths = _json.loads(las_file_paths_json)
    except Exception:
        return "ERROR: las_file_paths_json must be a valid JSON array of file paths."
    if not isinstance(paths, list) or len(paths) < 2:
        return "ERROR: Provide at least 2 LAS file paths for comparison."

    unit = _normalize_depth_unit(display_depth_unit) or "m"
    emit_progress(f"Comparing {len(paths)} wells...")

    well_results = []
    for i, path in enumerate(paths):
        emit_progress(f"Analyzing well {i + 1}/{len(paths)}...")
        try:
            las, formation_details, _ = get_formation_and_tops(path)
            try:
                well_name = str(las.well["WELL"].value or "").strip()
            except Exception:
                well_name = ""
            if not well_name:
                well_name = f"Well {i + 1}"
            if formation_details.empty:
                well_results.append({"name": well_name, "path": path, "mean": None, "formation_details": formation_details, "error": "No formation data"})
                continue
            MechProp, _ = Calculate_mechanical_Prop(las, formation_details, las_file_path=path)
            MechPropMean = calculate_mechanical_properties_mean(MechProp)
            well_results.append({"name": well_name, "path": path, "mean": MechPropMean.groupby("Formation Code").first(), "formation_details": formation_details, "error": None})
        except Exception as e:
            well_results.append({"name": f"Well {i + 1}", "path": path, "mean": None, "formation_details": None, "error": str(e)})

    lines = [f"WELL_{i + 1}_NAME: {w['name']}" for i, w in enumerate(well_results)]
    lines.append("")
    for w in well_results:
        if w["error"]:
            lines.append(f"WARNING: {w['name']} — {w['error']}")
    if any(w["error"] for w in well_results):
        lines.append("")

    valid_wells = [w for w in well_results if w["mean"] is not None]
    if len(valid_wells) >= 2:
        def _name_map(w):
            return {row["FormationName"].strip().lower(): row for _, row in w["formation_details"].iterrows()}

        shared_names = set(_name_map(valid_wells[0]).keys())
        for w in valid_wells[1:]:
            shared_names &= set(_name_map(w).keys())

        props = ["YM", "PRa", "K", "UCS", "Coh", "FA"]
        prop_labels = ["YM (GPa)", "PRa", "K (GPa)", "UCS (MPa)", "Coh (MPa)", "FA (deg)"]

        if shared_names:
            max_rows_chat = 8
            header_parts = ["Formation"] + [f"{w['name']} {lbl}" for w in valid_wells for lbl in prop_labels]

            def _row(name_lower):
                parts = [name_lower.title()]
                for w in valid_wells:
                    fd = w["formation_details"]
                    matching = fd[fd["FormationName"].str.strip().str.lower() == name_lower]
                    if matching.empty:
                        parts.extend(["—"] * len(props))
                        continue
                    fc = matching.iloc[0]["FormationCode"]
                    if fc in w["mean"].index:
                        mrow = w["mean"].loc[fc]
                        parts += [f"{mrow['YM']:.2f}", f"{mrow['PRa']:.3f}", f"{mrow['K']:.2f}", f"{mrow['UCS']:.2f}", f"{mrow['Coh']:.2f}", f"{mrow['FA']:.1f}"]
                    else:
                        parts.extend(["—"] * len(props))
                return parts

            sorted_shared = sorted(shared_names)
            table_id = str(uuid.uuid4())
            csv_path = os.path.join(PLOTS_DIR, f"comparison_{table_id}.csv")
            try:
                with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                    w_csv = csv.writer(cf)
                    w_csv.writerow(header_parts)
                    for name in sorted_shared:
                        w_csv.writerow(_row(name))
            except OSError:
                table_id = None

            lines.append("SHARED_FORMATIONS_TABLE")
            n_total = len(sorted_shared)
            if table_id:
                csv_url = f"{API_BASE_URL}/api/v1/files/comparison-table/{table_id}"
                if n_total > max_rows_chat:
                    lines.append(f"TABLE_NOTE: Chat shows first {max_rows_chat} of {n_total} shared formations. Full table CSV: {csv_url}")
                else:
                    lines.append(f"FULL_TABLE_CSV: {csv_url}")
            lines.append(" | ".join(header_parts))
            lines.append(" | ".join(["---"] * len(header_parts)))
            for name in sorted_shared[:max_rows_chat]:
                lines.append(" | ".join(_row(name)))
            lines.append("")

        for w in valid_wells:
            unique = set(_name_map(w).keys()) - shared_names
            if unique:
                lines.append(f"UNIQUE_FORMATIONS_{w['name'].upper().replace(' ', '_')}")
                for name in sorted(unique)[:12]:
                    fd = w["formation_details"]
                    matching = fd[fd["FormationName"].str.strip().str.lower() == name]
                    if not matching.empty:
                        fc = matching.iloc[0]["FormationCode"]
                        if fc in w["mean"].index:
                            mrow = w["mean"].loc[fc]
                            lines.append(f"  {name.title()}: YM={mrow['YM']:.2f} GPa, PRa={mrow['PRa']:.3f}, UCS={mrow['UCS']:.2f} MPa")
                lines.append("")

    emit_progress("Generating comparison plots...")
    try:
        plot_results = create_well_comparison_plots(paths, [w.get("formation_details") for w in well_results], PLOTS_DIR, display_depth_unit=unit)
        for out_path, cat_label in plot_results:
            plot_id = os.path.splitext(os.path.basename(out_path))[0]
            lines.append(f"COMPARISON_PLOT_URL ({cat_label}): {API_BASE_URL}/api/v1/files/plot/{plot_id}")
    except Exception as e:
        lines.append(f"COMPARISON_PLOTS_ERROR: {e}")

    return "\n".join(lines)


@tool
def compute_stress_profile(
    las_file_path: str,
    display_depth_unit: str = "auto",
    curve_selections: str = "",
    rhow: float = 1.0,
    biot: float = _DEFAULT_BIOT,
    rho_overburden: float = _DEFAULT_RHO_OVERBURDEN,
    eps_h: float = 0.0,
    eps_H: float = 0.0,
    pp_method: str = "hydrostatic",
    kb_m: float = 0.0,
    shmin_calibration: str = "",
    strain_ratio: float = 1.0,
    friction_coeff: float = _DEFAULT_MU_FRICTION,
    measurements_file: str = "",
    measurement_depth_unit: str = "auto",
    measurement_units: str = "",
    calibrate_with_measurements: bool = False,
) -> str:
    """
    Compute and plot the in-situ stress profile for a well: vertical stress (Sv, integrated
    from surface), pore pressure (PP), effective stresses, and min/max horizontal stresses
    (SigHmax, Sighmin) from the poroelastic horizontal-strain model, capped by
    frictional-faulting limits. Returns a stress table per formation and a plot URL.

    Args:
        las_file_path:      Absolute path to the LAS file.
        display_depth_unit: "m", "ft", or "auto" to match the LAS native unit.
        curve_selections:   Optional JSON mapping curve type to chosen mnemonic
                            (same format as compute_mechanical_properties).
        rhow:               Formation water density in g/cc (default 1.0 fresh water;
                            use ~1.05-1.15 for saline formations).
        biot:               Biot coefficient (default 1.0).
        rho_overburden:     Density in g/cc used only above the first RHOB sample (default 2.1).
        eps_h, eps_H:       Min/max horizontal tectonic strain (default 0 = none, so SigHmax = Sighmin).
                            Only set when the user provides values; prefer shmin_calibration.
        pp_method:          Pore pressure used for the stresses: "hydrostatic" (default), "eaton_sonic",
                            "eaton_res", "bowers", "porosity", or "best_fit" (the method with the lowest
                            RMSE against measured pore pressures in measurements_file). All five are always
                            computed and compared; a log-based method falls back to hydrostatic if its
                            shale trend is unusable. Only switch from hydrostatic if the user asks.
        kb_m:               Kelly-bushing height above ground in meters (default 0).
        shmin_calibration:  Optional JSON list of measured stresses (DFIT/minifrac/LOT) to calibrate
                            tectonic strains, e.g. '[{"depth_m": 700, "shmin_mpa": 11.6}]'. Each entry
                            takes depth_m or depth_ft, shmin_mpa or shmin_kpa_m, and optional shmax_mpa.
        strain_ratio:       eps_H/eps_h assumed when only Shmin is measured (default 1.0).
        friction_coeff:     Fault friction coefficient for stress limits (default 0.6).
        measurements_file:  Optional path to an uploaded .csv/.txt/.xlsx file of measured pore pressure
                            and/or stresses (DST, RFT/MDT, DFIT, minifrac, LOT) vs depth. Every measurement is
                            compared with every model at its depth (bias, MAE, RMSE), plotted on the profile,
                            and written to a downloadable table.
        measurement_depth_unit: "m", "ft" or "auto" (from the header, else matched to the LAS depth range).
        measurement_units:  Optional JSON overriding value units per type or column,
                            e.g. '{"PP": "psi", "Shmin": "kPa/m"}'. Use when load_stress_measurements
                            reports an inferred unit the user says is wrong.
        calibrate_with_measurements: If true, measured Shmin points also calibrate the tectonic strains
                            (the Shmin check then becomes in-sample). Default false = independent validation.
    """
    import json as _json
    try:
        meas_df, meas_info = None, None
        if measurements_file and measurements_file.strip():
            try:
                units_ov = _json.loads(measurement_units) if measurement_units and measurement_units.strip() else None
            except Exception:
                return 'ERROR: measurement_units must be JSON, e.g. {"PP": "psi", "Shmin": "kPa/m"}'
            try:
                meas_df, meas_info = load_measurements(
                    measurements_file.strip(), depth_unit=measurement_depth_unit, kb_m=kb_m,
                    units_override=units_ov, las_depth_range_m=_las_depth_range_m(las_file_path),
                )
            except Exception as e:
                return f"ERROR reading measurements file: {e}"

        cal_points = None
        if shmin_calibration and shmin_calibration.strip():
            try:
                raw_pts = _json.loads(shmin_calibration.strip())
                if isinstance(raw_pts, dict):
                    raw_pts = [raw_pts]
                cal_points = []
                for p in raw_pts:
                    if "depth_m" in p:
                        dm = float(p["depth_m"])
                    else:
                        dm = float(p["depth_ft"]) * FT_TO_M
                    if "shmin_mpa" in p:
                        smin = float(p["shmin_mpa"])
                    else:
                        smin = float(p["shmin_kpa_m"]) * (dm - kb_m) / 1000.0
                    cal_points.append([dm - kb_m, smin, float(p["shmax_mpa"]) if p.get("shmax_mpa") is not None else None])
            except Exception:
                return ('ERROR: shmin_calibration must be a JSON list like '
                        '[{"depth_m": 700, "shmin_mpa": 11.6}] (depth_m|depth_ft, shmin_mpa|shmin_kpa_m, optional shmax_mpa).')

        emit_progress("Computing stress profile...")
        las, formation_details, depth_unit = get_formation_and_tops(las_file_path)
        if formation_details.empty:
            return f"ERROR: No formation data found for well API: {las.well['API'].value}"

        normalized = _normalize_depth_unit(display_depth_unit) if display_depth_unit else None
        unit = normalized if normalized else (depth_unit if display_depth_unit in ("auto", None, "") else "m")

        selections = None
        if curve_selections and curve_selections.strip():
            try:
                selections = _json.loads(curve_selections.strip())
            except Exception:
                return 'ERROR: curve_selections must be valid JSON, e.g. {"DT": "DTCO"}'

        MechProp, logData = Calculate_mechanical_Prop(
            las, formation_details, curve_selections=selections, las_file_path=las_file_path
        )

        if "RHOB" not in logData.columns or logData["RHOB"].isna().all():
            return "ERROR: RHOB (bulk density) curve is required for vertical stress but was not found or is empty."

        calibration_kinds: Tuple[str, ...] = ()
        if calibrate_with_measurements and meas_df is not None:
            shm = meas_df[meas_df["kind"] == "Shmin"]
            if shm.empty:
                return "ERROR: calibrate_with_measurements is set but the measurements file has no Shmin values."
            shx = meas_df[meas_df["kind"] == "SHmax"]
            extra = []
            for _, r in shm.iterrows():
                near = shx[(shx["depth_m"] - r["depth_m"]).abs() <= 1.0]
                extra.append([r["depth_m"] - kb_m, r["value_mpa"],
                              float(near["value_mpa"].iloc[0]) if not near.empty else None])
            cal_points = (cal_points or []) + extra
            calibration_kinds = ("Shmin",) + (("SHmax",) if any(p[2] is not None for p in extra) else ())

        emit_progress("Integrating stress equations...")
        requested_pp = pp_method
        best_note = None
        if pp_method == "best_fit":
            if meas_df is None or not (meas_df["kind"] == "PP").any():
                return "ERROR: pp_method='best_fit' needs a measurements_file with pore-pressure values."
            pp_method = "hydrostatic"

        def _run(method):
            return compute_stress_profile_data(
                MechProp, logData, las=las, curve_selections=selections,
                rhow=rhow, biot=biot, rho_overburden=rho_overburden, kb_m=kb_m,
                pp_method=method, eps_h=eps_h, eps_H=eps_H,
                shmin_calibration=cal_points, strain_ratio=strain_ratio, mu=friction_coeff,
            )

        stress_df = _run(pp_method)
        val_points = val_stats = None
        if meas_df is not None:
            emit_progress("Validating against measured data...")
            val_points, val_stats = validate_measurements(stress_df, meas_df, calibration_kinds)
            if requested_pp == "best_fit":
                best = best_pp_method(val_stats)
                if best and best != pp_method:
                    stress_df = _run(best)
                    val_points, val_stats = validate_measurements(stress_df, meas_df, calibration_kinds)
                best_note = f"pp_method best_fit selected '{best}' (lowest RMSE vs measured pore pressure)"
        info = stress_df.attrs.get("stress_info", {})
        if best_note:
            info["pp_method_requested"] = "best_fit"
            info.setdefault("notes", []).insert(0, best_note)

        # Per-formation mean stress summary
        stress_cols = ["Sv", "PP", "Sighmin", "SigHmax", "Sighmin_eff", "SigHmax_eff"]
        col_labels  = ["Sv (MPa)", "PP (MPa)", "Sighmin (MPa)", "SigHmax (MPa)",
                       "Sighmin_eff (MPa)", "SigHmax_eff (MPa)"]
        lines = [
            "STRESS_PROFILE_ANALYSIS",
            "status: complete",
            "ASSUMPTIONS (state these to the user):",
            f"  Pore pressure: {info.get('pp_method_used')} (requested {info.get('pp_method_requested')}), "
            f"water density {rhow:g} g/cc",
            f"  Biot coefficient: {biot:g}",
            f"  Sv integrated from surface over the whole LAS; {rho_overburden:g} g/cc assumed above the first "
            f"density sample ({info.get('unlogged_top_m', float('nan')):.0f} m); KB height {kb_m:g} m",
            "  Well treated as vertical (MD = TVD)",
            f"  Dynamic-to-static: PR x {_DYN_TO_STATIC_PR}, YM / {_DYN_TO_STATIC_YM}",
            f"  Tectonic strains: eps_h={info.get('eps_h', 0):.2e}, eps_H={info.get('eps_H', 0):.2e} "
            f"({info.get('strain_source')})"
            + (", so SigHmax = Sighmin" if not info.get('eps_h') and not info.get('eps_H') else ""),
            f"  Frictional limits (mu={friction_coeff:g}): Sighmin raised on {info.get('n_shmin_raised_to_NF_limit', 0)} "
            f"samples, SigHmax capped on {info.get('n_shmax_capped_at_limit', 0)} samples",
            f"  Median Sv gradient: {info.get('sv_gradient_kpa_m', float('nan')):.1f} kPa/m",
            ("  Strains calibrated with measured Shmin from the measurements file"
             if calibration_kinds else
             "  Not calibrated against measured pressures/closure stresses unless stated above."),
        ]
        for note in info.get("notes", []):
            lines.append(f"  NOTE: {note}")
        lines.append("")
        lines.append("PORE_PRESSURE_METHODS (fits on shale points; log methods detect overpressure only; "
                     "WCSB Cretaceous is often UNDER-pressured, calibrate with DST/RFT):")
        for name in PP_METHODS:
            lines.append(f"  {name}: {info.get('pp_methods', {}).get(name, 'n/a')}")
        lines.append("STRESS_METHODS: main = poroelastic (B) with frictional limits (D); "
                     "comparison = uniaxial (A), original Sv-derived strains (C, not a published method)")
        lines.append("")

        for _, frow in formation_details.iterrows():
            mask = (
                (stress_df["DEPT"] >= frow["MD_Top"]) &
                (stress_df["DEPT"] <= frow["MD_Bottom"])
            )
            sub = stress_df[mask]
            if sub.empty:
                continue
            lines.append(f"FORMATION: {frow['FormationName']}")
            for col, lbl in zip(stress_cols, col_labels):
                if col in sub.columns:
                    lines.append(f"  {lbl}: {sub[col].mean():.2f}")
            z_sub = (sub["DEPT"] - kb_m).clip(lower=1e-6)
            grads = {k: float(np.nanmean(sub[k] / z_sub) * 1000) for k in ("Sv", "PP", "Sighmin")}
            lines.append(
                f"  Gradients (kPa/m): Sv {grads['Sv']:.1f}, PP {grads['PP']:.1f}, Sighmin {grads['Sighmin']:.1f}"
            )
            pp_cmp = [f"{n} {sub[f'PP_{n}'].mean():.2f}" for n in PP_METHODS
                      if f"PP_{n}" in sub.columns and sub[f"PP_{n}"].notna().any()]
            lines.append("  PP by method (MPa): " + ", ".join(pp_cmp))
            lines.append(
                f"  Sighmin by method (MPa): uniaxial {sub['Shmin_uniaxial'].mean():.2f}, "
                f"poroelastic {sub['Sighmin'].mean():.2f}, original-strain {sub['Shmin_orig'].mean():.2f}; "
                f"NF lower limit {sub['Shmin_lowerNF'].mean():.2f}"
            )
            regimes = sub["Regime"].dropna()
            if not regimes.empty:
                counts = regimes.value_counts(normalize=True)
                lines.append(f"  Stress regime: {counts.index[0]} ({counts.iloc[0] * 100:.0f}% of samples)")
            lines.append("")

        if meas_df is not None:
            lines.extend(describe_measurements(meas_df, meas_info))
            lines.extend(describe_validation(val_points, val_stats, calibration_kinds))
            table_id = str(uuid.uuid4())
            out_pts = val_points.copy()
            out_pts.insert(1, "depth_ft", out_pts["depth_m"] * M_TO_FT)
            out_pts.round(4).to_csv(os.path.join(PLOTS_DIR, f"comparison_{table_id}.csv"), index=False)
            lines.append(f"VALIDATION_TABLE_URL: {API_BASE_URL}/api/v1/files/comparison-table/{table_id}")
            lines.append("")

        # Generate plot + hover JSON
        emit_progress("Generating stress plot...")
        plot_id   = str(uuid.uuid4())
        plot_path = os.path.join(PLOTS_DIR, f"{plot_id}.png")
        data_path = os.path.join(PLOTS_DIR, f"{plot_id}.json")
        _, plot_bounds = create_stress_plot(stress_df, plot_path, display_depth_unit=unit, measurements=meas_df)
        hover_data = get_stress_plot_data(stress_df, display_depth_unit=unit)
        hover_data.update(plot_bounds)
        with open(data_path, "w", encoding="utf-8") as f:
            _json.dump(hover_data, f, allow_nan=False)
        lines.append(f"STRESS_PLOT_URL: {API_BASE_URL}/api/v1/files/plot/{plot_id}")

        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {str(e)}"


def _las_depth_range_m(las_file_path: str) -> Optional[Tuple[float, float]]:
    """Depth range of a LAS file in meters, or None if no path."""
    if not las_file_path or not las_file_path.strip():
        return None
    las_tmp = _get_or_read_las(las_file_path)
    d_las = np.asarray(las_tmp.index, dtype=float)
    f = FT_TO_M if _detect_depth_unit(las_tmp) == "ft" else 1.0
    return float(np.nanmin(d_las) * f), float(np.nanmax(d_las) * f)


@tool
def load_stress_measurements(
    file_path: str,
    las_file_path: str = "",
    depth_unit: str = "auto",
    kb_m: float = 0.0,
    measurement_units: str = "",
) -> str:
    """
    Read an uploaded table of measured pore pressure and/or stresses (DST, RFT/MDT, DFIT, minifrac,
    LOT/XLOT closure, SHmax, Sv) vs depth from .csv, .txt or .xlsx, and report what was recognised:
    columns, depth unit, value units (from the file or inferred), point counts and warnings.
    Call this first when the user uploads measurement data, show the summary, and confirm any
    "inferred" unit with the user before running compute_stress_profile with measurements_file.

    Args:
        file_path:         Absolute path to the measurement file.
        las_file_path:     Optional LAS path; used to infer the depth unit when the header has none.
        depth_unit:        "m", "ft" or "auto".
        kb_m:              Kelly-bushing height (m), used to convert gradients to pressure.
        measurement_units: Optional JSON unit override per type or column, e.g. '{"PP": "psi"}'.
    """
    import json as _json
    try:
        units_ov = _json.loads(measurement_units) if measurement_units and measurement_units.strip() else None
        rng = _las_depth_range_m(las_file_path)
        df, info = load_measurements(file_path, depth_unit=depth_unit, kb_m=kb_m,
                                     units_override=units_ov, las_depth_range_m=rng)
        lines = describe_measurements(df, info)
        lines.append("  First rows (depth m | type | test | value raw unit -> MPa | kPa/m):")
        for _, r in df.head(15).iterrows():
            lines.append(f"    {r['depth_m']:.1f} | {r['kind']} | {r['test']} | {r['value_raw']:g} {r['unit']} "
                         f"-> {r['value_mpa']:.2f} | {r['grad_kpa_m']:.1f}")
        if rng is not None:
            outside = ~df["depth_m"].between(rng[0] - 1, rng[1] + 1)
            if outside.any():
                lines.append(f"  WARNING: {int(outside.sum())} point(s) lie outside the LAS depth range "
                             f"{rng[0]:.0f}-{rng[1]:.0f} m; check the depth unit.")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR reading measurements file: {e}"


@tool
def analyze_plot(plot_id: str) -> str:
    """
    Look at a generated plot image and provide a petroleum engineering interpretation.
    Use when the user asks to explain, interpret, or understand a specific plot.
    The plot_id is the UUID at the end of any plot URL (e.g. from '.../plot/abc-123', use 'abc-123').

    Args:
        plot_id: The UUID identifier of the plot to analyze
    """
    image_path = os.path.join(PLOTS_DIR, f"{plot_id}.png")
    if not os.path.exists(image_path):
        return f"ERROR: Plot '{plot_id}' not found."

    emit_progress("Analyzing plot...")
    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a petroleum engineer analyzing a well log plot. "
                            "Look at this plot carefully and provide a clear, natural interpretation. "
                            "Focus on: what the curves or data show, any notable patterns or anomalies, "
                            "what it means geologically or from a drilling/completion engineering perspective, "
                            "and any intervals of interest. Be specific about depths or formations if visible. "
                            "Speak naturally as if explaining to a colleague."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
                ],
            }],
            max_tokens=1024,
        )
        return response.choices[0].message.content or "No interpretation returned."
    except Exception as e:
        return f"ERROR analyzing plot: {e}"


MEM_TOOLS = [
    get_well_info,
    get_curves_info,
    list_formations,
    detect_curve_duplicates_tool,
    compute_mechanical_properties,
    create_facies_plots,
    plot_all_curves,
    compare_wells,
    compute_stress_profile,
    load_stress_measurements,
    analyze_plot,
]

