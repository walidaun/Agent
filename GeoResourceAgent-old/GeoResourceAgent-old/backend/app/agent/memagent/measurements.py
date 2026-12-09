"""
Measured pore pressure / stress data (DST, RFT/MDT, DFIT, minifrac, LOT, ...) for validating
the log-derived stress model.

Accepted files: .csv, .txt/.tsv/.dat (comma, tab, semicolon or whitespace delimited), .xlsx/.xls.
Two layouts are understood:

  Wide:  one depth column + one column per measurement type
         Depth (m) | Pore pressure (MPa) | Shmin (kPa/m)
  Long:  depth + type + value (+ optional unit) columns
         depth_ft | test | value | unit
         2292     | DFIT | 16.6  | kPa/m

Units are read from the header ("Pp (psi)", "shmin_kpa_m"), from a units row under the header,
from a unit column (long layout) or from an explicit override. When none is given the unit is
inferred from the implied gradient and reported as "inferred" so the user can confirm it.

All values are converted to total stress / pressure in MPa at the measured depth.
Depths are kept as MD in meters (the stress model treats the well as vertical, MD = TVD).
"""
from __future__ import annotations

import csv
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FT_TO_M = 0.3048
_G = 9.80665

# kind -> keywords (matched against a normalised header / type label)
KINDS = ("PP", "Shmin", "SHmax", "Sv")
_KIND_PATTERNS: List[Tuple[str, str, Optional[str]]] = [
    # (kind, regex, test label or None to use the matched text)
    ("SHmax", r"shmax|sigmahmax|sighmax|maxhoriz|maximumhoriz|smax", "SHmax"),
    ("Shmin", r"shmin|sigmahmin|sighmin|minhoriz|minimumhoriz|closure|fcp|isip|dfit|minifrac|"
              r"microfrac|xlot|extendedleakoff|\blot\b|leakoff|fracgrad|fracturegrad|smin|\bfg\b|\bshm\b", None),
    ("Sv", r"^sv|overburden|verticalstress|sigmav|lithostatic", "Sv"),
    ("PP", r"^pp|porepress|porep|formationpress|reservoirpress|\bdst\b|\brft\b|\bmdt\b|\bxpt\b|"
           r"\bfpt\b|wireline|^pres$|^pressure|^bhp|staticpress|^pore", None),
]
_TEST_LABELS = [
    ("DFIT", r"dfit"), ("minifrac", r"minifrac|microfrac"), ("XLOT", r"xlot|extendedleakoff"),
    ("LOT", r"\blot\b|leakoff"), ("ISIP", r"isip"), ("closure", r"closure|fcp"),
    ("DST", r"\bdst\b"), ("RFT", r"\brft\b"), ("MDT", r"\bmdt\b"), ("XPT", r"\bxpt\b"),
]

_DEPTH_PAT = re.compile(r"depth|dept|^md|^tvd|tvd|^z$|^z_|mid|^top$|^bottom$|^d$")
_EXCLUDE_PAT = re.compile(r"grad|unit|comment|note|remark|date|time|well|uwi|api|quality|flag|id$|^id")

# unit -> (kind of unit, factor). "abs": MPa = v*factor. "grad": MPa = v*factor*z_m (factor in MPa/m)
_UNITS: Dict[str, Tuple[str, float]] = {
    "mpa": ("abs", 1.0),
    "kpa": ("abs", 1e-3),
    "pa": ("abs", 1e-6),
    "psi": ("abs", 0.006894757),
    "psia": ("abs", 0.006894757),
    "psig": ("abs", 0.006894757),   # gauge ~ absolute at reservoir depth for this purpose
    "bar": ("abs", 0.1),
    "atm": ("abs", 0.101325),
    "kpa/m": ("grad", 1e-3),
    "mpa/km": ("grad", 1e-3),
    "mpa/m": ("grad", 1.0),
    "psi/ft": ("grad", 0.006894757 / FT_TO_M),
    "ppg": ("grad", 0.051948 * 0.006894757 / FT_TO_M),   # lb/gal EMW
    "sg": ("grad", _G * 1e-3),                            # g/cc EMW
}
_UNIT_ALIASES = [
    # order matters: gradients before absolutes
    (r"kpa\s*/\s*m|kpa_m$|kpam|kpa per m", "kpa/m"),
    (r"mpa\s*/\s*km|mpa_km", "mpa/km"),
    (r"mpa\s*/\s*m\b|mpa_m$", "mpa/m"),
    (r"psi\s*/\s*ft|psi_ft|psift|psi per ft", "psi/ft"),
    (r"ppg|lb\s*/\s*gal|lbm\s*/\s*gal|\bemw\b", "ppg"),
    (r"g\s*/\s*cc|g\s*/\s*cm3|gcc|\bsg\b", "sg"),
    (r"\bmpa\b|mpa", "mpa"),
    (r"\bkpa\b|kpa", "kpa"),
    (r"psia", "psia"), (r"psig", "psig"), (r"\bpsi\b|psi", "psi"),
    (r"\bbar\b|bara|barg", "bar"),
    (r"\batm\b", "atm"),
]
# plausible gradient window (kPa/m) per kind, used to infer missing units
_GRAD_WINDOW = {"PP": (3.0, 25.0), "Shmin": (8.0, 35.0), "SHmax": (8.0, 60.0), "Sv": (15.0, 30.0)}
_GRAD_TARGET = {"PP": 10.0, "Shmin": 17.0, "SHmax": 25.0, "Sv": 23.0}


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _key(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", _norm(s))


def parse_unit(text: Any) -> Optional[str]:
    """Map a free-text unit/header to a key of _UNITS, or None."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    t = _norm(text)
    for pat, u in _UNIT_ALIASES:
        if re.search(pat, t):
            return u
    return None


def _depth_unit_from_text(text: str) -> Optional[str]:
    t = _norm(text)
    if re.search(r"\bft\b|feet|foot|\(f\)|_ft|ft\)|\bf\b", t):
        return "ft"
    if re.search(r"\bm\b|meter|metre|\(m\)|_m\b|_m$|m\)", t):
        return "m"
    return None


def classify(label: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return (kind, test label) for a header or type cell, e.g. 'DFIT closure' -> ('Shmin', 'DFIT')."""
    raw = _norm(label)
    k = _key(label)
    spaced = re.sub(r"[^a-z0-9]+", " ", raw).strip()
    test = None
    for name, pat in _TEST_LABELS:
        if re.search(pat, spaced) or re.search(pat, k):
            test = name
            break
    for kind, pat, default_test in _KIND_PATTERNS:
        if re.search(pat, k) or re.search(pat, spaced):
            return kind, test or default_test or kind
    return None, None


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------

def _read_raw(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    """Read the file with no header interpretation (all cells as strings)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(path, sheet_name=sheet if sheet else None, header=None, dtype=object)
        if isinstance(sheets, dict):
            # first sheet with at least 2 non-empty rows
            for _, df in sheets.items():
                if df.dropna(how="all").shape[0] >= 2:
                    return df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
            raise ValueError("No sheet with data found in the workbook.")
        return sheets.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)

    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "//", "~"))]
    if not lines:
        raise ValueError("File is empty.")
    sample = "\n".join(lines[:50])
    delim = None
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delim = None
    if delim is None or all(ln.count(delim) == 0 for ln in lines[:10]):
        rows = [re.split(r"\s{2,}|\t", ln.strip()) if re.search(r"\s{2,}|\t", ln) else ln.split()
                for ln in lines]
    else:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
    width = max(len(r) for r in rows)
    rows = [[c.strip() for c in r] + [""] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows, dtype=object).replace("", np.nan)
    return df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)


def _is_num(v: Any) -> bool:
    try:
        return np.isfinite(float(str(v).replace(",", "")))
    except (TypeError, ValueError):
        return False


def _split_header(raw: pd.DataFrame) -> Tuple[List[str], List[Optional[str]], pd.DataFrame]:
    """Find the header row (and an optional units row below it). Returns header, units, data."""
    hdr_idx = None
    for i in range(min(len(raw), 30)):
        row = raw.iloc[i]
        cells = [c for c in row if pd.notna(c)]
        if not cells:
            continue
        n_text = sum(not _is_num(c) for c in cells)
        if n_text >= max(1, len(cells) // 2) and any(_DEPTH_PAT.search(_key(c)) for c in cells if not _is_num(c)):
            hdr_idx = i
            break
    if hdr_idx is None:
        raise ValueError("Could not find a header row with a depth column (e.g. 'Depth (m)', 'MD_ft', 'TVD').")
    header = [str(c).strip() if pd.notna(c) else f"col{j}" for j, c in enumerate(raw.iloc[hdr_idx])]
    units: List[Optional[str]] = [None] * len(header)
    start = hdr_idx + 1
    if start < len(raw):
        nxt = raw.iloc[start]
        cells = [c for c in nxt if pd.notna(c)]
        if cells and all(not _is_num(c) for c in cells) and \
                sum(parse_unit(c) is not None or _depth_unit_from_text(str(c)) is not None for c in cells) >= 1:
            units = [str(c) if pd.notna(c) else None for c in nxt]
            start += 1
    data = raw.iloc[start:].reset_index(drop=True)
    data.columns = range(len(header))
    return header, units, data


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def _pick_depth_col(header: List[str]) -> int:
    scored = []
    for j, h in enumerate(header):
        k = _key(h)
        if not _DEPTH_PAT.search(k) or _EXCLUDE_PAT.search(k):
            continue
        # TVD preferred (vertical-well model); then mid/depth/MD; tops/bottoms last
        score = 3 if "tvd" in k else 2 if ("mid" in k or "depth" in k or "dept" in k or k.startswith("md")) else 1
        scored.append((score, -j, j))
    if not scored:
        raise ValueError("No depth column found.")
    return max(scored)[2]


def _infer_unit(values: np.ndarray, z_m: np.ndarray, kind: str) -> Tuple[Optional[str], str]:
    """Choose the unit whose implied gradient best fits the measurement kind."""
    lo, hi = _GRAD_WINDOW[kind]
    target = _GRAD_TARGET[kind]
    best = None
    ok = np.isfinite(values) & np.isfinite(z_m) & (z_m > 1)
    if not ok.any():
        return None, "no valid depth/value pairs"
    for u in ("mpa", "kpa", "psi", "kpa/m", "psi/ft", "ppg", "sg", "bar"):
        typ, fac = _UNITS[u]
        mpa = values[ok] * fac * (z_m[ok] if typ == "grad" else 1.0)
        grad = np.median(mpa / z_m[ok] * 1000.0)
        if lo <= grad <= hi:
            err = abs(np.log(grad / target))
            if best is None or err < best[0]:
                best = (err, u, grad)
    if best is None:
        return None, "implied gradient outside plausible range for every unit"
    return best[1], f"inferred ({best[2]:.1f} kPa/m implied)"


def load_measurements(
    path: str,
    depth_unit: str = "auto",
    kb_m: float = 0.0,
    units_override: Optional[Dict[str, str]] = None,
    las_depth_range_m: Optional[Tuple[float, float]] = None,
    sheet: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Parse a measurement file into a tidy table.

    Returns (df, info):
      df   columns: depth_m (MD, m), z_m (below ground), kind (PP|Shmin|SHmax|Sv), test, value_mpa,
                   grad_kpa_m, value_raw, unit, unit_source, source_column, row
      info dict:   layout, depth column/unit (+ how decided), per-column units, skipped rows, warnings
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Measurement file not found: {path}")
    units_override = {k.lower(): v for k, v in (units_override or {}).items()}
    raw = _read_raw(path, sheet)
    header, unit_row, data = _split_header(raw)
    warnings: List[str] = []

    dcol = _pick_depth_col(header)
    depth_vals = _to_float(data[dcol])

    # ---- depth unit ----
    du = (depth_unit or "auto").lower()
    du = {"feet": "ft", "f": "ft", "foot": "ft", "meters": "m", "metres": "m", "meter": "m"}.get(du, du)
    depth_unit_src = "user"
    if du not in ("m", "ft"):
        du = _depth_unit_from_text(header[dcol]) or (_depth_unit_from_text(unit_row[dcol]) if unit_row[dcol] else None)
        depth_unit_src = "header"
        if du is None and las_depth_range_m is not None:
            lo, hi = las_depth_range_m
            d = depth_vals.dropna()
            in_m = d.between(lo - 50, hi + 50).mean() if len(d) else 0
            in_ft = (d * FT_TO_M).between(lo - 50, hi + 50).mean() if len(d) else 0
            du = "ft" if in_ft > in_m else "m"
            depth_unit_src = f"inferred from LAS depth range ({in_m:.0%} fit as m, {in_ft:.0%} as ft)"
        if du is None:
            du = "m"
            depth_unit_src = "assumed (no unit in header)"
            warnings.append("Depth unit not stated; assumed meters. Pass depth_unit if this is wrong.")
    depth_m = depth_vals * (FT_TO_M if du == "ft" else 1.0)
    z_m = (depth_m - kb_m).clip(lower=0.0)

    # ---- layout ----
    keys = [_key(h) for h in header]
    value_col = next((j for j, k in enumerate(keys) if k in ("value", "val", "measurement", "measured",
                                                              "result", "pressure", "stress", "magnitude")
                      and j != dcol), None)
    type_col = next((j for j, k in enumerate(keys) if k in ("type", "test", "testtype", "kind", "parameter",
                                                             "measurementtype", "quantity", "data", "method")
                     and j != dcol), None)
    unit_col = next((j for j, k in enumerate(keys) if k in ("unit", "units", "uom")), None)
    test_col = next((j for j, k in enumerate(keys) if k in ("test", "testtype", "source", "method")
                     and j not in (type_col,)), None)

    records: List[Dict[str, Any]] = []
    col_units: Dict[str, str] = {}
    skipped = 0

    def _resolve_unit(kind: str, col_name: str, explicit: Optional[str], vals: np.ndarray, zz: np.ndarray):
        ov = units_override.get(kind.lower()) or units_override.get(col_name.lower())
        if ov:
            u = parse_unit(ov)
            if u is None:
                raise ValueError(f"Unknown unit override '{ov}' for {col_name}.")
            return u, "user"
        if explicit:
            return explicit, "file"
        u, how = _infer_unit(vals, zz, kind)
        return u, how

    if value_col is not None and type_col is not None:
        layout = "long"
        vals = _to_float(data[value_col])
        kinds_tests = [classify(t) if pd.notna(t) else (None, None) for t in data[type_col]]
        unit_cells = data[unit_col] if unit_col is not None else pd.Series([None] * len(data))
        hdr_unit = parse_unit(header[value_col]) or parse_unit(unit_row[value_col])
        # resolve units per kind for rows without a unit cell
        per_kind_unit: Dict[str, Tuple[Optional[str], str]] = {}
        for kind in KINDS:
            idx = [i for i, (k, _) in enumerate(kinds_tests) if k == kind and parse_unit(unit_cells.iloc[i]) is None]
            if idx:
                per_kind_unit[kind] = _resolve_unit(kind, kind, hdr_unit, vals.values[idx], z_m.values[idx])
        for i in range(len(data)):
            kind, test = kinds_tests[i]
            v, d = vals.iloc[i], depth_m.iloc[i]
            if kind is None or not np.isfinite(v) or not np.isfinite(d):
                if pd.notna(data.iat[i, value_col]) or pd.notna(data.iat[i, type_col]):
                    skipped += 1
                continue
            cell_u = parse_unit(unit_cells.iloc[i])
            ov = units_override.get(kind.lower())
            if ov:
                u, src = parse_unit(ov), "user"
            elif cell_u:
                u, src = cell_u, "file"
            else:
                u, src = per_kind_unit.get(kind, (None, "unknown"))
            if test_col is not None and test_col != type_col and pd.notna(data.iat[i, test_col]):
                test = str(data.iat[i, test_col])
            records.append(dict(row=i, depth_m=d, z_m=z_m.iloc[i], kind=kind, test=test, value_raw=v,
                                unit=u, unit_source=src, source_column=header[value_col]))
            prev = col_units.get(kind)
            entry = f"{u} ({src})"
            col_units[kind] = entry if not prev or entry in prev.split(", ") else f"{prev}, {entry}"
    else:
        layout = "wide"
        found = False
        for j, h in enumerate(header):
            if j == dcol or _EXCLUDE_PAT.search(_key(h)) and not classify(h)[0]:
                continue
            kind, test = classify(h)
            if kind is None:
                continue
            vals = _to_float(data[j])
            if vals.notna().sum() == 0:
                continue
            found = True
            explicit = parse_unit(h) or parse_unit(unit_row[j])
            # header gradient words without an explicit unit ("Shmin gradient") -> kPa/m only if user says
            u, src = _resolve_unit(kind, h, explicit, vals.values, z_m.values)
            col_units[h] = f"{u} ({src})"
            label_col = test_col if test_col is not None else type_col
            row_test = data[label_col] if label_col is not None else None
            for i in range(len(data)):
                v, d = vals.iloc[i], depth_m.iloc[i]
                if not np.isfinite(v) or not np.isfinite(d):
                    if pd.notna(data.iat[i, j]):
                        skipped += 1
                    continue
                t = str(row_test.iloc[i]) if row_test is not None and pd.notna(row_test.iloc[i]) else test
                records.append(dict(row=i, depth_m=d, z_m=z_m.iloc[i], kind=kind, test=t, value_raw=v,
                                    unit=u, unit_source=src, source_column=h))
        if not found:
            raise ValueError(
                "No pore-pressure or stress columns recognised. Name columns like 'Pp (MPa)', "
                "'Shmin (kPa/m)', 'SHmax', 'Sv', or use a long table with depth, type and value columns. "
                f"Columns found: {header}"
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No valid measurement rows (need numeric depth and value).")

    bad_unit = df["unit"].isna()
    if bad_unit.any():
        cols = sorted(df.loc[bad_unit, "source_column"].unique())
        warnings.append(f"Could not determine units for {cols}; those rows are ignored. "
                        "Pass measurement_units, e.g. '{\"PP\": \"psi\"}'.")
        df = df[~bad_unit]
    typ = df["unit"].map(lambda u: _UNITS[u][0])
    fac = df["unit"].map(lambda u: _UNITS[u][1])
    df["value_mpa"] = np.where(typ == "grad", df["value_raw"] * fac * df["z_m"], df["value_raw"] * fac)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["grad_kpa_m"] = np.where(df["z_m"] > 0, df["value_mpa"] / df["z_m"] * 1000.0, np.nan)

    # plausibility flags
    for kind, (lo, hi) in _GRAD_WINDOW.items():
        sel = (df["kind"] == kind) & ~df["grad_kpa_m"].between(lo * 0.7, hi * 1.3)
        if sel.any():
            warnings.append(f"{int(sel.sum())} {kind} value(s) imply gradients outside "
                            f"{lo * 0.7:.0f}-{hi * 1.3:.0f} kPa/m; check units/depths.")
    if (df["kind"] == "Shmin").any() and df["test"].astype(str).str.contains("LOT", case=False).any():
        warnings.append("LOT values are an upper bound on Shmin (leak-off ~ fracture initiation); "
                        "XLOT/DFIT closure is a better Shmin estimate.")
    df = df.sort_values(["kind", "depth_m"]).reset_index(drop=True)

    info = {
        "file": os.path.basename(path),
        "layout": layout,
        "depth_column": header[dcol],
        "depth_unit": du,
        "depth_unit_source": depth_unit_src,
        "column_units": col_units,
        "rows_skipped": skipped,
        "counts": df["kind"].value_counts().to_dict(),
        "depth_range_m": (float(df["depth_m"].min()), float(df["depth_m"].max())),
        "warnings": warnings,
    }
    return df, info


def describe_measurements(df: pd.DataFrame, info: Dict[str, Any]) -> List[str]:
    lines = [
        f"MEASUREMENTS_FILE: {info['file']} ({info['layout']} layout)",
        f"  Depth column '{info['depth_column']}' in {info['depth_unit']} ({info['depth_unit_source']})",
        "  Units: " + "; ".join(f"{k}: {v}" for k, v in info["column_units"].items()),
        "  Points: " + ", ".join(f"{k} {v}" for k, v in info["counts"].items())
        + f"; depth {info['depth_range_m'][0]:.0f}-{info['depth_range_m'][1]:.0f} m MD",
    ]
    if info.get("rows_skipped"):
        lines.append(f"  Rows skipped (non-numeric/unrecognised): {info['rows_skipped']}")
    for w in info.get("warnings", []):
        lines.append(f"  WARNING: {w}")
    return lines


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# measured kind -> model columns to compare (first = main result)
MODEL_COLUMNS = {
    "PP": ["PP", "PP_hydrostatic", "PP_eaton_sonic", "PP_eaton_res", "PP_bowers", "PP_porosity"],
    "Shmin": ["Sighmin", "Shmin_uniaxial", "Shmin_orig", "Shmin_lowerNF"],
    "SHmax": ["SigHmax", "SHmax_upperSS"],
    "Sv": ["Sv"],
}
MODEL_LABELS = {
    "PP": "PP used for stresses", "PP_hydrostatic": "hydrostatic", "PP_eaton_sonic": "eaton_sonic",
    "PP_eaton_res": "eaton_res", "PP_bowers": "bowers", "PP_porosity": "porosity",
    "Sighmin": "poroelastic (B, main)", "Shmin_uniaxial": "uniaxial (A)", "Shmin_orig": "original-strain (C)",
    "Shmin_lowerNF": "NF frictional limit (D)", "SigHmax": "poroelastic (B, main)",
    "SHmax_upperSS": "SS frictional limit (D)", "Sv": "Sv (density integral)",
}


def _model_at(stress_df: pd.DataFrame, col: str, depth_m: float, half_window_m: float = 1.5) -> float:
    d = stress_df["DEPT"].astype(float).values
    v = pd.to_numeric(stress_df[col], errors="coerce").values
    win = np.abs(d - depth_m) <= half_window_m
    if win.any() and np.isfinite(v[win]).any():
        return float(np.nanmedian(v[win]))
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan")
    i = np.argmin(np.abs(d[ok] - depth_m))
    return float(v[ok][i]) if abs(d[ok][i] - depth_m) <= 5.0 else float("nan")


def validate(stress_df: pd.DataFrame, meas: pd.DataFrame, calibration_kinds: Tuple[str, ...] = ()) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare measurements with the model at the same depth (median of model samples within ±1.5 m).

    Returns (points, stats):
      points: one row per measurement with Formation, measured MPa/gradient and each model value + residual
      stats:  per (kind, model): n, bias, MAE, RMSE (MPa), mean abs % error, gradient RMSE (kPa/m)
    """
    d = stress_df["DEPT"].astype(float)
    lo, hi = float(d.min()), float(d.max())
    rows = []
    for _, m in meas.iterrows():
        r = {"depth_m": m["depth_m"], "kind": m["kind"], "test": m["test"],
             "measured_mpa": m["value_mpa"], "measured_grad_kpa_m": m["grad_kpa_m"]}
        inside = lo - 1.0 <= m["depth_m"] <= hi + 1.0
        r["in_model_interval"] = inside
        if "Formation" in stress_df.columns and inside:
            i = int(np.argmin(np.abs(d.values - m["depth_m"])))
            r["Formation"] = stress_df["Formation"].iloc[i]
        else:
            r["Formation"] = None
        for col in MODEL_COLUMNS.get(m["kind"], []):
            if col in stress_df.columns:
                mv = _model_at(stress_df, col, m["depth_m"]) if inside else float("nan")
                r[col] = mv
                r[f"{col}_resid"] = mv - m["value_mpa"]
        r["used_for_calibration"] = m["kind"] in calibration_kinds
        rows.append(r)
    points = pd.DataFrame(rows)

    stats = []
    for kind, cols in MODEL_COLUMNS.items():
        sub = points[(points["kind"] == kind) & points["in_model_interval"]] if not points.empty else points
        if sub.empty:
            continue
        for col in cols:
            if f"{col}_resid" not in sub.columns:
                continue
            res = sub[f"{col}_resid"].astype(float)
            ok = res.notna()
            if not ok.any():
                continue
            r_ok, meas_ok, z_ok = res[ok], sub.loc[ok, "measured_mpa"], sub.loc[ok, "measured_mpa"] / sub.loc[ok, "measured_grad_kpa_m"] * 1000
            with np.errstate(divide="ignore", invalid="ignore"):
                grad_res = r_ok / z_ok * 1000
                pct = np.abs(r_ok / meas_ok) * 100
            stats.append({
                "kind": kind, "model": col, "label": MODEL_LABELS.get(col, col), "n": int(ok.sum()),
                "bias_mpa": float(r_ok.mean()), "mae_mpa": float(r_ok.abs().mean()),
                "rmse_mpa": float(np.sqrt((r_ok ** 2).mean())),
                "mape_pct": float(np.nanmean(pct)),
                "grad_rmse_kpa_m": float(np.sqrt(np.nanmean(grad_res ** 2))),
            })
    return points, pd.DataFrame(stats)


def best_pp_method(stats: pd.DataFrame) -> Optional[str]:
    """Lowest-RMSE log-derived or hydrostatic PP method (column PP_<name>) -> name."""
    if stats.empty:
        return None
    s = stats[(stats["kind"] == "PP") & stats["model"].str.startswith("PP_")]
    if s.empty:
        return None
    return s.sort_values("rmse_mpa").iloc[0]["model"][3:]


def describe_validation(points: pd.DataFrame, stats: pd.DataFrame, calibration_kinds: Tuple[str, ...] = ()) -> List[str]:
    lines = ["VALIDATION_AGAINST_MEASUREMENTS (residual = model - measured; + means model too high):"]
    if points.empty:
        return lines + ["  No measurements."]
    outside = points[~points["in_model_interval"]]
    if not outside.empty:
        lines.append(f"  {len(outside)} measurement(s) outside the modelled depth interval were not compared.")
    for kind in KINDS:
        s = stats[stats["kind"] == kind] if not stats.empty else stats
        if s.empty:
            continue
        tag = " (IN-SAMPLE: these points were used to calibrate strains, not an independent check)" \
            if kind in calibration_kinds else ""
        lines.append(f"  {kind}{tag}:")
        for _, r in s.sort_values("rmse_mpa").iterrows():
            lines.append(
                f"    {r['label']}: n={r['n']}, bias {r['bias_mpa']:+.2f} MPa, MAE {r['mae_mpa']:.2f}, "
                f"RMSE {r['rmse_mpa']:.2f} MPa ({r['grad_rmse_kpa_m']:.1f} kPa/m), MAPE {r['mape_pct']:.0f}%"
            )
        if kind == "PP":
            best = best_pp_method(stats)
            if best:
                lines.append(f"    Best-matching PP method: {best}")
    pts = points[points["in_model_interval"]]
    if not pts.empty:
        lines.append("  Per point (depth m | formation | type | measured MPa (kPa/m) | main model MPa):")
        for _, r in pts.head(40).iterrows():
            main = MODEL_COLUMNS[r["kind"]][0]
            mv = r.get(main, float("nan"))
            lines.append(
                f"    {r['depth_m']:.1f} | {r['Formation'] or '-'} | {r['kind']}"
                f"{'' if r['test'] in (None, r['kind']) else ' ' + str(r['test'])} | "
                f"{r['measured_mpa']:.2f} ({r['measured_grad_kpa_m']:.1f}) | {mv:.2f} ({mv - r['measured_mpa']:+.2f})"
            )
        if len(pts) > 40:
            lines.append(f"    ... {len(pts) - 40} more in the downloadable table")
    return lines
