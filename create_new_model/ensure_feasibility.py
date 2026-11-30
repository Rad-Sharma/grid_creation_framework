"""
ensure_feasibility.py

Attempts DC and AC feasibility relaxations; exports only validated solutions.

DC correction
-------------
  min  Σ_G C_i(P_Gi) + M Σ_{ij∈L} (P_ij^sl)²
  s.t. DC power balance at every bus
       P_Gi^min ≤ P_Gi ≤ P_Gi^max
       P_ij = baseMVA * (θ_i − θ_j − shift_ij) / (X_ij * tap_ij)
       −P_ij^max − P_ij^sl ≤ P_ij ≤ P_ij^max + P_ij^sl
       P_ij^sl ≥ 0
  Slack P^sl is the extra line capacity needed for feasibility. It is sized
  with every load raised by config.DC_LOAD_STRESS, which leaves headroom for
  peak demand and demand growth; the case is then solved again at its nominal
  loads under the expanded limits. Qg = 0 in the DC case.

AC correction
-------------
  min  Σ_g C_g(P_Gg) + M Σ_{i∈B} |Q_i^sh|
  s.t. AC power balance at every bus, with reactive slack Q_i^sh = B_i^sh V_i²
       generator, voltage, thermal and angle-difference limits
       |B_i^sh| ≤ B^sh,max
  The l1 penalty keeps each slack at zero unless reactive support is needed,
  which keeps the number of shunts small; a few reweighted rounds (penalty
  divided by last round's draw) reduce the count further. The thermal limits
  are those from the DC correction. Only if no shunt schedule can meet them are
  line ratings raised, as a reported last resort.

Outputs
-------
  matpower_files/{region}_dc_feasible.m
  matpower_files/{region}_ac_feasible.m
  matpower_files/{region}_ac_raised_ratings.csv   (only if ratings were raised)

Both files use the MATPOWER Version 2 format. Generator Pg (and Qg for AC)
are set to the dispatch values obtained from the respective relaxation.
"""

import math
import re
import warnings
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
from power_network import solve_feasibility, check_solution

import config
from pipeline_integrity import (dispatchability_report,
                                describe_dispatchability, describe_fragmentation)

warnings.filterwarnings("ignore")

region      = config.region
PROJ_ROOT   = Path(__file__).parent.parent
WORK_DIR    = PROJ_ROOT / "data" / "working_files" / region
MPOWER_DIR  = PROJ_ROOT / "matpower_files"
MPOWER_DIR.mkdir(parents=True, exist_ok=True)

M_PENALTY     = 1e4   # weight on slack/shunt penalty terms
MAX_BSH_PU    = 5.0   # p.u. maximum shunt susceptance per bus (±)
V_MIN, V_MAX  = 0.9, 1.1


# ============================================================
# MATPOWER .m PARSER
# ============================================================

def _parse_matrix(text: str, name: str) -> np.ndarray | None:
    """Extract a numeric matrix block from a MATPOWER .m file."""
    pat = rf"mpc\.{name}\s*=\s*\[(.*?)\];"
    m   = re.search(pat, text, re.DOTALL)
    if not m:
        return None
    rows = []
    body = re.sub(r"%[^\n]*", "", m.group(1))
    for line in body.replace(";", "\n").strip().splitlines():
        line = re.sub(r"%.*", "", line).strip()
        if not line:
            continue
        try:
            rows.append([float(x) for x in line.split()])
        except ValueError as exc:
            raise ValueError(f"Invalid numeric row in mpc.{name}: {line}") from exc
    return np.array(rows) if rows else None


def load_matpower(path: Path):
    """Parse a MATPOWER .m file and return dict with 'bus', 'gen', 'branch', 'gencost'."""
    text = path.read_text(encoding="utf-8")
    data = {}
    for key, width in {"bus": 13, "gen": 10, "branch": 13, "gencost": 7}.items():
        arr = _parse_matrix(text, key)
        data[key] = arr if arr is not None else np.zeros((0, width))

    # Also extract baseMVA
    m = re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", text)
    data["baseMVA"] = float(m.group(1)) if m else 100.0
    return data


def solve_dc_feasibility(data: dict, load_stress: float = 1.0) -> dict:
    """Return a DC case only after validating every bus balance and limit.

    load_stress raises every load while the line limits are sized; the
    pipeline passes config.DC_LOAD_STRESS.
    """
    return solve_feasibility(data, ac=False, penalty=M_PENALTY, load_stress=load_stress)


def solve_ac_feasibility(data: dict) -> dict:
    """Return an AC case with validated dispatch and shunts in MATPOWER units."""
    return solve_feasibility(data, ac=True, penalty=M_PENALTY, max_bsh=MAX_BSH_PU)


def report_raised_ratings(dc: dict, ac: dict, path: Path) -> int:
    """List the lines whose AC rating exceeds the DC case's, and return how many.

    The AC step keeps the DC correction's limits unless shunts alone cannot
    meet them, so any line here was raised as the last resort in
    power_network._relieve_thermal. A file left by an earlier
    run is removed when nothing was raised, so it cannot describe another case.
    """
    before, after = dc['branch'][:, 5], ac['branch'][:, 5]
    grew = np.flatnonzero(after > before + 1e-6)
    if not len(grew):
        path.unlink(missing_ok=True)
        return 0
    pd.DataFrame({
        'branch_row': grew + 1,
        'fbus': ac['branch'][grew, 0].astype(int),
        'tbus': ac['branch'][grew, 1].astype(int),
        'rateA_dc_mva': before[grew],
        'rateA_ac_mva': after[grew],
        'increase_mva': after[grew] - before[grew],
    }).sort_values('increase_mva', ascending=False).to_csv(path, index=False)
    return len(grew)


# ============================================================
# WRITE MATPOWER .m FILE  (full descriptive format)
# ============================================================

def _cell(value) -> str:
    """Quote a string for a MATLAB cell array.

    A real substation name can carry an apostrophe - Kenya has "Mang'u" - and
    written straight into a single-quoted cell it ends the string early, so the
    case stops parsing in MATLAB, Octave and PowerModels alike. MATLAB escapes a
    quote by doubling it. A semicolon would end the cell row, and a newline the
    row itself, so neither can survive inside a name either.
    """
    text = " ".join(str(value).split())
    return "'" + text.replace("'", "''").replace(";", ",") + "'"


def _load_metadata():
    """Load bus/generator metadata from the working-files CSVs for annotation blocks."""
    buses_csv = WORK_DIR / f"matpower_{region}_buses.csv"
    gens_csv  = WORK_DIR / f"matpower_{region}_generators.csv"
    meta = {"bus_names": [], "bus_coords": [], "gen_names": [], "gen_fuels": []}
    if buses_csv.exists():
        bdf = pd.read_csv(buses_csv)
        for _, r in bdf.iterrows():
            name = str(r.get("name", "")).strip()
            kv   = r.get("base_kV", 0) or 0
            kv   = float(kv) / 1000.0 if float(kv) > 1000 else float(kv)
            label = name if name and name.lower() != "nan" else f"Bus_{int(r['bus_i'])}"
            # resolve_unmatched may already have suffixed the name with its kV,
            # and "Konongo Substation_161kV_161kV" helps nobody.
            suffix = f"_{kv:.0f}kV"
            if not label.endswith(suffix):
                label += suffix
            meta["bus_names"].append(f"\t{_cell(label)} %{int(r['bus_i'])}")
            lat = r.get("latitude", 0.0)
            lon = r.get("longitude", 0.0)
            lat = 0.0 if (lat is None or str(lat) == "nan") else float(lat)
            lon = 0.0 if (lon is None or str(lon) == "nan") else float(lon)
            meta["bus_coords"].append(f"\t'{lat:.6f}, {lon:.6f}'")
    if gens_csv.exists():
        gdf = pd.read_csv(gens_csv).dropna(subset=["bus"])
        for _, r in gdf.iterrows():
            meta["gen_names"].append(f"\t{_cell(r.get('generator_name', '?'))}")
            fuel = str(r.get("source", "unknown")).split(";")[0]
            meta["gen_fuels"].append(f"\t{_cell(fuel)}")
    return meta


def write_matpower(data: dict, out_path: Path, label: str):
    """Write a MATPOWER Version 2 .m file with the full descriptive header format."""
    check_solution(data, ac=label.lower().startswith("ac"))
    bus_arr    = data["bus"]
    gen_arr    = data["gen"]
    branch_arr = data["branch"]
    gencost    = data["gencost"]
    baseMVA    = data.get("baseMVA", 100.0)

    def _fmt(v, d=6):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "0.0"
        return f"{float(v):.15g}"

    bus_lines  = ["\t" + "\t".join(_fmt(v, 6) for v in r) for r in bus_arr]
    gen_lines  = ["\t" + "\t".join(_fmt(v, 4) for v in r) for r in gen_arr]
    br_lines   = ["\t" + "\t".join(_fmt(v, 8) for v in r) for r in branch_arr]
    cost_lines = ["\t" + "\t".join(_fmt(v, 8) for v in r) for r in gencost]

    meta      = _load_metadata()
    func_name = out_path.stem
    today     = date.today().strftime("%Y-%m-%d")

    header = (
        f"%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n"
        f"%%%%                                                                  %%%%%\n"
        f"%%%%   Synthetic Electric Grid for {config.SHAPE_FILE_NAME:<30} %%%%%\n"
        f"%%%%   {label:<62} %%%%%\n"
        f"%%%%   {today:<62} %%%%%\n"
        f"%%%%                                                                  %%%%%\n"
        f"%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n"
        f"%\n"
        f"%   DC and AC Optimal Power Flow data for the {config.SHAPE_FILE_NAME}\n"
        f"%   electricity transmission system ({label}).\n"
        f"%   Please see CASEFORMAT for details on the case file format.\n"
        f"%\n"
        f"%   When publishing results using this data, please cite:\n"
        f"%   R. Asiamah, R. Sharma, C. Merkt, S. Talkington, J. Watson, and D. Molzahn,\n"
        f"%   \"A Framework for the Creation of Highly Realistic International Synthetic\n"
        f"%   Grid Models,\" in preparation for submission to IEEE Transactions on Energy\n"
        f"%   Markets, Policy and Regulation, Jun. 2025.\n"
        f"%\n"
        f"%   Contact: Richard Asiamah (asiamah@gatech.edu)\n"
        f"%   Grid Optimization and Algorithms Lab\n"
        f"%   Georgia Institute of Technology\n"
    )

    names_block  = "\n".join(meta["bus_names"])  if meta["bus_names"]  else "\t% (none)"
    coords_block = "\n".join(meta["bus_coords"]) if meta["bus_coords"] else "\t% (none)"
    gname_block  = "\n".join(meta["gen_names"])  if meta["gen_names"]  else "\t% (none)"
    gfuel_block  = "\n".join(meta["gen_fuels"])  if meta["gen_fuels"]  else "\t% (none)"

    text = (
        header +
        f"%% MATPOWER Case Format : Version 2\n"
        f"function mpc = {func_name}\n"
        f"    mpc.version = '2';\n\n"
        f"    %%-----  Power Flow Data  -----%%\n"
        f"    %% system MVA base\n"
        f"    mpc.baseMVA = {baseMVA};\n\n"
        f"    %% bus data\n"
        f"    %    bus_i    type    Pd    Qd    Gs    Bs    area    Vm    Va    baseKV    zone    Vmax    Vmin\n"
        f"    mpc.bus = [\n" + "\n".join(bus_lines) + "\n    ];\n\n"
        f"    %% generator data\n"
        f"    %    bus    Pg    Qg    Qmax    Qmin    Vg    mBase    status    Pmax    Pmin\n"
        f"    mpc.gen = [\n" + "\n".join(gen_lines) + "\n    ];\n\n"
        f"    %% branch data\n"
        f"    %    fbus    tbus    r    x    b    rateA    rateB    rateC    ratio    angle    status    angmin    angmax\n"
        f"    mpc.branch = [\n" + "\n".join(br_lines) + "\n    ];\n\n"
        f"    %%-----  OPF Data  -----%%\n"
        f"    %% cost data\n"
        f"    %    model    startup    shutdown    n    c2    c1    c0\n"
        f"    mpc.gencost = [\n" + "\n".join(cost_lines) + "\n    ];\n\n"
        f"    %% bus names\n"
        f"    mpc.bus_name = {{\n{names_block}\n    }};\n\n"
        f"    %% generator names\n"
        f"    mpc.gentype = {{\n{gname_block}\n    }};\n\n"
        f"    %% generator fuel types\n"
        f"    mpc.fuel = {{\n{gfuel_block}\n    }};\n\n"
        f"    %% bus coordinates  ('lat, lon')\n"
        f"    mpc.coordinates = {{\n{coords_block}\n    }};\n"
    )

    out_path.write_text(text, encoding="utf-8")
    print(f"  Saved → {out_path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    base_m = WORK_DIR / f"{region}_synthetic_grid.m"
    if not base_m.exists():
        raise FileNotFoundError(
            f"{base_m} not found. Run create_synthetic_grid.py first.")

    print("=" * 60)
    print(f"Loading: {base_m.name}")
    print("=" * 60)
    data = load_matpower(base_m)
    print(f"  Buses: {len(data['bus'])}  "
          f"Branches: {len(data['branch'])}  "
          f"Generators: {len(data['gen'])}")

    report = dispatchability_report(data['bus'], data['branch'], data['gen'])
    advice = describe_dispatchability(report)
    if advice:
        print()
        raise SystemExit(advice)
    fragmented = describe_fragmentation(report)
    if fragmented:
        print(f"  NOTE: {fragmented} Every island can serve its own load, so the "
              "case is solved island by island.")

    # ── DC feasibility ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DC FEASIBILITY  (line-limit slack)")
    print("=" * 60)
    print(f"  Line limits sized with every load raised by "
          f"{config.DC_LOAD_STRESS - 1:.1%} (DC_LOAD_STRESS = {config.DC_LOAD_STRESS}); "
          "the case is exported at its nominal loads.")
    dc_data = solve_dc_feasibility(data, load_stress=config.DC_LOAD_STRESS)
    dc_path = MPOWER_DIR / f"{region}_dc_feasible.m"
    write_matpower(dc_data, dc_path, "DC_feasible")

    # ── AC feasibility ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("AC FEASIBILITY  (l1 shunt penalty)")
    print("=" * 60)
    ac_data = solve_ac_feasibility(dc_data)   # warm-start from DC solution
    ac_path = MPOWER_DIR / f"{region}_ac_feasible.m"
    write_matpower(ac_data, ac_path, "AC_feasible")
    added = ac_data['bus'][:, 5] - dc_data['bus'][:, 5]
    print(f"  Shunts added at {int((np.abs(added) > 1e-4).sum())} of {len(added)} "
          f"buses, {np.abs(added).sum():.1f} MVAr in total.")
    raised = report_raised_ratings(dc_data, ac_data,
                                   MPOWER_DIR / f"{region}_ac_raised_ratings.csv")
    if raised:
        print(f"  The AC case raises {raised} line rating(s) above the DC case's; "
              f"see {region}_ac_raised_ratings.csv.")

    print("\n" + "=" * 60)
    print("Done.")
    print(f"  DC-feasible model → {dc_path}")
    print(f"  AC-feasible model → {ac_path}")
    print("=" * 60)
