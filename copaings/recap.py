"""Short recap of a finished run, written to ``<out_dir>/recap.md`` (numbers and keywords, no prose).

Made at the end of the `plots` stage; can be remade alone with ``python -m copaings recap cases/foo.yaml``.
Everything is read from the saved outputs: ``catalogs/meta.json``, ``catalogs/fit_params.json``, the group files,
``lsst_sb.parquet`` and the ``plots/png`` folder.
"""

import datetime
import os
import subprocess

import numpy as np

from .plots import Results, _lsst_label, _true_label

# S_b flags in the order of the README table
SB_FLAGS = [
    "computed",
    "one_to_one",
    "out_footprint",
    "no_fof_match",
    "no_ellipse_overlap",
    "obj_only_neighbours",
    "zero_overlap",
    "failed",
]

# key figures linked at the end of the recap: (file stem, keyword)
KEY_PLOTS = [
    ("sky_map_two_panel", "sky map"),
    ("group_size_matrix_with_counts", "group sizes"),
    ("unrec_fraction_vs_imag", "unrecognized fraction vs i"),
    ("mag_and_high_sb_fraction_vs_imag", "mag distributions + high S_b vs i"),
    ("sb_hist", "S_b distribution"),
    ("true_mag_fit_check", "magnitude fit check"),
    ("ellipticity_check_11", "1-1 ellipticities"),
    ("mag_check_21", "2-1 magnitudes"),
    ("delta_mag_21", "2-1 delta mag"),
]


def _n(x):
    """Integer with thousands separators."""
    return f"{int(x):,}"


def _pct(part, total):
    """Percentage with one decimal, '-' when the total is 0."""
    if total == 0:
        return "-"
    return f"{100.0 * part / total:.1f}%"


def _n_pct(part, total):
    """'1,234 (12.3%)'."""
    return f"{_n(part)} ({_pct(part, total)})"


def _table(header, rows):
    """Markdown table lines from a header list and a list of row lists."""
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        cells = []
        for c in row:
            cells.append(str(c).replace("|", "\\|"))  # a bare | would split the cell
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _git_version():
    """Short git hash of the copaings clone, '+ local changes' when the tree is dirty; 'unknown' outside git."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        sha = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    if status:
        return sha + " + local changes"
    return sha


def _group_type(n_true, n_lsst):
    """Row label of a group in the group-type table (N_true-N_LSST)."""
    if n_true == 1 and n_lsst == 1:
        return "1-1"
    if n_lsst == 1:
        if n_true <= 3:
            return f"{n_true}-1"
        return ">=4-1"
    if n_true == 1:
        if n_lsst == 2:
            return "1-2"
        return "1->=3"
    if n_true == 2 and n_lsst == 2:
        return "2-2"
    return "other (>=2 each)"


GROUP_TYPES = ["1-1", "2-1", "3-1", ">=4-1", "1-2", "1->=3", "2-2", "other (>=2 each)"]


def _settings_section(res):
    case = res.case
    lines = ["## Settings", ""]
    if case.sky_circle:
        sky = f"circle ra={case.sky_circle[0]}, dec={case.sky_circle[1]}, r={case.sky_circle[2]} deg"
    elif case.sky_box:
        sky = f"box {list(case.sky_box)} deg"
    else:
        sky = "none (whole tracts)"
    rows = [
        ["LSST", f"{_lsst_label(case)}: repo `{case.repo}`, collection `{case.collections}`"],
        ["tracts", f"{len(case.tracts)}: {', '.join(str(t) for t in case.tracts)}"],
    ]
    if "Euclid" in res.tels:
        rows.append(["Euclid", f"{_true_label(case, 'Euclid')}: `{case.euclid_dir}`"])
    if "HST" in res.tels:
        rows.append(["HST", f"`{case.hst_catalog}`: `{case.hst_file}`"])
    rows.append(["sky cut", sky])
    rows.append(["linking length", f'{case.linking_length}"'])
    rows.append(["mag cut", f"i < {case.mag_cut}"])
    if "HST" in res.tels:
        radius = res.meta.get("hst_footprint_radius_arcsec", case.hst_footprint_radius)
        if radius and radius > 0:
            rows.append(["HST footprint", f'within {radius}" of an HST galaxy'])
        else:
            rows.append(["HST footprint", "convex hull"])
    lines += _table(["", "value"], rows)
    return lines


def _catalog_section(res):
    meta = res.meta
    lines = ["## Catalogs", ""]
    rows = []
    names = ["LSST"] + list(res.tels)
    for name in names:
        n_raw = meta["n_raw"].get(name, 0)
        n_cut = meta.get("n_after_cut", {}).get(name, n_raw)
        area = meta.get("area_deg2", {}).get(name, float("nan"))
        hull = meta.get("area_hull_deg2", {}).get(name, float("nan"))
        if area > 0:
            density = f"{n_cut / (area * 3600):.1f}"
        else:
            density = "-"
        if name == "LSST":
            label = _lsst_label(res.case)
        else:
            label = _true_label(res.case, name)
        rows.append([label, _n(n_raw), _n(n_cut), f"{area:.3f}", f"{hull:.3f}", density])
    lines += _table(
        ["catalog", "objects", "after cuts", "area [deg²]", "hull area [deg²]", "density [arcmin⁻²]"], rows
    )
    lines.append("LSST: extended objects only (`i_extendedness == 1`). Area: occupied sky; hull: convex hull.")
    lines.append("")
    return lines


def _matching_section(res):
    lines = ["## Matching (inside the footprints)", ""]
    header = ["", *[_true_label(res.case, t) for t in res.tels]]
    rows = {
        "LSST in footprint": [],
        "LSST matched": [],
        "LSST unmatched": [],
        "true in LSST footprint": [],
        "true matched": [],
        "true unmatched": [],
        "FoF groups": [],
        "groups (after ellipse test)": [],
        "unrecognized blends (N_true > N_LSST)": [],
        "LSST objects in unrecognized blends": [],
    }
    for tel in res.tels:
        groups = res.groups[tel]
        lsst_in_group = np.zeros(len(res.lsst), bool)
        true_in_group = np.zeros(len(res.trues[tel]), bool)
        n_unrec = 0
        n_lsst_unrec = 0
        for g in groups:
            lsst_in_group[g[1]] = True
            true_in_group[g[0]] = True
            if len(g[0]) > len(g[1]):
                n_unrec += 1
                n_lsst_unrec += len(g[1])

        lsst_foot = res.lsst[f"in_{tel.lower()}_footprint"].values.astype(bool)
        true_foot = res.trues[tel]["in_lsst_footprint"].values.astype(bool)
        n_lsst_foot = int(lsst_foot.sum())
        n_lsst_matched = int((lsst_foot & lsst_in_group).sum())
        n_true_foot = int(true_foot.sum())
        n_true_matched = int((true_foot & true_in_group).sum())

        rows["LSST in footprint"].append(_n(n_lsst_foot))
        rows["LSST matched"].append(_n_pct(n_lsst_matched, n_lsst_foot))
        rows["LSST unmatched"].append(_n_pct(n_lsst_foot - n_lsst_matched, n_lsst_foot))
        rows["true in LSST footprint"].append(_n(n_true_foot))
        rows["true matched"].append(_n_pct(n_true_matched, n_true_foot))
        rows["true unmatched"].append(_n_pct(n_true_foot - n_true_matched, n_true_foot))
        rows["FoF groups"].append(_n(len(res.fof_groups[tel])))
        rows["groups (after ellipse test)"].append(_n(len(groups)))
        rows["unrecognized blends (N_true > N_LSST)"].append(_n_pct(n_unrec, len(groups)))
        rows["LSST objects in unrecognized blends"].append(_n_pct(n_lsst_unrec, n_lsst_matched))

    table_rows = []
    for key, values in rows.items():
        table_rows.append([key, *values])
    lines += _table(header, table_rows)
    lines.append("matched: in a group (after the ellipse test). % of the footprint counts; "
                 "unrecognized blends: % of groups; their LSST objects: % of matched LSST.")
    lines.append("")
    return lines


def _group_type_section(res):
    lines = ["## Group types (N_true-N_LSST, after ellipse test)", ""]
    header = ["type"]
    counts = {}
    totals = {}
    for tel in res.tels:
        header += [f"{_true_label(res.case, tel)} groups", "%"]
        c = {}
        for t in GROUP_TYPES:
            c[t] = 0
        for g in res.groups[tel]:
            c[_group_type(len(g[0]), len(g[1]))] += 1
        counts[tel] = c
        totals[tel] = len(res.groups[tel])
    rows = []
    for t in GROUP_TYPES:
        row = [t]
        for tel in res.tels:
            row += [_n(counts[tel][t]), _pct(counts[tel][t], totals[tel])]
        rows.append(row)
    total_row = ["total"]
    for tel in res.tels:
        total_row += [_n(totals[tel]), "100%"]
    rows.append(total_row)
    lines += _table(header, rows)
    return lines


def _sb_section(res):
    lines = ["## Blending entropy S_b", ""]
    header = ["", *[_true_label(res.case, t) for t in res.tels]]
    stat_rows = {
        "S_b defined (>= 0)": [],
        "S_b = 0": [],
        "S_b > 0": [],
        "S_b > 0.2": [],
        "median S_b (S_b > 0)": [],
    }
    flag_rows = {}
    for flag in SB_FLAGS:
        flag_rows[flag] = []
    n_all = len(res.lsst)
    for tel in res.tels:
        sb = res.lsst[f"blending_entropy_{tel}"].values.astype(float)
        defined = np.isfinite(sb) & (sb >= 0)
        n_def = int(defined.sum())
        positive = sb[defined & (sb > 0)]
        stat_rows["S_b defined (>= 0)"].append(_n_pct(n_def, n_all))
        stat_rows["S_b = 0"].append(_n_pct(int((sb[defined] == 0).sum()), n_def))
        stat_rows["S_b > 0"].append(_n_pct(len(positive), n_def))
        stat_rows["S_b > 0.2"].append(_n_pct(int((sb[defined] > 0.2).sum()), n_def))
        if len(positive) > 0:
            stat_rows["median S_b (S_b > 0)"].append(f"{np.median(positive):.3f}")
        else:
            stat_rows["median S_b (S_b > 0)"].append("-")

        fcol = f"sb_flag_{tel}"
        if fcol in res.lsst.columns:
            flag_counts = res.lsst[fcol].value_counts().to_dict()
        else:
            flag_counts = {}
        for flag in SB_FLAGS:
            flag_rows[flag].append(_n_pct(flag_counts.get(flag, 0), n_all))

    rows = []
    for key, values in stat_rows.items():
        rows.append([key, *values])
    lines += _table(header, rows)
    lines.append("% of all LSST objects (first row) or of the objects with S_b defined (others).")
    lines.append("")
    lines.append("`sb_flag` (% of all LSST objects; S_b is -9999 for `obj_only_neighbours` and `zero_overlap`, NaN for the other flags except `computed` and `one_to_one`):")
    lines.append("")
    rows = []
    for flag in SB_FLAGS:
        has_any = False
        for v in flag_rows[flag]:
            if not v.startswith("0 "):
                has_any = True
        if has_any:
            rows.append([f"`{flag}`", *flag_rows[flag]])
    lines += _table(["flag", *[_true_label(res.case, t) for t in res.tels]], rows)
    return lines


def _fit_section(res):
    params = res.params
    lines = ["## Magnitude models", ""]
    header = ["", *[_true_label(res.case, t) for t in res.tels]]
    rows = {
        "tree: train / test": [],
        "tree: bias": [],
        "tree: MAD scatter": [],
        "tree: std": [],
        "tree: |Δm| > 1": [],
        "analytic fit: model": [],
        "analytic fit: 1-1 pairs": [],
        "analytic fit: NMAD": [],
        "linear to i: slope, intercept": [],
    }
    for tel in res.tels:
        tree = params.get("tree_metrics", {}).get(tel, {})
        if tree:
            rows["tree: train / test"].append(f"{_n(tree['n_train'])} / {_n(tree['n_test'])}")
            rows["tree: bias"].append(f"{tree['bias']:.3f}")
            rows["tree: MAD scatter"].append(f"{tree['mad_scatter']:.3f}")
            rows["tree: std"].append(f"{tree['std']:.3f}")
            rows["tree: |Δm| > 1"].append(f"{100 * tree['frac_abs_gt_1']:.2f}%")
        else:
            for key in ["tree: train / test", "tree: bias", "tree: MAD scatter", "tree: std", "tree: |Δm| > 1"]:
                rows[key].append("-")
        fit = params.get("color_fit", {}).get(tel, {})
        if fit:
            rows["analytic fit: model"].append(f"`{fit.get('model', '?')}`")
            rows["analytic fit: 1-1 pairs"].append(_n(fit.get("n_pairs", 0)))
            rows["analytic fit: NMAD"].append(f"{fit.get('resid_nmad', float('nan')):.3f}")
        else:
            rows["analytic fit: model"].append("-")
            rows["analytic fit: 1-1 pairs"].append("-")
            rows["analytic fit: NMAD"].append("-")
        lin = params.get(f"{tel.lower()}_to_i")
        if lin:
            rows["linear to i: slope, intercept"].append(f"{lin[0]:.3f}, {lin[1]:.3f}")
        else:
            rows["linear to i: slope, intercept"].append("-")
    table_rows = []
    for key, values in rows.items():
        table_rows.append([key, *values])
    lines += _table(header, table_rows)
    return lines


def _plots_section(res):
    lines = ["## Key plots", ""]
    png_dir = os.path.join(res.plot_dir, "png")
    found = 0
    for stem, keyword in KEY_PLOTS:
        path = os.path.join(png_dir, stem + ".png")
        if os.path.exists(path):
            lines.append(f"- [{keyword}](plots/png/{stem}.png)")
            found += 1
    if found == 0:
        lines.append("- none yet (run the `plots` stage)")
    lines.append("")
    lines.append("All figures: `plots/png/`, `plots/pdf/`.")
    lines.append("")
    return lines


def write_recap(case, res=None):
    """Write ``<out_dir>/recap.md``: settings, catalog sizes, matching, group types, S_b, magnitude models, plots.

    Parameters
    ----------
    case : Case
        A case whose stages up to `sb_merge` have run.
    res : Results, optional
        Already loaded outputs (avoids reading them twice after the plots).

    Returns
    -------
    str
        Path of the written file.
    """
    if res is None:
        res = Results(case)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# copaings recap: `{case.name}`",
        "",
        f"- date: {now}",
        f"- copaings: `{_git_version()}`",
        f"- output: `{case.out_dir}`",
        f"- surveys: LSST vs {', '.join(_true_label(case, t) for t in res.tels)}",
        "",
    ]
    lines += _settings_section(res)
    lines += _catalog_section(res)
    lines += _matching_section(res)
    lines += _group_type_section(res)
    lines += _sb_section(res)
    lines += _fit_section(res)
    lines += _plots_section(res)

    path = os.path.join(case.out_dir, "recap.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("saved", path)
    return path
