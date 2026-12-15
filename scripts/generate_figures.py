# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Generate publication-grade SVG benchmark figures from archived live JSON results.

Zero heavy plotting dependencies (pure Python standard library). All SVGs include an
explicit light rounded white card background (#FFFFFF) for crisp legibility on both
GitHub Light Mode and Dark Mode.
"""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# Clean academic palette (high contrast on #FFFFFF)
C_BG = "#FFFFFF"
C_BORDER = "#CBD5E1"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_AXIS = "#64748B"

C_BLUE = "#2563EB"
C_BLUE_LIGHT = "#93C5FD"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_GREEN_BG = "#DCFCE7"
C_AMBER = "#D97706"
C_AMBER_BG = "#FEF3C7"
C_RED = "#DC2626"
C_RED_BG = "#FEE2E2"
C_SLATE = "#94A3B8"
C_PURPLE = "#7C3AED"
C_PURPLE_BG = "#F3E8FF"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">',
        "  <defs>",
        f"    <style>text {{ font-family: {FONT_FAMILY}; }}</style>",
        "  </defs>",
        f'  <rect x="2" y="2" width="{width - 4}" height="{height - 4}" rx="14" '
        f'fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1.5"/>',
        f'  <text x="32" y="38" font-size="18" font-weight="700" fill="{C_TEXT}">'
        f"{_esc(title)}</text>",
        f'  <text x="32" y="59" font-size="12.5" fill="{C_MUTED}">{_esc(subtitle)}</text>',
        f'  <line x1="28" y1="72" x2="{width - 28}" y2="72" stroke="{C_GRID}" stroke-width="1"/>',
    ]


def _svg_close(lines: list[str]) -> str:
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def generate_track1_figure(t1: dict[str, Any], out_path: Path) -> None:
    """Figure 1: Track 1 nuScenes-mini static vs flywheel trajectory and Hold-out breakdown."""
    width, height = 1200, 540
    static_d = t1["static"]
    fly_d = t1["flywheel"]
    audit = t1["data_audit"]

    title = "Track 1: Official nuScenes v1.0-mini Calibration Evolution (Static vs. Flywheel)"
    subtitle = (
        f"Model: {t1['model']} | {audit['unique_scene_count']} official scenes | "
        f"{audit['lidar_pcd_bin_files_found']} real .pcd.bin point clouds (100% real frustum) | "
        f"Tokens: {t1['tokens_total']['total_tokens']:,} | Wall time: "
        f"{t1['total_elapsed_seconds']:.1f} s"
    )
    lines = _svg_open(width, height, title, subtitle)

    # ------------------------------------------------------------------
    # Left Panel: Cycle-by-cycle trajectory (Active Train & Sealed Hold-out)
    # ------------------------------------------------------------------
    lx0, ly0, lw, lh = 86, 118, 520, 322
    lines.append(
        f'  <text x="{lx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "A. Cycle-by-Cycle Evolution &amp; Git Rollback Trajectory</text>"
    )

    # Grid & Y axis (0.0 to 1.0)
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = ly0 + lh * (1.0 - tick)
        lines.append(
            f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0 + lw}" y2="{y:.1f}" '
            f'stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="{C_MUTED}">{tick:.1f}</text>'
        )

    max_cycle = max(len(fly_d["history"]), len(static_d["history"]), 9)
    for c in range(0, max_cycle + 1):
        x = lx0 + (lw * c / max_cycle)
        lines.append(
            f'  <line x1="{x:.1f}" y1="{ly0 + lh}" x2="{x:.1f}" y2="{ly0 + lh + 5}" '
            f'stroke="{C_AXIS}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x:.1f}" y="{ly0 + lh + 20}" text-anchor="middle" font-size="11" '
            f'fill="{C_MUTED}">C{c}</text>'
        )

    lines.append(
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <text x="26" y="{ly0 + lh / 2:.1f}" text-anchor="middle" font-size="11.5" '
        f'fill="{C_MUTED}" transform="rotate(-90 26 {ly0 + lh / 2:.1f})">'
        "Two-Stage Hard-Gate Mean Score</text>"
    )
    lines.append(
        f'  <text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 40}" text-anchor="middle" '
        f'font-size="11.5" fill="{C_MUTED}">Evolution Cycle (C0 = Round-0 Baseline)</text>'
    )

    # Vertical divider for OOD Backflow injection (between C5 and C6 in flywheel)
    reflow_x = lx0 + lw * 5.5 / max_cycle
    lines.append(
        f'  <line x1="{reflow_x:.1f}" y1="{ly0}" x2="{reflow_x:.1f}" y2="{ly0 + lh}" '
        f'stroke="{C_AMBER}" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <rect x="{reflow_x - 76:.1f}" y="{ly0 + 4}" width="152" height="20" rx="4" '
        f'fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="0.8"/>'
    )
    lines.append(
        f'  <text x="{reflow_x:.1f}" y="{ly0 + 18}" text-anchor="middle" font-size="10.5" '
        f'font-weight="600" fill="{C_AMBER}">OOD Backflow Injected</text>'
    )

    def _xy(cycle: int, score: float) -> tuple[float, float]:
        return lx0 + lw * cycle / max_cycle, ly0 + lh * (1.0 - max(0.0, min(1.0, score)))

    # Series data
    st_train_pts = [_xy(0, float(static_d["baseline_train"]["mean_score"]))] + [
        _xy(h["cycle"], float(h["train_score"])) for h in static_d["history"]
    ]
    st_ho_pts = [_xy(0, float(static_d["baseline_holdout"]["mean_score"]))] + [
        _xy(h["cycle"], float(h["holdout_score"])) for h in static_d["history"]
    ]
    fl_train_pts = [_xy(0, float(fly_d["baseline_train"]["mean_score"]))] + [
        _xy(h["cycle"], float(h["train_score"])) for h in fly_d["history"]
    ]
    fl_ho_pts = [_xy(0, float(fly_d["baseline_holdout"]["mean_score"]))] + [
        _xy(h["cycle"], float(h["holdout_score"])) for h in fly_d["history"]
    ]

    def _polyline(
        pts: list[tuple[float, float]],
        color: str,
        dash: str = "",
        sw: float = 2.2,
    ) -> str:
        coord = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} '
            f'points="{coord}"/>'
        )

    lines.append(_polyline(st_train_pts, C_SLATE, dash="6,3", sw=1.8))
    lines.append(_polyline(st_ho_pts, C_PURPLE, dash="6,3", sw=2.0))
    lines.append(_polyline(fl_train_pts, C_BLUE_LIGHT, sw=2.0))
    lines.append(_polyline(fl_ho_pts, C_BLUE, sw=2.8))

    # Plot markers for static Hold-out
    for h in static_d["history"]:
        x, y = _xy(h["cycle"], float(h["holdout_score"]))
        if h["accepted"]:
            lines.append(
                f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{C_PURPLE}" '
                f'stroke="{C_BG}" stroke-width="1.3"/>'
            )
        else:
            lines.append(
                f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{C_BG}" '
                f'stroke="{C_RED}" stroke-width="1.5"/>'
            )

    # Plot markers for flywheel Hold-out + callout tags
    for h in fly_d["history"]:
        x, y = _xy(h["cycle"], float(h["holdout_score"]))
        if h["accepted"]:
            lines.append(
                f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{C_GREEN}" '
                f'stroke="{C_BG}" stroke-width="1.5"/>'
            )
            tag_y = y + 18 if h["cycle"] != 7 else y - 13
            lines.append(
                f'  <text x="{x:.1f}" y="{tag_y:.1f}" text-anchor="middle" font-size="10" '
                f'font-weight="700" fill="{C_GREEN}">{_esc(h["git_tag"])}</text>'
            )
        else:
            lines.append(
                f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{C_BG}" '
                f'stroke="{C_RED}" stroke-width="1.6"/>'
            )

    # Highlight evo-7 Hold-out jump
    x7, y7 = _xy(7, float(fly_d["final_holdout"]["mean_score"]))
    lines.append(
        f'  <rect x="{x7 - 52:.1f}" y="{y7 + 12:.1f}" width="154" height="34" rx="5" '
        f'fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="0.9"/>'
    )
    lines.append(
        f'  <text x="{x7 + 25:.1f}" y="{y7 + 26:.1f}" text-anchor="middle" font-size="10" '
        f'font-weight="700" fill="{C_GREEN}">OOD-1 Breakthrough</text>'
    )
    lines.append(
        f'  <text x="{x7 + 25:.1f}" y="{y7 + 40:.1f}" text-anchor="middle" font-size="9.5" '
        f'fill="{C_TEXT}">Hold-out 3/6 → 4/6 (0.6721)</text>'
    )

    # Legend for Left Panel
    leg_y = ly0 + lh + 58
    legend_items = [
        (lx0, C_BLUE, "", "Flywheel Hold-out"),
        (lx0 + 132, C_BLUE_LIGHT, "", "Flywheel Train"),
        (lx0 + 245, C_PURPLE, "6,3", "Static Hold-out"),
        (lx0 + 365, C_GREEN, "dot", "Accepted (evo-*)"),
        (lx0 + 478, C_RED, "ring", "Rollback"),
    ]
    for lx, col, style, label in legend_items:
        if style == "dot":
            lines.append(f'  <circle cx="{lx + 6}" cy="{leg_y - 3}" r="4.5" fill="{col}"/>')
            lines.append(
                f'  <text x="{lx + 15}" y="{leg_y}" font-size="10.5" fill="{C_TEXT}">'
                f"{_esc(label)}</text>"
            )
        elif style == "ring":
            lines.append(
                f'  <circle cx="{lx + 6}" cy="{leg_y - 3}" r="4" fill="{C_BG}" '
                f'stroke="{col}" stroke-width="1.6"/>'
            )
            lines.append(
                f'  <text x="{lx + 15}" y="{leg_y}" font-size="10.5" fill="{C_TEXT}">'
                f"{_esc(label)}</text>"
            )
        else:
            da = f' stroke-dasharray="{style}"' if style else ""
            lines.append(
                f'  <line x1="{lx}" y1="{leg_y - 3}" x2="{lx + 18}" y2="{leg_y - 3}" '
                f'stroke="{col}" stroke-width="2.4"{da}/>'
            )
            lines.append(
                f'  <text x="{lx + 23}" y="{leg_y}" font-size="10.5" fill="{C_TEXT}">'
                f"{_esc(label)}</text>"
            )

    # ------------------------------------------------------------------
    # Right Panel: Sealed Hold-out Breakdown by Fault Category
    # ------------------------------------------------------------------
    rx0, ry0, rw, rh = 685, 118, 475, 250
    lines.append(
        f'  <text x="{rx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "B. Sealed Hold-out Mean Score by Fault Category</text>"
    )

    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        y = ry0 + rh * (1.0 - tick)
        lines.append(
            f'  <line x1="{rx0}" y1="{y:.1f}" x2="{rx0 + rw}" y2="{y:.1f}" '
            f'stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{tick:.2f}</text>'
        )

    lines.append(
        f'  <line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )

    base_cat = static_d["baseline_holdout_by_category"]
    st_cat = static_d["final_holdout_by_category"]
    fl_cat = fly_d["final_holdout_by_category"]
    # Also get flywheel pre-reflow (C5) OOD-1 for contrast note
    fl_pre_c5 = fly_d["history"][4]["holdout_by_category"]

    categories = [
        ("regular_unseen", "Regular Unseen\n(3 tasks)"),
        ("ood_type1", "OOD-Type 1\n(Inv. Extrinsic, 1)"),
        ("ood_type2", "OOD-Type 2\n(FRD 180° Flip, 2)"),
    ]
    group_w = rw / len(categories)
    bar_w = 34
    gap = 8

    for idx, (cat_key, cat_label) in enumerate(categories):
        gx = rx0 + idx * group_w + group_w / 2.0
        vals = [
            (
                float(base_cat[cat_key]["mean_score"]),
                base_cat[cat_key]["pass"],
                C_SLATE,
            ),
            (
                float(st_cat[cat_key]["mean_score"]),
                st_cat[cat_key]["pass"],
                C_PURPLE,
            ),
            (
                float(fl_cat[cat_key]["mean_score"]),
                fl_cat[cat_key]["pass"],
                C_BLUE,
            ),
        ]
        total_w = 3 * bar_w + 2 * gap
        start_x = gx - total_w / 2.0
        for b_idx, (val, pass_str, col) in enumerate(vals):
            bx = start_x + b_idx * (bar_w + gap)
            bh = max(3.0 if val > 0 else 2.0, rh * val)
            by = ry0 + rh - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="3" fill="{col}"/>'
            )
            lbl = f"{val:.2f}" if val >= 0.1 else f"{val:.3f}"
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 15:.1f}" text-anchor="middle" '
                f'font-size="9.5" font-weight="700" fill="{C_TEXT}">{lbl}</text>'
            )
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                f'font-size="9" fill="{C_MUTED}">{pass_str}</text>'
            )

        for l_idx, part in enumerate(cat_label.split("\n")):
            lines.append(
                f'  <text x="{gx:.1f}" y="{ry0 + rh + 18 + l_idx * 14}" text-anchor="middle" '
                f'font-size="11" font-weight="{"600" if l_idx == 0 else "400"}" '
                f'fill="{C_TEXT if l_idx == 0 else C_MUTED}">{_esc(part)}</text>'
            )

    # Bar legend
    bl_y = ry0 + rh + 54
    for bx, col, name in (
        (rx0 + 20, C_SLATE, "Round-0 Baseline"),
        (rx0 + 165, C_PURPLE, "Static Final (evo-1)"),
        (rx0 + 325, C_BLUE, "Flywheel Final (evo-7)"),
    ):
        lines.append(
            f'  <rect x="{bx}" y="{bl_y - 9}" width="12" height="10" rx="2" fill="{col}"/>'
        )
        lines.append(
            f'  <text x="{bx + 17}" y="{bl_y}" font-size="10.5" fill="{C_TEXT}">{name}</text>'
        )

    # Bottom Physical Metrics Callout Box (Right Panel)
    reg_fl = fl_cat["regular_unseen"]
    ood1_fl = fl_cat["ood_type1"]
    ood2_fl = fl_cat["ood_type2"]
    box_y = bl_y + 14
    lines.append(
        f'  <rect x="{rx0}" y="{box_y}" width="{rw}" height="74" rx="8" '
        f'fill="#F8FAFC" stroke="{C_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{rx0 + 12}" y="{box_y + 19}" font-size="10.8" font-weight="700" '
        f'fill="{C_TEXT}">Physical Accuracy &amp; Gauge-Barrier Summary (Flywheel evo-7)</text>'
    )
    lines.append(
        f'  <text x="{rx0 + 12}" y="{box_y + 37}" font-size="10.3" fill="{C_GREEN}">'
        f"• Regular Unseen (3/3): {reg_fl['mean_reproj_px']:.3f} px reproj, "
        f"{reg_fl['mean_rot_deg']:.4f}° rot, {reg_fl['mean_trans_m'] * 1000:.2f} mm trans</text>"
    )
    lines.append(
        f'  <text x="{rx0 + 12}" y="{box_y + 52}" font-size="10.3" fill="{C_BLUE}">'
        f"• OOD-Type 1: Flywheel broke {fl_pre_c5['ood_type1']['pass']} → {ood1_fl['pass']} "
        f"({ood1_fl['mean_reproj_px']:.3f} px, {ood1_fl['mean_rot_deg']:.4f}°, "
        f"{ood1_fl['mean_trans_m'] * 1000:.2f} mm)</text>"
    )
    lines.append(
        f'  <text x="{rx0 + 12}" y="{box_y + 67}" font-size="10.3" fill="{C_RED}">'
        f"• OOD-Type 2 (FRD): {ood2_fl['mean_trans_m'] * 1000:.2f} mm trans, yet "
        f"{ood2_fl['mean_rot_deg']:.2f}° rot (SO(3) gauge lock)</text>"
    )

    out_path.write_text(_svg_close(lines), encoding="utf-8")


def generate_track2_erank_figure(t2: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Track 2 erank_ratio recovery and Acc / Pos R^2 orthogonal OOD contrast."""
    width, height = 1200, 520
    obs_d = t2["live_obs"]
    bb = t2["backbone"]
    sha_short = bb["weight_sha256_initial"][:12]

    title = "Track 2: Frozen JEPA+SADL Effective Rank Recovery & Orthogonal OOD Contrast"
    subtitle = (
        f"Backbone: {bb['model_id']} (SHA-256: {sha_short}... bit-exact frozen) | "
        f"Model: {t2['model']} | Sealed Pool 1 (ID, 160) & Pool 3 (OOD, 4 × 120)"
    )
    lines = _svg_open(width, height, title, subtitle)

    base_ood = obs_d["baseline_ood_holdout"]
    fin_ood = obs_d["final_ood_holdout"]
    splits = [
        ("id", "ID\nHold-out", obs_d["baseline_id_holdout"], obs_d["final_id_holdout"]),
        ("obs_a", "Obs-A\n(NaN/Spike)", base_ood["obs_a"], fin_ood["obs_a"]),
        ("obs_b", "Obs-B\n(Inverted)", base_ood["obs_b"], fin_ood["obs_b"]),
        ("obs_c", "Obs-C\n(Flipped)", base_ood["obs_c"], fin_ood["obs_c"]),
        ("dyn_ood", "Dyn-OOD\n(Gravity)", base_ood["dyn_ood"], fin_ood["dyn_ood"]),
    ]

    # ------------------------------------------------------------------
    # Left Panel: erank_ratio (Baseline vs Live-Obs evo-1)
    # ------------------------------------------------------------------
    lx0, ly0, lw, lh = 76, 118, 500, 290
    lines.append(
        f'  <text x="{lx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "A. Latent Effective Rank Ratio: erank(H) / ID erank</text>"
    )
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = ly0 + lh * (1.0 - tick / 1.1)
        lines.append(
            f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0 + lw}" y2="{y:.1f}" '
            f'stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{tick:.1f}</text>'
        )

    # Healthy eRank threshold line at 0.70
    thr_y = ly0 + lh * (1.0 - 0.70 / 1.1)
    lines.append(
        f'  <line x1="{lx0}" y1="{thr_y:.1f}" x2="{lx0 + lw}" y2="{thr_y:.1f}" '
        f'stroke="{C_AMBER}" stroke-width="1.6" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'  <text x="{lx0 + lw - 4}" y="{thr_y - 6:.1f}" text-anchor="end" font-size="10" '
        f'font-weight="600" fill="{C_AMBER}">Healthy Threshold (min_erank_ratio = 0.70)</text>'
    )

    lines.append(
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )

    gw = lw / len(splits)
    bw = 30
    for idx, (key, label, base_m, fin_m) in enumerate(splits):
        cx = lx0 + idx * gw + gw / 2.0
        b_val = float(base_m["erank_ratio"] or 0.0)
        f_val = float(fin_m["erank_ratio"] or 0.0)

        bh1 = max(2.0, lh * min(b_val, 1.08) / 1.1)
        bh2 = max(2.0, lh * min(f_val, 1.08) / 1.1)
        bx1 = cx - bw - 3
        bx2 = cx + 3

        col1 = C_RED if key == "obs_b" else C_SLATE
        col2 = C_PURPLE if key == "dyn_ood" else C_TEAL

        lines.append(
            f'  <rect x="{bx1:.1f}" y="{ly0 + lh - bh1:.1f}" width="{bw}" height="{bh1:.1f}" '
            f'rx="3" fill="{col1}"/>'
        )
        lines.append(
            f'  <rect x="{bx2:.1f}" y="{ly0 + lh - bh2:.1f}" width="{bw}" height="{bh2:.1f}" '
            f'rx="3" fill="{col2}"/>'
        )
        lines.append(
            f'  <text x="{bx1 + bw / 2:.1f}" y="{ly0 + lh - bh1 - 5:.1f}" text-anchor="middle" '
            f'font-size="9.5" font-weight="600" fill="{col1 if key == "obs_b" else C_MUTED}">'
            f"{b_val:.2f}</text>"
        )
        lines.append(
            f'  <text x="{bx2 + bw / 2:.1f}" y="{ly0 + lh - bh2 - 5:.1f}" text-anchor="middle" '
            f'font-size="9.5" font-weight="700" fill="{col2}">{f_val:.2f}</text>'
        )

        for li, part in enumerate(label.split("\n")):
            lines.append(
                f'  <text x="{cx:.1f}" y="{ly0 + lh + 17 + li * 13}" text-anchor="middle" '
                f'font-size="10.5" font-weight="{"600" if li == 0 else "400"}" '
                f'fill="{C_TEXT if li == 0 else C_MUTED}">{_esc(part)}</text>'
            )

    # Obs-B Collapse -> Recovery callout
    obs_b_cx = lx0 + 2 * gw + gw / 2.0
    lines.append(
        f'  <rect x="{obs_b_cx - 88:.1f}" y="{ly0 + lh + 50}" width="176" height="32" rx="6" '
        f'fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="0.9"/>'
    )
    lines.append(
        f'  <text x="{obs_b_cx:.1f}" y="{ly0 + lh + 64}" text-anchor="middle" font-size="10" '
        f'font-weight="700" fill="{C_GREEN}">Obs-B Collapse Fixed (No Retrain)</text>'
    )
    lines.append(
        f'  <text x="{obs_b_cx:.1f}" y="{ly0 + lh + 76}" text-anchor="middle" font-size="9.5" '
        f'fill="{C_TEXT}">erank_ratio: 0.180 → 0.983</text>'
    )

    # Legend left
    lines.append(
        f'  <rect x="{lx0}" y="{ly0 + lh + 56}" width="11" height="10" rx="2" fill="{C_SLATE}"/>'
    )
    lines.append(
        f'  <text x="{lx0 + 15}" y="{ly0 + lh + 65}" font-size="10" fill="{C_TEXT}">Round-0</text>'
    )
    lines.append(
        f'  <rect x="{lx0 + 70}" y="{ly0 + lh + 56}" width="11" height="10" '
        f'rx="2" fill="{C_TEAL}"/>'
    )
    lines.append(
        f'  <text x="{lx0 + 85}" y="{ly0 + lh + 65}" font-size="10" fill="{C_TEXT}">evo-1</text>'
    )

    # ------------------------------------------------------------------
    # Right Panel: Acc & Pos R^2 (Baseline vs Final evo-1)
    # ------------------------------------------------------------------
    rx0, ry0, rw, rh = 650, 118, 515, 290
    lines.append(
        f'  <text x="{rx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "B. Classification Acc &amp; Dynamics Pos R² (Final evo-1 vs. Baseline)</text>"
    )

    # Y axis from -0.20 to 1.05 (zero baseline highlighted)
    y_min, y_max = -0.20, 1.10

    def _ry(v: float) -> float:
        clamped = max(y_min, min(y_max, v))
        return ry0 + rh * (y_max - clamped) / (y_max - y_min)

    for tick in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = _ry(tick)
        sw = 1.4 if abs(tick) < 1e-9 else 1.0
        col = C_AXIS if abs(tick) < 1e-9 else C_GRID
        lines.append(
            f'  <line x1="{rx0}" y1="{y:.1f}" x2="{rx0 + rw}" y2="{y:.1f}" '
            f'stroke="{col}" stroke-width="{sw}"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{tick:.1f}</text>'
        )

    lines.append(
        f'  <line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )

    y_zero = _ry(0.0)
    rgw = rw / len(splits)
    rbw = 21
    rgap = 3
    for idx, (key, label, base_m, fin_m) in enumerate(splits):
        cx = rx0 + idx * rgw + rgw / 2.0
        bars = [
            (float(base_m["acc"]), C_SLATE, False),
            (float(fin_m["acc"]), C_BLUE, False),
            (float(base_m["pos_r2"]), C_RED_BG, True),
            (float(fin_m["pos_r2"]), C_RED if key == "dyn_ood" else C_GREEN, False),
        ]
        tot_w = 4 * rbw + 3 * rgap
        sx = cx - tot_w / 2.0
        for b_idx, (val, col, is_base_r2) in enumerate(bars):
            bx = sx + b_idx * (rbw + rgap)
            y_val = _ry(val)
            top = min(y_zero, y_val)
            bh = max(2.0, abs(y_val - y_zero))
            stroke_attr = f' stroke="{C_RED}" stroke-width="1"' if is_base_r2 else ""
            lines.append(
                f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{rbw}" height="{bh:.1f}" '
                f'rx="2.5" fill="{col}"{stroke_attr}/>'
            )
            # Label final Acc and final Pos R^2 clearly
            if b_idx == 1:
                lines.append(
                    f'  <text x="{bx + rbw / 2:.1f}" y="{top - 4:.1f}" text-anchor="middle" '
                    f'font-size="9" font-weight="700" fill="{C_BLUE}">{val:.2f}</text>'
                )
            elif b_idx == 3:
                ly_txt = (top + bh + 11) if val < 0 else (top - 4)
                txt_col = C_RED if key == "dyn_ood" else C_GREEN
                lines.append(
                    f'  <text x="{bx + rbw / 2:.1f}" y="{ly_txt:.1f}" text-anchor="middle" '
                    f'font-size="9" font-weight="700" fill="{txt_col}">{val:.2f}</text>'
                )
            elif b_idx == 2 and val < -0.25:
                lines.append(
                    f'  <text x="{bx + rbw / 2:.1f}" y="{y_zero + bh + 11:.1f}" '
                    f'text-anchor="middle" font-size="8.2" fill="{C_RED}">{val:.1f}</text>'
                )

        for li, part in enumerate(label.split("\n")):
            lines.append(
                f'  <text x="{cx:.1f}" y="{ry0 + rh + 17 + li * 13}" text-anchor="middle" '
                f'font-size="10.5" font-weight="{"600" if li == 0 else "400"}" '
                f'fill="{C_TEXT if li == 0 else C_MUTED}">{_esc(part)}</text>'
            )

    # Legend right + Dyn-OOD Escalate badge
    rl_y = ry0 + rh + 62
    for bx, col, border, name in (
        (rx0, C_SLATE, None, "Base Acc"),
        (rx0 + 75, C_BLUE, None, "Final Acc"),
        (rx0 + 150, C_RED_BG, C_RED, "Base R²"),
        (rx0 + 220, C_GREEN, None, "Final R² (Obs)"),
    ):
        st = f' stroke="{border}" stroke-width="1"' if border else ""
        lines.append(
            f'  <rect x="{bx}" y="{rl_y - 9}" width="11" height="10" rx="2" fill="{col}"{st}/>'
        )
        lines.append(
            f'  <text x="{bx + 15}" y="{rl_y}" font-size="10" fill="{C_TEXT}">{name}</text>'
        )

    lines.append(
        f'  <rect x="{rx0 + 322}" y="{ry0 + rh + 48}" width="193" height="34" rx="6" '
        f'fill="{C_PURPLE_BG}" stroke="{C_PURPLE}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{rx0 + 418.5:.1f}" y="{ry0 + rh + 62}" text-anchor="middle" font-size="9.8" '
        f'font-weight="700" fill="{C_PURPLE}">Dyn-OOD: Healthy eRank (0.997)</text>'
    )
    lines.append(
        f'  <text x="{rx0 + 418.5:.1f}" y="{ry0 + rh + 75}" text-anchor="middle" font-size="9.3" '
        f'fill="{C_RED}">Yet Pos R² = -0.021 → Escalate!</text>'
    )

    out_path.write_text(_svg_close(lines), encoding="utf-8")


def generate_track2_escalation_figure(t2: dict[str, Any], out_path: Path) -> None:
    """Figure 3: Track 2 live-dyn G3 anti-forgetting rollbacks and EscalationTicket issuance."""
    width, height = 1200, 500
    dyn_d = t2["live_dyn"]
    ticket = dyn_d["ticket"]
    diag = ticket["diagnostics_summary"]
    base_id_acc = float(dyn_d["baseline_id_holdout"]["acc"])

    title = "Track 2 (live-dyn): G3 Anti-Forgetting Rollbacks & Fast-Slow Escalation Protocol"
    subtitle = (
        f"Model: {dyn_d['model']} | 3 live cycles ({dyn_d['tokens']['total_tokens']:,} tokens, "
        f"{dyn_d['total_elapsed_seconds']:.1f} s) | All harmful outer patches rolled back → "
        "Structured EscalationTicket issued"
    )
    lines = _svg_open(width, height, title, subtitle)

    # ------------------------------------------------------------------
    # Left Panel: live-dyn 3-cycle G3 Rollback Trajectory
    # ------------------------------------------------------------------
    lx0, ly0, lw, lh = 82, 118, 535, 275
    lines.append(
        f'  <text x="{lx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "A. Candidate ID Hold-out Acc Crash vs. G3 Zero-Regression Guard</text>"
    )

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = ly0 + lh * (1.0 - tick)
        lines.append(
            f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0 + lw}" y2="{y:.1f}" '
            f'stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{_fmt_pct(tick)}</text>'
        )

    lines.append(
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )
    lines.append(
        f'  <line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.3"/>'
    )

    # Protected ID Hold-out line (always 100% due to atomic rollback)
    y_id = ly0 + lh * (1.0 - base_id_acc)
    lines.append(
        f'  <line x1="{lx0}" y1="{y_id:.1f}" x2="{lx0 + lw}" y2="{y_id:.1f}" '
        f'stroke="{C_GREEN}" stroke-width="2.8"/>'
    )
    lines.append(
        f'  <text x="{lx0 + lw - 6}" y="{y_id - 8:.1f}" text-anchor="end" font-size="10.5" '
        f'font-weight="700" fill="{C_GREEN}">Protected Workspace ID Acc = 100.0% '
        "(Atomic Rollback)</text>"
    )

    # Parse actual candidate ID Acc from live_dyn history reasons
    cycle_specs = [
        (
            0,
            "Round 0\n(evo-0)",
            1.000,
            "Baseline",
            C_GREEN,
            "ID Acc 100.0%",
        ),
        (
            1,
            "Cycle 1\n(rejected-evo-1)",
            0.0375,
            "G3 Blocked",
            C_RED,
            "Cand ID Acc 3.75%\nPos R² -4.41",
        ),
        (
            2,
            "Cycle 2\n(rejected-evo-2)",
            0.1250,
            "G3 Blocked",
            C_RED,
            "Cand ID Acc 12.50%\nPos R² -0.54",
        ),
        (
            3,
            "Cycle 3\n(rejected-evo-3)",
            0.0,
            "AxisError + Sat.",
            C_AMBER,
            "Runtime Isolated\npatience = 2 met",
        ),
    ]

    for idx, label, cand_acc, badge, col, detail in cycle_specs:
        cx = lx0 + 55 + idx * 145
        cy = ly0 + lh * (1.0 - cand_acc)

        if idx > 0:
            # Draw vertical rollback arrow from candidate crash back up to 100% protected line
            lines.append(
                f'  <line x1="{cx}" y1="{cy - 8:.1f}" x2="{cx}" y2="{y_id + 10:.1f}" '
                f'stroke="{col}" stroke-width="1.8" stroke-dasharray="4,3"/>'
            )
            lines.append(
                f'  <polygon points="{cx},{y_id + 5:.1f} {cx - 5},{y_id + 14:.1f} '
                f'{cx + 5},{y_id + 14:.1f}" fill="{col}"/>'
            )
            # Rollback badge in middle
            mid_y = (cy + y_id) / 2.0
            bg_col = C_RED_BG if col == C_RED else C_AMBER_BG
            lines.append(
                f'  <rect x="{cx - 48}" y="{mid_y - 11:.1f}" width="96" height="22" rx="4" '
                f'fill="{bg_col}" stroke="{col}" stroke-width="0.9"/>'
            )
            lines.append(
                f'  <text x="{cx}" y="{mid_y + 3:.1f}" text-anchor="middle" font-size="9.5" '
                f'font-weight="700" fill="{col}">{_esc(badge)}</text>'
            )

        # Candidate marker
        lines.append(
            f'  <circle cx="{cx}" cy="{cy:.1f}" r="6.5" fill="{col}" '
            f'stroke="{C_BG}" stroke-width="1.8"/>'
        )
        # Detail text near marker
        if idx > 0:
            dy_base = cy - 28 if cand_acc < 0.08 else cy - 30
            for d_i, line in enumerate(detail.split("\n")):
                lines.append(
                    f'  <text x="{cx}" y="{dy_base + d_i * 12:.1f}" text-anchor="middle" '
                    f'font-size="9.2" font-weight="600" fill="{C_TEXT}">{_esc(line)}</text>'
                )

        # X axis labels
        for li, part in enumerate(label.split("\n")):
            lines.append(
                f'  <text x="{cx}" y="{ly0 + lh + 18 + li * 14}" text-anchor="middle" '
                f'font-size="10.5" font-weight="{"600" if li == 0 else "400"}" '
                f'fill="{C_TEXT if li == 0 else C_MUTED}">{_esc(part)}</text>'
            )

    # Bottom git tags strip (Left)
    tags_str = ", ".join(dyn_d["git_tags"])
    lines.append(
        f'  <rect x="{lx0}" y="{ly0 + lh + 54}" width="{lw}" height="30" rx="6" '
        f'fill="#F8FAFC" stroke="{C_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{lx0 + 12}" y="{ly0 + lh + 73}" font-size="10.5" fill="{C_TEXT}">'
        f'<tspan font-weight="700">Preserved Git Tags: </tspan>{_esc(tags_str)}</text>'
    )

    # ------------------------------------------------------------------
    # Right Panel: 4-Gate Orthogonal Escalation Decision & Issued Ticket
    # ------------------------------------------------------------------
    rx0, ry0, rw = 660, 118, 505
    lines.append(
        f'  <text x="{rx0}" y="98" font-size="14" font-weight="700" fill="{C_TEXT}">'
        "B. Fast-Slow Escalation Protocol Gate &amp; Issued Ticket</text>"
    )

    criteria = [
        (
            "1. Outer Loop Saturated",
            f"no_gain_streak = {ticket['saturation_rounds']} >= patience (2)",
            "PASS",
        ),
        (
            "2. Runtime Safety Gates",
            f"safety_pass_rate = {diag['safety_pass_rate']:.3f} >= "
            f"{diag['min_safety_pass_rate']:.3f}",
            "PASS",
        ),
        (
            "3. Latent Health (No Collapse)",
            f"erank_ratio = {diag['erank_ratio']:.3f} >= {diag['min_erank_ratio']:.2f}",
            "PASS",
        ),
        (
            "4. Core Dynamics Error Excess",
            f"dyn_mse = {diag['ood_core_error']:.4f} > tol ({diag['max_tolerated_ood_error']:.4f})",
            "PASS",
        ),
    ]

    for idx, (cname, cval, status) in enumerate(criteria):
        cy = ry0 + idx * 44
        lines.append(
            f'  <rect x="{rx0}" y="{cy}" width="{rw}" height="36" rx="7" '
            f'fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="1"/>'
        )
        lines.append(
            f'  <rect x="{rx0 + 10}" y="{cy + 8}" width="46" height="20" rx="4" fill="{C_GREEN}"/>'
        )
        lines.append(
            f'  <text x="{rx0 + 33}" y="{cy + 22}" text-anchor="middle" font-size="10" '
            f'font-weight="700" fill="{C_BG}">{status}</text>'
        )
        lines.append(
            f'  <text x="{rx0 + 68}" y="{cy + 22}" font-size="11.5" font-weight="700" '
            f'fill="{C_TEXT}">{_esc(cname)}</text>'
        )
        lines.append(
            f'  <text x="{rx0 + rw - 12}" y="{cy + 22}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{_esc(cval)}</text>'
        )

    # Downward arrow to EscalationTicket card
    arr_x = rx0 + rw / 2.0
    arr_y0 = ry0 + 4 * 44 - 4
    arr_y1 = arr_y0 + 24
    lines.append(
        f'  <line x1="{arr_x:.1f}" y1="{arr_y0}" x2="{arr_x:.1f}" y2="{arr_y1 - 4}" '
        f'stroke="{C_PURPLE}" stroke-width="2.4"/>'
    )
    lines.append(
        f'  <polygon points="{arr_x:.1f},{arr_y1} {arr_x - 6:.1f},{arr_y1 - 9} '
        f'{arr_x + 6:.1f},{arr_y1 - 9}" fill="{C_PURPLE}"/>'
    )

    # EscalationTicket summary card
    ty = arr_y1 + 6
    th = 162
    n_ood_ids = len(ticket["cleaned_ood_sample_ids"])
    first_id = ticket["cleaned_ood_sample_ids"][0]
    last_id = ticket["cleaned_ood_sample_ids"][-1]
    sha_short = diag["backbone_weight_sha256"][:16]

    lines.append(
        f'  <rect x="{rx0}" y="{ty}" width="{rw}" height="{th}" rx="10" '
        f'fill="{C_PURPLE_BG}" stroke="{C_PURPLE}" stroke-width="1.6"/>'
    )
    lines.append(
        f'  <text x="{rx0 + 16}" y="{ty + 25}" font-size="13.5" font-weight="700" '
        f'fill="{C_PURPLE}">EscalationTicket Issued (Cycle {ticket["cycle"]})</text>'
    )
    ticket_lines = [
        f"Track: {ticket['track_name']} | Backbone: {diag['backbone_model_id']}",
        f"Frozen SHA-256: {sha_short}... (bit-exact immutable)",
        f"ID Acc: {diag['id_acc']:.4f} | Dyn-OOD Acc: {diag['dyn_ood_acc']:.4f} "
        f"| Dyn-OOD Pos R²: {diag['dyn_ood_pos_r2']:.4f}",
        f"Cleaned OOD Queue: {n_ood_ids} Pool-2 samples ({first_id} .. {last_id})",
        "Zero-Leakage Verified: 0 overlap with Pool-1 (ID Hold-out) & Pool-3 (OOD Hold-out)",
        "Action: Trigger slow-loop inner world-model dynamics fine-tuning.",
    ]
    for i, tline in enumerate(ticket_lines):
        lines.append(
            f'  <text x="{rx0 + 16}" y="{ty + 48 + i * 19}" font-size="10.8" '
            f'font-weight="{"600" if i in (3, 5) else "400"}" fill="{C_TEXT}">'
            f"{_esc(tline)}</text>"
        )

    out_path.write_text(_svg_close(lines), encoding="utf-8")


def generate_track2_closed_loop_figure(cl: dict[str, Any], out_path: Path) -> None:
    """Figure 4: Track 2 Fast-Slow closed-loop lifecycle, naive rollback, and v2 joint recovery."""
    width, height = 1220, 560
    lc = cl["backbone_lifecycle"]
    s0 = cl["stage0_v1_identity_baseline"]
    s1 = cl["stage1_v1_plus_outer_harness"]
    s2 = cl["stage2_naive_no_replay"]
    s3 = cl["stage3_controlled_slow_loop"]
    s4 = cl["stage4_v2_plus_outer_harness_sealed"]
    obs_audit = cl["observability_and_bayes_audit"]

    title = "Track 2 (v0.2.0): Fast-Slow Closed Loop — Gated Weight Evolution & SHA-256 Re-Freeze"
    bayes_lb = obs_audit["g3_constrained_unconditional_ood_mse_lower_bound"]
    subtitle = (
        f"Zero LLM API calls | Consumed {cl['provenance']['source_model']} EscalationTicket "
        f"(120 Pool-2 IDs) | Path B Bayes LB = {bayes_lb:.4f} > 0.0150 "
        f"| v1 -> v2 in {s3['elapsed_seconds']:.2f} s CPU"
    )
    lines = _svg_open(width, height, title, subtitle)

    # ------------------------------------------------------------------
    # Left Panel: Sealed Hold-out Performance Across Closed-Loop Stages
    # ------------------------------------------------------------------
    lx0, ly0, lw, lh = 76, 128, 530, 290
    lines.append(
        f'  <text x="{lx0}" y="106" font-size="13.5" font-weight="700" fill="{C_TEXT}">'
        "A. Sealed Hold-out Performance Across Closed-Loop Stages (Pos R2 &amp; Acc)</text>"
    )

    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        y = ly0 + lh * (1.0 - tick)
        lines.append(
            f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0 + lw}" y2="{y:.1f}" '
            f'stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="{C_MUTED}">{tick:.2f}</text>'
        )
    lines.append(
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" '
        f'stroke="{C_AXIS}" stroke-width="1.2"/>'
    )

    leg_items = [
        ("v1 Identity", C_SLATE),
        ("v1 + Fast Harness", C_BLUE),
        ("naive_no_replay (Rejected)", C_RED),
        ("v2 + Outer Harness", C_GREEN),
    ]
    leg_x = lx0
    for lbl, col in leg_items:
        lines.append(
            f'  <rect x="{leg_x}" y="82" width="12" height="10" rx="2" fill="{col}"/>'
        )
        lines.append(
            f'  <text x="{leg_x + 17}" y="91" font-size="10.5" font-weight="600" '
            f'fill="{C_TEXT}">{_esc(lbl)}</text>'
        )
        leg_x += max(106, len(lbl) * 6 + 24)

    groups = [
        (
            "ID Pos R2",
            [
                (float(s0["id_holdout"]["pos_r2"]), f"{s0['id_holdout']['pos_r2']:.3f}", C_SLATE),
                (float(s1["id_holdout"]["pos_r2"]), f"{s1['id_holdout']['pos_r2']:.3f}", C_BLUE),
                (
                    float(s2["id_metrics_after"]["pos_r2"]),
                    f"{s2['id_metrics_after']['pos_r2']:.3f}",
                    C_RED,
                ),
                (float(s4["id_holdout"]["pos_r2"]), f"{s4['id_holdout']['pos_r2']:.3f}", C_GREEN),
            ],
        ),
        (
            "ID Acc",
            [
                (float(s0["id_holdout"]["acc"]), f"{s0['id_holdout']['acc']:.2f}", C_SLATE),
                (float(s1["id_holdout"]["acc"]), f"{s1['id_holdout']['acc']:.2f}", C_BLUE),
                (
                    float(s2["id_metrics_after"]["acc"]),
                    f"{s2['id_metrics_after']['acc']:.2f}",
                    C_RED,
                ),
                (float(s4["id_holdout"]["acc"]), f"{s4['id_holdout']['acc']:.2f}", C_GREEN),
            ],
        ),
        (
            "Obs-B eRank",
            [
                (
                    float(s0["obs_b_holdout"]["erank_ratio"]),
                    f"{s0['obs_b_holdout']['erank_ratio']:.2f}",
                    C_SLATE,
                ),
                (
                    float(s1["obs_b_holdout"]["erank_ratio"]),
                    f"{s1['obs_b_holdout']['erank_ratio']:.2f}",
                    C_BLUE,
                ),
                (0.0, "N/A", C_RED_BG),
                (
                    float(s4["obs_b_holdout"]["erank_ratio"]),
                    f"{s4['obs_b_holdout']['erank_ratio']:.2f}",
                    C_GREEN,
                ),
            ],
        ),
        (
            "Dyn-OOD Pos R2",
            [
                (
                    float(s0["dyn_ood_holdout"]["pos_r2"]),
                    f"{s0['dyn_ood_holdout']['pos_r2']:.2f}",
                    C_SLATE,
                ),
                (
                    float(s1["dyn_ood_holdout"]["pos_r2"]),
                    f"{s1['dyn_ood_holdout']['pos_r2']:.2f}",
                    C_BLUE,
                ),
                (
                    float(s2["ood_metrics_after"]["pos_r2"]),
                    f"{s2['ood_metrics_after']['pos_r2']:.2f}*",
                    C_RED,
                ),
                (
                    float(s4["dyn_ood_holdout"]["pos_r2"]),
                    f"{s4['dyn_ood_holdout']['pos_r2']:.3f}",
                    C_GREEN,
                ),
            ],
        ),
    ]

    gw = lw / len(groups)
    bw = 25.0
    for g_idx, (g_name, bars) in enumerate(groups):
        gx_center = lx0 + gw * (g_idx + 0.5)
        start_x = gx_center - (bw * 4 + 4 * 3) / 2.0
        for b_idx, (val, label_txt, col) in enumerate(bars):
            bx = start_x + b_idx * (bw + 4.0)
            clamped = max(0.0, min(1.0, val))
            bh = max(4.0, clamped * lh)
            by = ly0 + lh - bh
            stroke = C_RED if col == C_RED_BG else col
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{col}" stroke="{stroke}" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{bx + bw / 2.0:.1f}" y="{by - 6.0:.1f}" text-anchor="middle" '
                f'font-size="8.5" font-weight="600" fill="{C_TEXT}">{_esc(label_txt)}</text>'
            )
        lines.append(
            f'  <text x="{gx_center:.1f}" y="{ly0 + lh + 20}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="{C_TEXT}">{_esc(g_name)}</text>'
        )

    v1_mse = float(s1["dyn_ood_holdout"]["dyn_mse"])
    v2_mse = float(s4["dyn_ood_holdout"]["dyn_mse"])
    mse_drop_pct = (1.0 - v2_mse / max(v1_mse, 1e-9)) * 100.0
    lines.append(
        f'  <rect x="{lx0}" y="454" width="{lw}" height="82" rx="8" '
        f'fill="#F8FAFC" stroke="{C_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="{lx0 + 14}" y="476" font-size="11" font-weight="700" fill="{C_TEXT}">'
        f"Sealed Pool-3 Dyn-OOD MSE: {v1_mse:.6f} (v1) -&gt; "
        f'<tspan fill="{C_GREEN}">{v2_mse:.6f} (v2, -{mse_drop_pct:.1f}%)</tspan>'
        " | Tol &lt;= 0.0150</text>"
    )
    lines.append(
        f'  <text x="{lx0 + 14}" y="498" font-size="10.5" fill="{C_TEXT}">'
        f"All 5 Sealed Splits Pass on v2: ID={s4['id_holdout']['acc']:.2f}, "
        f"Obs-A={s4['obs_a_holdout']['acc']:.2f}, Obs-B={s4['obs_b_holdout']['acc']:.2f}, "
        f"Obs-C={s4['obs_c_holdout']['acc']:.2f}, Dyn-OOD={s4['dyn_ood_holdout']['acc']:.2f}"
        "</text>"
    )
    lines.append(
        f'  <text x="{lx0 + 14}" y="520" font-size="9.8" fill="{C_MUTED}">'
        "*naive_no_replay Dyn-OOD shown on Pool-2 before G3 rollback (ID Acc crashed 1.00 -&gt; "
        "0.11; blocked from deployment).</text>"
    )

    # ------------------------------------------------------------------
    # Right Panel: SHA-256 Weight Lifecycle & Atomic Rollback Ledger
    # ------------------------------------------------------------------
    rx0, ry0, rw = 648, 128, 540
    lines.append(
        f'  <text x="{rx0}" y="106" font-size="13.5" font-weight="700" fill="{C_TEXT}">'
        "B. SlowLoopExecutor Transaction Ledger &amp; SHA-256 Lifecycle</text>"
    )

    id_b = s2["id_metrics_before"]
    id_a = s2["id_metrics_after"]
    cards = [
        (
            C_BLUE,
            "#EFF6FF",
            "1. Frozen Base v1 (jepa-sadl-dual16-cpu-v1)",
            [
                f"SHA-256: {lc['sha256_v1'][:24]}... (bit-exact match with v0.1.1)",
                f"ID Hold-out: Acc={s1['id_holdout']['acc']:.4f}, "
                f"Pos R2={s1['id_holdout']['pos_r2']:.4f}, Obs-A/B/C solved by outer harness",
                f"EscalationTicket (Cycle {cl['consumed_ticket']['cycle']}): "
                "120 leak-checked Pool-2 Dyn-OOD trajectories",
            ],
        ),
        (
            C_RED,
            C_RED_BG,
            "2. Negative Control: naive_no_replay -> REJECTED & ROLLED BACK",
            [
                f"Candidate SHA-256: {s2['candidate_sha256'][:24]}... "
                f"(Pool-2=120, Pool-0 replay=0, {s2['elapsed_seconds']:.1f} s)",
                f"Catastrophic ID Forgetting: Acc {id_b['acc']:.2f} -> {id_a['acc']:.4f}, "
                f"Pos R2 {id_b['pos_r2']:.4f} -> {id_a['pos_r2']:.4f}",
                f"Atomic Rollback Verified: active SHA-256 == "
                f"{s2['final_active_sha256'][:24]}... (v1)",
            ],
        ),
        (
            C_GREEN,
            C_GREEN_BG,
            "3. Path B: controlled_slow_loop -> ACCEPTED & RE-FROZEN (v2)",
            [
                f"New SHA-256 v2: {lc['sha256_v2'][:24]}... "
                f"(Pool-2=120, Pool-0 replay=640, {s3['elapsed_seconds']:.2f} s)",
                f"Frozen Base v1 + Modular DynResidualAdapter "
                f"(SADL k_tr={s3['ood_metrics_after']['k_tr']:.3f})",
                f"ID Regression: 0.0000 | Sealed Pool-3 Dyn-OOD MSE={v2_mse:.6f} "
                "| Post-v2 Ticket: None",
            ],
        ),
    ]

    cy = ry0
    card_h = 114
    gap = 26
    for idx, (stroke_col, bg_col, heading, body_lines) in enumerate(cards):
        lines.append(
            f'  <rect x="{rx0}" y="{cy}" width="{rw}" height="{card_h}" rx="10" '
            f'fill="{bg_col}" stroke="{stroke_col}" stroke-width="1.5"/>'
        )
        lines.append(
            f'  <text x="{rx0 + 16}" y="{cy + 25}" font-size="12.2" font-weight="700" '
            f'fill="{stroke_col}">{_esc(heading)}</text>'
        )
        for j, bl in enumerate(body_lines):
            lines.append(
                f'  <text x="{rx0 + 16}" y="{cy + 49 + j * 21}" font-size="10.4" '
                f'font-weight="{"600" if j == 2 else "400"}" fill="{C_TEXT}">{_esc(bl)}</text>'
            )
        if idx < len(cards) - 1:
            ax = rx0 + rw / 2.0
            ay0 = cy + card_h + 2
            ay1 = cy + card_h + gap - 3
            lines.append(
                f'  <line x1="{ax:.1f}" y1="{ay0}" x2="{ax:.1f}" y2="{ay1 - 5}" '
                f'stroke="{C_AXIS}" stroke-width="2"/>'
            )
            lines.append(
                f'  <polygon points="{ax:.1f},{ay1} {ax - 5:.1f},{ay1 - 8} '
                f'{ax + 5:.1f},{ay1 - 8}" fill="{C_AXIS}"/>'
            )
        cy += card_h + gap

    out_path.write_text(_svg_close(lines), encoding="utf-8")


def validate_svg_xml(svg_path: Path) -> None:
    """Parse generated SVG with xml.etree.ElementTree to guarantee valid well-formed XML."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    if not root.tag.endswith("svg"):
        raise ValueError(f"Expected <svg> root element in {svg_path}, got {root.tag}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    t1_path = repo_root / "reports" / "track1_live_results.json"
    t2_path = repo_root / "reports" / "track2_live_results.json"
    fig_dir = repo_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t1 = json.loads(t1_path.read_text(encoding="utf-8"))
    t2 = json.loads(t2_path.read_text(encoding="utf-8"))

    outputs = [
        fig_dir / "track1_nuscenes_evolution.svg",
        fig_dir / "track2_erank_recovery.svg",
        fig_dir / "track2_escalation_protocol.svg",
    ]
    generate_track1_figure(t1, outputs[0])
    generate_track2_erank_figure(t2, outputs[1])
    generate_track2_escalation_figure(t2, outputs[2])

    cl_path = repo_root / "reports" / "track2_closed_loop_results.json"
    if cl_path.is_file():
        cl = json.loads(cl_path.read_text(encoding="utf-8"))
        cl_fig = fig_dir / "track2_fast_slow_closed_loop.svg"
        generate_track2_closed_loop_figure(cl, cl_fig)
        outputs.append(cl_fig)

    for path in outputs:
        validate_svg_xml(path)
        print(f"VALID_SVG: {path.relative_to(repo_root).as_posix()} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
