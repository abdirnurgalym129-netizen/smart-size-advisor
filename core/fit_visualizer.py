"""Interactive SVG mannequin & garment fit visualizer."""

from __future__ import annotations

from typing import Any

from core.size_engine import UserProfile


def _zone_color(diff_cm: float, tight_thresh: float = -0.5, loose_thresh: float = 5.0) -> tuple[str, str]:
    """Return (stroke_hex, status_key) for a garment-vs-target difference."""
    if diff_cm < tight_thresh:
        return "#EF4444", "tight"
    if diff_cm > loose_thresh:
        return "#3B82F6", "loose"
    return "#10B981", "ideal"


def render_fit_svg(
    profile: UserProfile,
    item: dict[str, Any],
    size: str,
    theme: str = "dark",
    lang: str = "ru",
) -> str:
    """Render a proportional SVG showing the user's body silhouette inside the garment."""
    m = item["measurements"][size]

    # Approximate raw body dimensions from target garment dimensions
    # (regular target has ~2 cm shoulder ease and ~8 cm chest ease)
    body_shoulder = (
        profile.body_measurements.shoulder_width_cm
        if profile.body_measurements is not None
        else max(34.0, profile.target_shoulder_cm - 2.0)
    )
    body_chest = (
        profile.body_measurements.chest_circumference_cm
        if profile.body_measurements is not None
        else max(78.0, profile.target_chest_cm - 8.0)
    )
    body_torso = profile.target_back_length_cm

    # Scale: 1 cm -> px (centered in a 320x380 viewBox)
    cx = 160.0
    top_y = 78.0
    px_per_cm_w = 3.1
    px_per_cm_h = 2.6

    # Body half-widths (convert chest circumference to front width ~ circ / 3.0)
    b_sh_half = (body_shoulder * px_per_cm_w) / 2.0
    b_ch_half = ((body_chest / 3.0) * px_per_cm_w) / 2.0
    b_waist_half = b_ch_half * 0.86
    b_hip_half = b_ch_half * 0.96
    b_hem_y = top_y + body_torso * px_per_cm_h

    # Garment half-widths
    g_sh_half = (m["shoulder_width_cm"] * px_per_cm_w) / 2.0
    g_ch_half = ((m["chest_cm"] / 3.0) * px_per_cm_w) / 2.0
    g_hem_y = top_y + m["back_length_cm"] * px_per_cm_h

    # Diffs vs user's target garment dimensions
    sh_diff = round(m["shoulder_width_cm"] - profile.target_shoulder_cm, 1)
    ch_diff = round(m["chest_cm"] - profile.target_chest_cm, 1)
    len_diff = round(m["back_length_cm"] - profile.target_back_length_cm, 1)

    sh_color, sh_state = _zone_color(sh_diff, tight_thresh=-0.8, loose_thresh=4.5)
    ch_color, ch_state = _zone_color(ch_diff, tight_thresh=-2.0, loose_thresh=10.0)
    len_color, len_state = _zone_color(len_diff, tight_thresh=-3.0, loose_thresh=8.0)

    # Overall garment stroke uses the tightest zone if any is tight, else ideal/loose
    if sh_state == "tight" or ch_state == "tight":
        garment_stroke = "#EF4444"
        garment_fill = "rgba(239, 68, 68, 0.12)"
    elif sh_state == "loose" and ch_state == "loose":
        garment_stroke = "#3B82F6"
        garment_fill = "rgba(59, 130, 246, 0.12)"
    else:
        garment_stroke = "#10B981"
        garment_fill = "rgba(16, 185, 129, 0.12)"

    if theme == "light":
        card_bg = "#F7F6F3"
        body_fill = "#D1D5DB"
        body_stroke = "#6B7280"
        text_main = "#111827"
        text_muted = "#4B5563"
        grid_line = "rgba(17, 24, 39, 0.08)"
    else:
        card_bg = "#151922"
        body_fill = "#2A3140"
        body_stroke = "#6B7280"
        text_main = "#F3F4F6"
        text_muted = "#9CA3AF"
        grid_line = "rgba(243, 244, 246, 0.08)"

    labels = {
        "ru": {
            "shoulders": "Плечи",
            "chest": "Грудь",
            "length": "Длина",
            "tight": "тянет",
            "ideal": "норма",
            "loose": "свободно",
            "body_legend": "Ваш силуэт",
            "garment_legend": f"Модель ({size})",
        },
        "kz": {
            "shoulders": "Иық",
            "chest": "Кеуде",
            "length": "Ұзындық",
            "tight": "тар",
            "ideal": "дәл",
            "loose": "еркін",
            "body_legend": "Сіздің пішініңіз",
            "garment_legend": f"Модель ({size})",
        },
    }[lang]

    # Sleeve geometry
    sleeve_len = 52.0 if item.get("category") in ("shirt", "jacket", "hoodie", "sweater", "sweatshirt") else 26.0
    sleeve_drop = sleeve_len * 0.75
    sleeve_out = sleeve_len * 0.55

    chest_y = top_y + 52.0
    waist_y = top_y + 115.0

    # Body path (neck + shoulders + torso + hips)
    body_path = (
        f"M {cx - 14},{top_y - 14} "
        f"L {cx - b_sh_half},{top_y + 6} "
        f"L {cx - b_sh_half - 10},{top_y + 72} "
        f"L {cx - b_ch_half - 4},{top_y + 72} "
        f"L {cx - b_ch_half},{chest_y} "
        f"L {cx - b_waist_half},{waist_y} "
        f"L {cx - b_hip_half},{b_hem_y} "
        f"L {cx + b_hip_half},{b_hem_y} "
        f"L {cx + b_waist_half},{waist_y} "
        f"L {cx + b_ch_half},{chest_y} "
        f"L {cx + b_ch_half + 4},{top_y + 72} "
        f"L {cx + b_sh_half + 10},{top_y + 72} "
        f"L {cx + b_sh_half},{top_y + 6} "
        f"L {cx + 14},{top_y - 14} Z"
    )

    # Garment silhouette path
    garment_path = (
        f"M {cx - 18},{top_y - 10} "
        f"L {cx - g_sh_half},{top_y + 4} "
        f"L {cx - g_sh_half - sleeve_out},{top_y + 4 + sleeve_drop} "
        f"L {cx - g_sh_half - sleeve_out + 18},{top_y + 14 + sleeve_drop} "
        f"L {cx - g_ch_half},{chest_y + 4} "
        f"L {cx - g_ch_half * 0.96},{g_hem_y} "
        f"L {cx + g_ch_half * 0.96},{g_hem_y} "
        f"L {cx + g_ch_half},{chest_y + 4} "
        f"L {cx + g_sh_half + sleeve_out - 18},{top_y + 14 + sleeve_drop} "
        f"L {cx + g_sh_half + sleeve_out},{top_y + 4 + sleeve_drop} "
        f"L {cx + g_sh_half},{top_y + 4} "
        f"L {cx + 18},{top_y - 10} "
        f"Q {cx},{top_y + 2} {cx - 18},{top_y - 10} Z"
    )

    return f"""
    <svg viewBox="0 0 320 385" width="100%" style="max-width:340px; display:block; margin:0 auto; background:{card_bg}; border-radius:12px;">
      <!-- Subtle horizontal reference lines -->
      <line x1="20" y1="{top_y + 4}" x2="300" y2="{top_y + 4}" stroke="{grid_line}" stroke-dasharray="3 3" />
      <line x1="20" y1="{chest_y}" x2="300" y2="{chest_y}" stroke="{grid_line}" stroke-dasharray="3 3" />
      <line x1="20" y1="{b_hem_y}" x2="300" y2="{b_hem_y}" stroke="{grid_line}" stroke-dasharray="3 3" />

      <!-- Mannequin head & neck -->
      <circle cx="{cx}" cy="{top_y - 38}" r="16" fill="{body_fill}" stroke="{body_stroke}" stroke-width="1.5" />
      <rect x="{cx - 8}" y="{top_y - 24}" width="16" height="14" fill="{body_fill}" />

      <!-- Mannequin body -->
      <path d="{body_path}" fill="{body_fill}" stroke="{body_stroke}" stroke-width="1.5" stroke-linejoin="round" />

      <!-- Garment overlay -->
      <path d="{garment_path}" fill="{garment_fill}" stroke="{garment_stroke}" stroke-width="2.2" stroke-linejoin="round" />

      <!-- Shoulder measurement indicator -->
      <line x1="{cx - g_sh_half}" y1="{top_y - 4}" x2="{cx + g_sh_half}" y2="{top_y - 4}" stroke="{sh_color}" stroke-width="2" />
      <circle cx="{cx - g_sh_half}" cy="{top_y - 4}" r="3" fill="{sh_color}" />
      <circle cx="{cx + g_sh_half}" cy="{top_y - 4}" r="3" fill="{sh_color}" />

      <!-- Chest measurement indicator -->
      <line x1="{cx - g_ch_half}" y1="{chest_y}" x2="{cx + g_ch_half}" y2="{chest_y}" stroke="{ch_color}" stroke-width="2" stroke-dasharray="4 2" />

      <!-- Zone status badges at bottom -->
      <text x="16" y="330" fill="{sh_color}" font-size="11.5" font-weight="600" font-family="sans-serif">
        ● {labels['shoulders']}: {sh_diff:+.1f} см ({labels[sh_state]})
      </text>
      <text x="16" y="348" fill="{ch_color}" font-size="11.5" font-weight="600" font-family="sans-serif">
        ● {labels['chest']}: {ch_diff:+.1f} см ({labels[ch_state]})
      </text>
      <text x="16" y="366" fill="{len_color}" font-size="11.5" font-weight="600" font-family="sans-serif">
        ● {labels['length']}: {len_diff:+.1f} см ({labels[len_state]})
      </text>

      <!-- Legend -->
      <rect x="200" y="322" width="10" height="10" rx="2" fill="{body_fill}" stroke="{body_stroke}" />
      <text x="215" y="331" fill="{text_muted}" font-size="10.5" font-family="sans-serif">{labels['body_legend']}</text>
      <rect x="200" y="340" width="10" height="10" rx="2" fill="{garment_fill}" stroke="{garment_stroke}" stroke-width="1.5" />
      <text x="215" y="349" fill="{text_main}" font-size="10.5" font-family="sans-serif">{labels['garment_legend']}</text>
    </svg>
    """
