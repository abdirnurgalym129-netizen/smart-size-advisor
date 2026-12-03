"""Size matching and recommendation engine for Smart Size Advisor."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.body_analyzer import BodyMeasurements

SIZE_ORDER = ("S", "M", "L", "XL")
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


@dataclass(frozen=True)
class UserProfile:
    """Normalized user sizing profile in garment-equivalent centimeters."""

    mode: str  # "photo" | "manual"
    usual_size: str
    preferred_fit: str  # "fitted" | "regular" | "oversize"
    target_shoulder_cm: float
    target_chest_cm: float
    target_back_length_cm: float
    body_measurements: BodyMeasurements | None = None


@dataclass(frozen=True)
class SizeRecommendation:
    """Detailed size recommendation and cm-level explanation for a catalog item."""

    usual_size: str
    recommended_size: str
    fit_status: str  # "exact" | "size_up" | "size_down"
    match_score: int  # 0..100
    shoulder_diff_cm: float
    chest_diff_cm: float
    back_length_diff_cm: float
    explanation_ru: str
    explanation_kz: str


def load_catalog(path: Path = DEFAULT_CATALOG_PATH) -> dict[str, Any]:
    """Load catalog.json containing standard_sizes and items."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fit_ease_offset(preferred_fit: str) -> tuple[float, float]:
    """Return (shoulder_offset_cm, chest_offset_cm) for user fit preference."""
    if preferred_fit == "fitted":
        return (-1.5, -4.0)
    if preferred_fit == "oversize":
        return (2.5, 6.0)
    return (0.0, 0.0)


def infer_usual_size(
    body: BodyMeasurements,
    standard_sizes: dict[str, dict[str, float]],
) -> str:
    """Infer the closest standard mass-market size (S/M/L/XL) from body measurements."""
    # Convert raw body measurements to standard regular-fit garment target (+2 cm shoulder, +8 cm chest).
    target_shoulder = body.shoulder_width_cm + 2.0
    target_chest = body.chest_circumference_cm + 8.0

    best_size = "M"
    best_dist = float("inf")
    for size in SIZE_ORDER:
        std = standard_sizes[size]
        dist = abs(std["shoulder_width_cm"] - target_shoulder) * 1.4 + abs(std["chest_cm"] - target_chest) * 0.5
        if dist < best_dist:
            best_dist = dist
            best_size = size
    return best_size


def build_profile_from_photo(
    body: BodyMeasurements,
    preferred_fit: str,
    standard_sizes: dict[str, dict[str, float]],
) -> UserProfile:
    """Create a UserProfile from CV BodyMeasurements."""
    usual_size = infer_usual_size(body, standard_sizes)
    ease_s, ease_c = _fit_ease_offset(preferred_fit)

    # Regular garment ease over raw body: +2.0 cm shoulders, +8.0 cm chest.
    target_shoulder = round(body.shoulder_width_cm + 2.0 + ease_s, 1)
    target_chest = round(body.chest_circumference_cm + 8.0 + ease_c, 1)
    target_back = round(body.torso_length_cm, 1)

    return UserProfile(
        mode="photo",
        usual_size=usual_size,
        preferred_fit=preferred_fit,
        target_shoulder_cm=target_shoulder,
        target_chest_cm=target_chest,
        target_back_length_cm=target_back,
        body_measurements=body,
    )


def build_profile_from_manual(
    usual_size: str,
    preferred_fit: str,
    standard_sizes: dict[str, dict[str, float]],
) -> UserProfile:
    """Create a UserProfile from the user's usual size and fit preference."""
    std = standard_sizes[usual_size]
    ease_s, ease_c = _fit_ease_offset(preferred_fit)

    return UserProfile(
        mode="manual",
        usual_size=usual_size,
        preferred_fit=preferred_fit,
        target_shoulder_cm=round(std["shoulder_width_cm"] + ease_s, 1),
        target_chest_cm=round(std["chest_cm"] + ease_c, 1),
        target_back_length_cm=round(std["back_length_cm"], 1),
        body_measurements=None,
    )


def _asymmetric_penalty(garment_val: float, target_val: float, weight: float) -> float:
    """Penalize garments that are too tight more heavily than slightly loose ones."""
    diff = garment_val - target_val
    if diff < 0:
        return abs(diff) * weight * 1.6
    return abs(diff) * weight * 0.85


def recommend_size(
    profile: UserProfile,
    item: dict[str, Any],
    standard_sizes: dict[str, dict[str, float]],
) -> SizeRecommendation:
    """Compare user profile against item measurements and return the best size + reason."""
    measurements = item["measurements"]

    best_size = profile.usual_size
    best_penalty = float("inf")

    for size in SIZE_ORDER:
        m = measurements[size]
        penalty = (
            _asymmetric_penalty(m["shoulder_width_cm"], profile.target_shoulder_cm, 1.5)
            + _asymmetric_penalty(m["chest_cm"], profile.target_chest_cm, 0.7)
            + _asymmetric_penalty(m["back_length_cm"], profile.target_back_length_cm, 0.4)
        )
        if penalty < best_penalty:
            best_penalty = penalty
            best_size = size

    match_score = max(55, min(99, int(round(100 - best_penalty * 2.2))))

    usual_idx = SIZE_ORDER.index(profile.usual_size)
    rec_idx = SIZE_ORDER.index(best_size)
    if rec_idx > usual_idx:
        fit_status = "size_up"
    elif rec_idx < usual_idx:
        fit_status = "size_down"
    else:
        fit_status = "exact"

    # Compare the item's usual_size against the standard chart to explain *why* it differs.
    item_usual = measurements[profile.usual_size]
    std_usual = standard_sizes[profile.usual_size]
    shoulder_diff = round(item_usual["shoulder_width_cm"] - std_usual["shoulder_width_cm"], 1)
    chest_diff = round(item_usual["chest_cm"] - std_usual["chest_cm"], 1)
    back_diff = round(item_usual["back_length_cm"] - std_usual["back_length_cm"], 1)

    explanation_ru, explanation_kz = _build_explanations(
        usual_size=profile.usual_size,
        rec_size=best_size,
        fit_status=fit_status,
        item_fit=item.get("fit", "regular"),
        shoulder_diff=shoulder_diff,
        chest_diff=chest_diff,
    )

    return SizeRecommendation(
        usual_size=profile.usual_size,
        recommended_size=best_size,
        fit_status=fit_status,
        match_score=match_score,
        shoulder_diff_cm=shoulder_diff,
        chest_diff_cm=chest_diff,
        back_length_diff_cm=back_diff,
        explanation_ru=explanation_ru,
        explanation_kz=explanation_kz,
    )


def _build_explanations(
    usual_size: str,
    rec_size: str,
    fit_status: str,
    item_fit: str,
    shoulder_diff: float,
    chest_diff: float,
) -> tuple[str, str]:
    """Generate clear RU and KZ explanations comparing usual vs recommended size."""
    if fit_status == "size_up":
        details_ru = []
        details_kz = []
        if shoulder_diff <= -1.0:
            details_ru.append(f"в плечах на {abs(shoulder_diff):.1f} см")
            details_kz.append(f"иық тұсынан {abs(shoulder_diff):.1f} см")
        if chest_diff <= -2.0:
            details_ru.append(f"в груди на {abs(chest_diff):.1f} см")
            details_kz.append(f"кеуде тұсынан {abs(chest_diff):.1f} см")

        if details_ru:
            ru = (
                f"Эта модель маломерит {' и '.join(details_ru)} по сравнению со стандартом — "
                f"{usual_size} будет тянуть в спине, а {rec_size} сядет идеально."
            )
            kz = (
                f"Бұл модель стандарттан {' және '.join(details_kz)} кішілеу — "
                f"{usual_size} өлшемі тар болады, ал {rec_size} өлшемі дәл отырады."
            )
        else:
            ru = (
                f"С учётом вашей предпочтительной посадки и кроя ({item_fit}) "
                f"размер {rec_size} обеспечит более комфортную свободу, чем {usual_size}."
            )
            kz = (
                f"Сіздің таңдаған пішіміңізді ({item_fit}) ескере отырып, "
                f"{usual_size} орнына {rec_size} өлшемі әлдеқайда ыңғайлы болады."
            )
        return ru, kz

    if fit_status == "size_down":
        details_ru = []
        details_kz = []
        if shoulder_diff >= 1.5:
            details_ru.append(f"в плечах на {shoulder_diff:.1f} см")
            details_kz.append(f"иық тұсынан {shoulder_diff:.1f} см")
        if chest_diff >= 4.0:
            details_ru.append(f"в груди на {chest_diff:.1f} см")
            details_kz.append(f"кеуде тұсынан {chest_diff:.1f} см")

        if details_ru:
            ru = (
                f"Модель большемерит {' и '.join(details_ru)} (крой {item_fit}) — "
                f"чтобы вещь не сидела мешковато, лучше взять {rec_size} вместо {usual_size}."
            )
            kz = (
                f"Бұл модель стандарттан {' және '.join(details_kz)} үлкендеу ({item_fit} пішім) — "
                f"тым кең болып кетпес үшін {usual_size} орнына {rec_size} алған дұрыс."
            )
        else:
            ru = (
                f"Для выбранной посадки лучше подойдёт {rec_size} — он ближе к вашим параметрам, чем {usual_size}."
            )
            kz = (
                f"Таңдалған отырыс үшін {rec_size} өлшемі сіздің параметрлеріңізге {usual_size}-ге қарағанда дәлірек келеді."
            )
        return ru, kz

    ru = (
        f"Замеры этой модели в размере {rec_size} максимально близки к вашим параметрам "
        f"(отклонение по плечам: {shoulder_diff:+.1f} см, по груди: {chest_diff:+.1f} см)."
    )
    kz = (
        f"Бұл модельдің {rec_size} өлшемі сіздің параметрлеріңізге өте жақын "
        f"(иық айырмашылығы: {shoulder_diff:+.1f} см, кеуде: {chest_diff:+.1f} см)."
    )
    return ru, kz
