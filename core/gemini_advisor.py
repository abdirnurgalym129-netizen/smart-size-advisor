"""Optional Gemini API advisor using google-genai Free Tier."""

from __future__ import annotations

import os
from typing import Any

from google import genai

from core.size_engine import SizeRecommendation, UserProfile


def get_gemini_advice(
    api_key: str | None,
    profile: UserProfile,
    item: dict[str, Any],
    rec: SizeRecommendation,
    lang: str = "ru",
) -> str | None:
    """Generate a concise personalized fit tip using Gemini 2.5 Flash.

    Returns None if no API key is configured.
    """
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        return None

    language_name = "Russian" if lang == "ru" else "Kazakh"
    item_name = item["name"].get(lang, item["name"]["ru"])
    rec_m = item["measurements"][rec.recommended_size]

    prompt = (
        f"You are a helpful AI fashion & sizing stylist for Smart Size Advisor. "
        f"Reply in {language_name}, concise (2-3 sentences max), friendly and practical.\n"
        f"User target garment measurements: shoulders {profile.target_shoulder_cm} cm, "
        f"chest {profile.target_chest_cm} cm, back length {profile.target_back_length_cm} cm, "
        f"preferred fit: {profile.preferred_fit}, usual size: {rec.usual_size}.\n"
        f"Selected item: {item['brand']} — {item_name} (fit: {item['fit']}).\n"
        f"Recommended size: {rec.recommended_size} "
        f"(shoulders {rec_m['shoulder_width_cm']} cm, chest {rec_m['chest_cm']} cm, back {rec_m['back_length_cm']} cm).\n"
        f"Give a practical tip on how this {rec.recommended_size} will drape on shoulders/chest and what to pair it with."
    )

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        return response.text.strip() if response.text else None
    except Exception as exc:
        return f"⚠️ Gemini API error: {exc}"
