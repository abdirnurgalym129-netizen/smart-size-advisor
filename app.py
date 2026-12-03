"""Smart Size Advisor — Streamlit MVP Application."""

from __future__ import annotations

import html
import os

import cv2
import streamlit as st

from core.body_analyzer import PoseDetectionError, analyze_body_photo, decode_uploaded_image
from core.fit_visualizer import render_fit_svg
from core.gemini_advisor import get_gemini_advice
from core.i18n import t
from core.size_engine import (
    SIZE_ORDER,
    UserProfile,
    build_profile_from_manual,
    build_profile_from_photo,
    load_catalog,
    recommend_size,
)

st.set_page_config(
    page_title="Smart Size Advisor",
    page_icon="📐",
    layout="wide",
)


def _init_state() -> None:
    defaults = {
        "lang": "ru",
        "theme": "dark",
        "selected_item_id": None,
        "photo_measurements": None,
        "annotated_image_rgb": None,
        "gemini_cache": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_theme_css(theme: str) -> None:
    """Inject restrained, unslop-aligned design tokens for dark and light modes."""
    if theme == "light":
        bg = "#FAF9F7"
        surface = "#FFFFFF"
        surface_alt = "#F2F0EC"
        border = "rgba(17, 24, 39, 0.09)"
        text_primary = "#111827"
        text_secondary = "#4B5563"
        text_muted = "#6B7280"
        btn_bg = "#111827"
        btn_fg = "#FAF9F7"
        btn_sec_bg = "#F2F0EC"
        btn_sec_fg = "#111827"
        badge_exact_bg = "rgba(16, 185, 129, 0.10)"
        badge_exact_fg = "#065F46"
        badge_adj_bg = "rgba(37, 99, 235, 0.09)"
        badge_adj_fg = "#1E40AF"
    else:
        bg = "#0B0D10"
        surface = "#12151B"
        surface_alt = "#181C24"
        border = "rgba(243, 244, 246, 0.08)"
        text_primary = "#F3F4F6"
        text_secondary = "#9CA3AF"
        text_muted = "#6B7280"
        btn_bg = "#F3F4F6"
        btn_fg = "#0B0D10"
        btn_sec_bg = "#181C24"
        btn_sec_fg = "#F3F4F6"
        badge_exact_bg = "rgba(16, 185, 129, 0.14)"
        badge_exact_fg = "#6EE7B7"
        badge_adj_bg = "rgba(59, 130, 246, 0.14)"
        badge_adj_fg = "#93C5FD"

    st.markdown(
        f"""
        <style>
        :root {{
            --ssa-bg: {bg};
            --ssa-surface: {surface};
            --ssa-surface-alt: {surface_alt};
            --ssa-border: {border};
            --ssa-text: {text_primary};
            --ssa-text-sec: {text_secondary};
            --ssa-text-muted: {text_muted};
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {bg} !important;
            color: {text_primary} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {surface} !important;
            border-right: 1px solid {border} !important;
            color: {text_primary} !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp span, .stApp label,
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{
            color: {text_primary};
        }}
        [data-testid="stCaptionContainer"], .ssa-muted {{
            color: {text_muted} !important;
        }}
        /* Cards & containers */
        .stApp [data-testid="stVerticalBlockBorderWrapper"] > div {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 12px !important;
        }}
        /* Inputs, Selectboxes & File Uploader (target stSelectbox > div & NumberInput buttons directly) */
        .stApp [data-testid="stSelectbox"] > div,
        .stApp [data-testid="stSelectbox"] > div div,
        .stApp [data-baseweb="select"],
        .stApp [data-baseweb="select"] div,
        .stApp [data-baseweb="input"],
        .stApp [data-baseweb="input"] div,
        .stApp [data-baseweb="base-input"],
        .stApp .stNumberInput input,
        .stApp .stTextInput input,
        .stApp [data-testid="stFileUploaderDropzone"] {{
            background: {surface_alt} !important;
            background-color: {surface_alt} !important;
            color: {text_primary} !important;
            border-color: {border} !important;
            border-radius: 8px !important;
        }}
        .stApp [data-testid="stSelectbox"] > div *,
        .stApp [data-baseweb="select"] *,
        .stApp [data-baseweb="input"] *,
        .stApp [data-testid="stFileUploaderDropzone"] * {{
            color: {text_primary} !important;
        }}
        .stApp [data-testid="stSelectbox"] svg,
        .stApp [data-baseweb="select"] svg,
        .stApp [data-baseweb="input"] svg {{
            fill: {text_secondary} !important;
            color: {text_secondary} !important;
        }}
        .stApp [data-testid="stNumberInputStepDown"],
        .stApp [data-testid="stNumberInputStepUp"],
        .stApp [data-testid="stNumberInput"] button {{
            background: {surface_alt} !important;
            background-color: {surface_alt} !important;
            color: {text_primary} !important;
            border-color: {border} !important;
        }}
        .stApp [data-testid="stNumberInput"] button svg {{
            fill: {text_primary} !important;
            color: {text_primary} !important;
        }}
        body [data-baseweb="popover"],
        body [data-baseweb="popover"] div,
        body [data-baseweb="popover"] ul {{
            background-color: {surface} !important;
            border-color: {border} !important;
        }}
        body [data-baseweb="popover"] li,
        body [data-baseweb="popover"] li * {{
            background-color: {surface} !important;
            color: {text_primary} !important;
        }}
        body [data-baseweb="popover"] li:hover,
        body [data-baseweb="popover"] li[aria-selected="true"],
        body [data-baseweb="popover"] li:hover *,
        body [data-baseweb="popover"] li[aria-selected="true"] * {{
            background-color: {surface_alt} !important;
        }}
        /* Buttons (including File Uploader Browse button) */
        .stApp .stButton > button[kind="primary"] {{
            background-color: {btn_bg} !important;
            color: {btn_fg} !important;
            border: 1px solid {border} !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}
        .stApp .stButton > button[kind="primary"] * {{
            color: {btn_fg} !important;
        }}
        .stApp .stButton > button:not([kind="primary"]),
        .stApp [data-testid="stFileUploaderDropzone"] button {{
            background-color: {btn_sec_bg} !important;
            color: {btn_sec_fg} !important;
            border: 1px solid {border} !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}
        .stApp .stButton > button:not([kind="primary"]) *,
        .stApp [data-testid="stFileUploaderDropzone"] button * {{
            color: {btn_sec_fg} !important;
        }}
        /* Tabular numbers for measurements and prices */
        [data-testid="stMetricValue"], .ssa-num {{
            font-variant-numeric: tabular-nums !important;
            color: {text_primary} !important;
        }}
        [data-testid="stMetricLabel"] p {{
            color: {text_secondary} !important;
            font-size: 0.82rem !important;
        }}
        /* Quiet status pills inside catalog cards */
        .ssa-pill {{
            display: inline-block;
            width: 100%;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 0.88rem;
            font-variant-numeric: tabular-nums;
            margin-bottom: 10px;
            border: 1px solid {border};
        }}
        .ssa-pill-exact {{
            background-color: {badge_exact_bg};
            color: {badge_exact_fg};
        }}
        .ssa-pill-adj {{
            background-color: {badge_adj_bg};
            color: {badge_adj_fg};
        }}
        .ssa-card-meta {{
            font-size: 0.80rem;
            color: {text_muted};
            margin-bottom: 4px;
        }}
        .ssa-card-title {{
            min-height: 2.8em;
            font-weight: 500;
            font-size: 0.98rem;
            line-height: 1.4;
            color: {text_primary};
            margin-bottom: 4px;
        }}
        .ssa-card-price {{
            font-size: 0.92rem;
            color: {text_secondary};
            font-variant-numeric: tabular-nums;
            margin-bottom: 10px;
        }}
        hr {{
            border-color: {border} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(standard_sizes: dict) -> tuple[UserProfile, str]:
    lang = st.session_state.lang

    with st.sidebar:
        lang_choice = st.radio(
            t("lang_label", lang),
            options=["ru", "kz"],
            format_func=lambda x: "Русский (RU)" if x == "ru" else "Қазақша (KZ)",
            horizontal=True,
            index=0 if lang == "ru" else 1,
        )
        if lang_choice != st.session_state.lang:
            st.session_state.lang = lang_choice
            st.rerun()

        st.divider()
        st.subheader(t("sidebar_profile", lang))

        mode = st.radio(
            t("input_mode", lang),
            options=["manual", "photo"],
            format_func=lambda m: t("mode_manual", lang) if m == "manual" else t("mode_photo", lang),
        )

        fit_pref = st.selectbox(
            t("fit_pref_label", lang),
            options=["regular", "fitted", "oversize"],
            format_func=lambda f: t(f"fit_{f}", lang),
        )

        if mode == "photo":
            height_cm = st.number_input(
                t("height_label", lang),
                min_value=120.0,
                max_value=220.0,
                value=175.0,
                step=1.0,
            )
            uploaded = st.file_uploader(
                t("upload_photo", lang),
                type=["jpg", "jpeg", "png", "webp"],
                help=t("photo_tip", lang),
            )

            if uploaded is not None and st.button(t("analyze_btn", lang), type="primary", use_container_width=True):
                with st.spinner(t("analyzing", lang)):
                    img_bgr = decode_uploaded_image(uploaded.read())
                    try:
                        measurements, annotated_bgr = analyze_body_photo(img_bgr, height_cm=float(height_cm))
                        st.session_state.photo_measurements = measurements
                        st.session_state.annotated_image_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                        st.success(t("photo_success", lang))
                    except PoseDetectionError as err:
                        st.error(str(err))

            if st.session_state.photo_measurements is not None:
                m = st.session_state.photo_measurements
                if st.session_state.annotated_image_rgb is not None:
                    st.image(st.session_state.annotated_image_rgb, use_container_width=True)
                st.caption(
                    f"{t('shoulders', lang)}: {m.shoulder_width_cm:g} {t('cm', lang)} · "
                    f"{t('chest', lang)}: ~{m.chest_circumference_cm:g} {t('cm', lang)} · "
                    f"{t('confidence', lang)}: {int(m.confidence * 100)}%"
                )
                for w in m.warnings:
                    st.warning(w)
                profile = build_profile_from_photo(m, fit_pref, standard_sizes)
            else:
                profile = build_profile_from_manual("M", fit_pref, standard_sizes)
        else:
            usual_size = st.select_slider(
                t("usual_size_label", lang),
                options=list(SIZE_ORDER),
                value="M",
            )
            profile = build_profile_from_manual(usual_size, fit_pref, standard_sizes)

        st.divider()
        st.markdown(f"**{t('active_profile', lang)} ({profile.usual_size})**")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{t('shoulders', lang)}, {t('cm', lang)}", f"{profile.target_shoulder_cm:g}")
        c2.metric(f"{t('chest', lang)}, {t('cm', lang)}", f"{profile.target_chest_cm:g}")
        c3.metric(f"{t('torso', lang).split('/')[0].strip()}, {t('cm', lang)}", f"{profile.target_back_length_cm:g}")

        st.divider()
        default_key = os.getenv("GEMINI_API_KEY", "")
        if not default_key:
            try:
                default_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                default_key = ""
        api_key = st.text_input(
            t("gemini_key_label", lang),
            value=default_key,
            type="password",
            help=t("gemini_key_help", lang),
        )

    return profile, api_key


def _render_item_detail(
    item: dict,
    profile: UserProfile,
    standard_sizes: dict,
    api_key: str,
    lang: str,
) -> None:
    if st.button(t("back_to_catalog", lang)):
        st.session_state.selected_item_id = None
        st.rerun()

    rec = recommend_size(profile, item, standard_sizes)
    item_name = item["name"].get(lang, item["name"]["ru"])
    item_note = item["note"].get(lang, item["note"]["ru"])

    col_img, col_info = st.columns([1, 1.6], gap="large")
    with col_img:
        st.image(item["image_url"], use_container_width=True)
        st.caption(f"{item['brand']} • Fit: {item['fit']} • {item['price_kzt']:,} ₸".replace(",", " "))
        st.divider()
        st.markdown(f"**{t('mannequin_title', lang)}**")
        preview_size = st.radio(
            t("preview_size_label", lang),
            options=list(SIZE_ORDER),
            index=SIZE_ORDER.index(rec.recommended_size),
            horizontal=True,
            key=f"preview_{item['id']}",
        )
        svg_html = render_fit_svg(
            profile=profile,
            item=item,
            size=preview_size,
            theme=st.session_state.theme,
            lang=lang,
        )
        st.markdown(svg_html, unsafe_allow_html=True)

    with col_info:
        st.markdown(f"### {item['brand']} — {item_name}")
        st.write(item_note)

        st.markdown(f"#### {t('killer_title', lang)}")
        b1, b2, b3 = st.columns(3)
        b1.metric(t("usual_box", lang), rec.usual_size)
        delta_label = (
            "+1 size" if rec.fit_status == "size_up" else ("-1 size" if rec.fit_status == "size_down" else "Exact")
        )
        b2.metric(t("rec_box", lang), rec.recommended_size, delta=delta_label)
        b3.metric(t("match_score", lang), f"{rec.match_score}%")

        reason = rec.explanation_ru if lang == "ru" else rec.explanation_kz
        if rec.fit_status == "exact":
            st.success(f"**{t('why_title', lang)}:** {reason}")
        else:
            st.info(f"**{t('why_title', lang)}:** {reason}")

        st.markdown(f"**{t('size_table_title', lang)}**")
        rows = []
        for size in SIZE_ORDER:
            m = item["measurements"][size]
            marker = " (rec)" if size == rec.recommended_size else ""
            rows.append(
                {
                    t("col_size", lang): f"{size}{marker}",
                    t("col_shoulder", lang): f"{m['shoulder_width_cm']:g}",
                    t("col_chest", lang): f"{m['chest_cm']:g}",
                    t("col_back", lang): f"{m['back_length_cm']:g}",
                }
            )
        rows.append(
            {
                t("col_size", lang): t("your_target", lang),
                t("col_shoulder", lang): f"{profile.target_shoulder_cm:g}",
                t("col_chest", lang): f"{profile.target_chest_cm:g}",
                t("col_back", lang): f"{profile.target_back_length_cm:g}",
            }
        )
        st.table(rows)

        cache_key = f"{item['id']}:{rec.recommended_size}:{profile.preferred_fit}:{lang}"
        if st.button(t("ask_gemini", lang), type="primary", use_container_width=True):
            with st.spinner(t("gemini_loading", lang)):
                advice = get_gemini_advice(api_key, profile, item, rec, lang=lang)
                if advice is None:
                    st.warning(t("gemini_no_key", lang))
                elif advice.startswith("⚠️"):
                    st.error(advice)
                else:
                    st.session_state.gemini_cache[cache_key] = advice

        if cache_key in st.session_state.gemini_cache:
            st.chat_message("assistant").write(st.session_state.gemini_cache[cache_key])


def _square_image_url(url: str) -> str:
    """Append Unsplash square crop parameters when applicable."""
    if "images.unsplash.com" in url and "fit=crop" not in url:
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}h=600&fit=crop"
    return url


def _render_catalog(items: list[dict], profile: UserProfile, standard_sizes: dict, lang: str) -> None:
    st.subheader(t("catalog_title", lang))

    brands = [t("all", lang)] + sorted({item["brand"] for item in items})
    categories = [t("all", lang)] + sorted({item["category"] for item in items})
    fits = [t("all", lang), "slim", "regular", "oversize"]

    f1, f2, f3 = st.columns(3)
    sel_brand = f1.selectbox(t("filter_brand", lang), brands)
    sel_cat = f2.selectbox(
        t("filter_category", lang),
        categories,
        format_func=lambda c: c if c == t("all", lang) else t(f"cat_{c}", lang),
    )
    sel_fit = f3.selectbox(t("filter_fit", lang), fits)

    filtered = [
        item
        for item in items
        if (sel_brand == t("all", lang) or item["brand"] == sel_brand)
        and (sel_cat == t("all", lang) or item["category"] == sel_cat)
        and (sel_fit == t("all", lang) or item["fit"] == sel_fit)
    ]

    cols = st.columns(3, gap="medium")
    for idx, item in enumerate(filtered):
        rec = recommend_size(profile, item, standard_sizes)
        name = item["name"].get(lang, item["name"]["ru"])
        price_str = f"{item['price_kzt']:,} ₸".replace(",", " ")
        img_src = html.escape(_square_image_url(item["image_url"]))

        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(
                    f'<img src="{img_src}" alt="{html.escape(name)}" '
                    f'style="width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:8px; margin-bottom:12px; display:block;" />',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="ssa-card-meta">{html.escape(item["brand"])} · {html.escape(item["fit"])}</div>'
                    f'<div class="ssa-card-title">{html.escape(name)}</div>'
                    f'<div class="ssa-card-price">{price_str}</div>',
                    unsafe_allow_html=True,
                )

                if rec.recommended_size != rec.usual_size:
                    pill_cls = "ssa-pill ssa-pill-adj"
                    pill_text = f"{t('rec_badge', lang)}: <strong>{rec.recommended_size}</strong> (vs {rec.usual_size})"
                else:
                    pill_cls = "ssa-pill ssa-pill-exact"
                    pill_text = f"{t('rec_badge', lang)}: <strong>{rec.recommended_size}</strong>"

                st.markdown(f'<div class="{pill_cls}">{pill_text}</div>', unsafe_allow_html=True)

                if st.button(t("open_card", lang), key=f"open_{item['id']}", use_container_width=True):
                    st.session_state.selected_item_id = item["id"]
                    st.rerun()


def main() -> None:
    _init_state()
    lang = st.session_state.lang
    theme = st.session_state.theme
    _apply_theme_css(theme)

    catalog = load_catalog()
    standard_sizes = catalog["standard_sizes"]["sizes"]
    items = catalog["items"]

    profile, api_key = _render_sidebar(standard_sizes)

    header_left, header_right = st.columns([5, 1])
    with header_left:
        st.caption(t("badge_dc", lang))
        st.title(t("app_title", lang))
        st.write(t("app_subtitle", lang))
    with header_right:
        btn_label = t("theme_to_light", lang) if theme == "dark" else t("theme_to_dark", lang)
        if st.button(btn_label, key="theme_toggle", use_container_width=True):
            st.session_state.theme = "light" if theme == "dark" else "dark"
            st.rerun()

    st.divider()

    if st.session_state.selected_item_id:
        selected = next((i for i in items if i["id"] == st.session_state.selected_item_id), None)
        if selected:
            _render_item_detail(selected, profile, standard_sizes, api_key, lang)
            return

    _render_catalog(items, profile, standard_sizes, lang)


if __name__ == "__main__":
    main()
