"""
app.py — 스톡사진(Adobe Stock 등) 심사 기준 자동보정 스튜디오

실행:  streamlit run app.py

2026-12-25 최신 기능 동기화 (피클 미니앱 `스톡사진 스튜디오` v4 기준)
  · 5사 공식 규격 판정: 어도비 스톡 · 셔터스톡 · 미리캔버스 · 크라우드픽 + 통로이미지(CP)
  · 실사 사진 / AI 생성 이미지 모드 토글 — AI 모드에서는 어도비·미리캔버스만 제출 가능,
    셔터스톡·크라우드픽·통로이미지 자동 차단(제출 금지), AI 체크리스트 6항·금지어 경고·
    JPEG XMP AI 표기·투명 PNG 알파 보존
  · 100% 등배 384px 타일 16개 초점 실측 · 평탄부 노이즈 · RGB 클리핑 ·
    화소 대비 용량(bit/px) 오탐 방지(20MP 이상 고화소 원본은 경고 제외)
  · 카테고리·주제 힌트(굿즈·일러스트·동물·식물 포함 — 단서가 없으면 추측하지 않음)
  · 통로이미지 AI 기준 상충(공식 가이드 금지 vs 약관 조항) 주의 안내

보안 패치 유지: F-03(서버 경로 입력 없음) · F-05(화소·용량·장수 상한) ·
F-07(devcontainer CORS/XSRF) · F-10(예외 원문·경로 미노출) · F-13(zip 미커밋)
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import logging
import os
import re
import time
import warnings
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
import streamlit as st

import stock_engine as se
import gemini_stock as gs

# ---------------------------------------------------------------------------
# 업로드 · 이미지 안전장치
# ---------------------------------------------------------------------------
# 압축 폭탄(작은 파일이 수십억 화소로 풀리는 이미지)을 Pillow 단계에서 막습니다.
MAX_IMAGE_PIXELS = 50_000_000            # 5천만 화소(약 8K×6K) — 이 이상은 열지 않음
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Pillow 버전에 따라 예외 클래스 이름이 다를 수 있어 안전하게 잡아 둡니다.
_PIL_BOMB_ERROR = getattr(Image, "DecompressionBombError", OSError)
_PIL_BOMB_WARNING = getattr(Image, "DecompressionBombWarning", UserWarning)

MAX_UPLOAD_FILES = 20                    # 한 번에 처리할 수 있는 사진 수
MAX_UPLOAD_FILE_MB = 30                  # 사진 1장 최대 용량
MAX_UPLOAD_TOTAL_MB = 200                # 한 번의 업로드 전체 최대 용량

LOG = logging.getLogger("stock_photo_studio")

# ---------------------------------------------------------------------------
# 페이지 설정
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="스톡사진 심사 통과 자동보정 스튜디오",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded",
)

STATUS_ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️"}
VERDICT_COLOR = {"pass": "#1a7f37", "caution": "#9a6700", "warn": "#bf6d00", "fail": "#cf222e"}

META_FIELDS = ("titleEn", "descEn", "kwEn", "titleKo", "descKo", "kwKo")


# ---------------------------------------------------------------------------
# 공용 헬퍼
# ---------------------------------------------------------------------------
def img_block(image: Image.Image, caption: Optional[str] = None) -> None:
    """Streamlit 버전 차이를 흡수해서 폭 맞춤 이미지를 그립니다."""
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:  # 구버전 streamlit (width 문자열 미지원)
        st.image(image, caption=caption, use_container_width=True)


def df_block(df, **kwargs) -> None:
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:  # 구버전 streamlit
        st.dataframe(df, use_container_width=True, **kwargs)


def digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def human_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def validate_upload(name: str, data: bytes, index: int = 1) -> Optional[str]:
    """업로드 파일 1장을 검사합니다. 문제가 있으면 사용자용 안내 문구, 없으면 None.

    서버 파일 경로나 예외 원문은 돌려주지 않고, 원인만 짧게 알려 줍니다(F-10).
    """
    if not data:
        return f"{index}번째 파일 `{name}` 이(가) 비어 있습니다. 다른 파일을 선택해 주세요."
    if len(data) > MAX_UPLOAD_FILE_MB * 1024 * 1024:
        return (f"`{name}` 은(는) {human_mb(len(data))} 로 장당 제한 "
                f"({MAX_UPLOAD_FILE_MB}MB)을 넘습니다. 사진을 줄여서 다시 올려 주세요.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _PIL_BOMB_WARNING)
            with Image.open(io.BytesIO(data)) as probe:
                width, height = probe.size
    except _PIL_BOMB_ERROR:
        return (f"`{name}` 은(는) 해상도가 지나치게 큽니다. "
                f"최대 {MAX_IMAGE_PIXELS // 1_000_000}백만 화소까지 처리할 수 있습니다.")
    except Exception:  # noqa: BLE001 — 손상·미지원 파일
        return (f"`{name}` 을(를) 열 수 없습니다. "
                "지원하지 않는 형식이거나 파일이 손상되었을 수 있습니다.")
    if width * height > MAX_IMAGE_PIXELS:
        return (f"`{name}` 은(는) {width}×{height} ({width * height / 1_000_000:.1f}MP) 로 "
                f"허용 해상도({MAX_IMAGE_PIXELS // 1_000_000}백만 화소)를 넘습니다. 줄여서 다시 올려 주세요.")
    return None


def validate_upload_set(files: List[Any]) -> Optional[str]:
    """한 번에 올린 파일 묶음의 개수·총 용량을 검사합니다."""
    if len(files) > MAX_UPLOAD_FILES:
        return (f"한 번에 최대 {MAX_UPLOAD_FILES}장까지 처리할 수 있습니다. "
                f"현재 {len(files)}장이 선택되었습니다. 나눠서 올려 주세요.")
    total = sum(len(f.getvalue()) for f in files)
    if total > MAX_UPLOAD_TOTAL_MB * 1024 * 1024:
        return (f"전체 용량 {human_mb(total)} 이(가) 한 번에 처리할 수 있는 "
                f"{MAX_UPLOAD_TOTAL_MB}MB 를 넘습니다. 나눠서 올려 주세요.")
    return None


@st.cache_data(show_spinner=False, max_entries=8)
def cached_analyze(data: bytes, name: str, to_srgb: bool) -> Dict[str, Any]:
    """진단 결과만 캐싱합니다(PIL 이미지는 매번 새로 디코드 — 대용량 사진 메모리 보호)."""
    result = se.analyze(io.BytesIO(data), filename=name, source_size_bytes=len(data),
                        to_srgb=to_srgb, asset_type="photo")
    return {
        "info": {k: v for k, v in result["info"].items() if k not in ("icc_profile", "exif_bytes")},
        "metrics": result["metrics"],
        "report": result["report"],
        "focus": result["focus"],
        "quality": result["quality"],
        "specs": result["specs"],
    }


def open_display(data: bytes, to_srgb: bool) -> Image.Image:
    """표시용 이미지(원본). EXIF 회전·sRGB 변환을 적용합니다."""
    img, info = se.load_image(io.BytesIO(data))
    if to_srgb and info.get("icc_profile"):
        img = se.convert_to_srgb(img, info.get("icc_profile"))
    return img


def _saturation_mean(img: Image.Image) -> float:
    arr = np.asarray(img, dtype=np.float32)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 1.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    val = round(float(sat.mean()), 4)
    del arr, mx, mn, sat
    return val


@st.cache_data(show_spinner=False, max_entries=12)
def cached_enhance(data: bytes, params_key: Tuple[Tuple[str, float], ...],
                   quality: int, subsampling: int, to_srgb: bool,
                   keep_metadata: bool, strip_location: bool) -> Dict[str, Any]:
    """보정 결과를 JPEG 바이트로만 캐싱합니다."""
    img, info = se.load_image(io.BytesIO(data))
    if to_srgb and info.get("icc_profile"):
        img = se.convert_to_srgb(img, info.get("icc_profile"))
    params = dict(params_key)
    out = se.enhance(img, params, guard=True)

    exif = info.get("exif_bytes") if keep_metadata else None
    if keep_metadata and strip_location:
        exif = se.strip_gps(exif)
    icc = None if (to_srgb or not keep_metadata) else info.get("icc_profile")
    jpeg = se.jpeg_bytes(out["image"], quality=quality, subsampling=subsampling,
                         exif_bytes=exif, icc_bytes=icc, keep_metadata=keep_metadata)
    return {
        "jpeg": jpeg,
        "params": out["params"],
        "stats": {**out["stats"], "saturation_mean": _saturation_mean(out["image"])},
    }


@st.cache_data(show_spinner=False, max_entries=6)
def cached_enhance_png(data: bytes, params_key: Tuple[Tuple[str, float], ...], to_srgb: bool) -> Dict[str, Any]:
    """AI 모드 투명 PNG — 보정은 흰 배경 합성본에 적용하고, 원본 알파를 다시 붙여 PNG로 저장합니다."""
    img, info = se.load_image(io.BytesIO(data))
    if to_srgb and info.get("icc_profile"):
        img = se.convert_to_srgb(img, info.get("icc_profile"))
    out = se.enhance(img, dict(params_key), guard=True)
    rgba = out["image"].convert("RGBA")
    alpha = se.extract_alpha(io.BytesIO(data))
    if alpha is not None:
        if alpha.size != rgba.size:
            alpha = alpha.resize(rgba.size, Image.LANCZOS)
        rgba.putalpha(alpha)
    png = se.png_bytes(rgba)
    return {
        "png": png,
        "params": out["params"],
        "stats": {**out["stats"], "saturation_mean": _saturation_mean(out["image"])},
    }


@st.cache_data(show_spinner=False, max_entries=12)
def cached_strip_metadata_only(data: bytes, quality: int, subsampling: int, to_srgb: bool) -> bytes:
    """보정 없이 메타데이터(EXIF·GPS·촬영정보)만 완전히 삭제한 JPEG 바이트를 반환합니다."""
    img, info = se.load_image(io.BytesIO(data))
    if to_srgb and info.get("icc_profile"):
        img = se.convert_to_srgb(img, info.get("icc_profile"))
    return se.jpeg_bytes(img, quality=quality, subsampling=subsampling,
                         exif_bytes=None, icc_bytes=None, keep_metadata=False)


def check_table(report: Dict[str, Any]) -> List[Dict[str, str]]:
    rows = []
    for c in report["checks"]:
        rows.append({
            "상태": f"{STATUS_ICON[c['severity']]} {c['status']}",
            "점검 항목": c["label"],
            "측정값": c["value"],
            "조치 / 안내": c["advice"] or "-",
        })
    return rows


def spec_table(specs: Dict[str, Any]) -> List[Dict[str, str]]:
    rows = []
    for r in specs["rows"]:
        rows.append({
            "약자": r["abbr"],
            "사이트": r["name"],
            "규격": r["line"],
            "판정": f"{STATUS_ICON.get(r['state'], '')} {r['label']}",
            "확인 / 안내": r["why"] or "-",
        })
    return rows


def report_markdown(name: str, metrics: Dict[str, Any], report: Dict[str, Any],
                    params: Optional[Dict[str, float]] = None,
                    post: Optional[Dict[str, Any]] = None,
                    focus: Optional[Dict[str, Any]] = None,
                    specs: Optional[Dict[str, Any]] = None,
                    asset_type: str = "photo") -> str:
    lines = [f"# 스톡 심사 사전 진단 리포트 — {name}", "",
             f"- 생성: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"- 사진 유형: {'AI 생성 이미지' if asset_type == 'ai' else '실사 사진'}",
             f"- 종합 점수: **{report['score']}/100** ({report['verdict_ko']})",
             f"- 해상도: {metrics['width']}×{metrics['height']} ({metrics['megapixels']:.2f} MP, {metrics['aspect_label']}, {metrics['orientation']})",
             f"- 하이라이트 날아감: {metrics['highlight_clip_pct']}% / 암부 뭉개짐: {metrics['shadow_clip_pct']}%",
             f"- 선명도: {metrics['sharpness_score']}/100 (Laplacian σ {metrics['laplacian_sigma']})",
             f"- 노이즈: {metrics['noise_score']}/100 (휘도 σ {round(metrics['noise_sigma'] * 255, 2)})",
             ""]
    if focus:
        lines += [f"- 100% 등배 초점: Lap p90 {focus['lap_p90']} · Sobel p90 {focus['sobel_p90']} · "
                  f"선명 타일 {round(focus['sharp_frac'] * 100)}% · 판정 {focus['focus_state']}",
                  f"- 평탄부 노이즈 σ: {focus.get('noise_sigma')} · RGB 클리핑 상단 {focus['hi_rgb_pct']}% / 하단 {focus['lo_rgb_pct']}%", ""]
    if post:
        lines += [f"- 보정 후 하이라이트 {post['highlight_clip_pct']}% / 암부 {post['shadow_clip_pct']}%", ""]
    lines += ["## 점검 결과", "", "| 상태 | 항목 | 측정값 | 조치 |", "|---|---|---|---|"]
    for c in report["checks"]:
        lines.append(f"| {c['status']} | {c['label']} | {c['value']} | {c['advice'] or '-'} |")
    if specs:
        lines += ["", "## 5사 규격 판정", "", "| 사이트 | 규격 | 판정 | 안내 |", "|---|---|---|---|"]
        for r in specs["rows"]:
            lines.append(f"| {r['name']} | {r['line']} | {r['label']} | {r['why'] or '-'} |")
        lines.append("")
        lines.append(f"**{specs['summary']}**")
    if params:
        lines += ["", "## 적용한 보정값", "", "| 파라미터 | 값 |", "|---|---|"]
        for k, v in params.items():
            lines.append(f"| {k} | {v} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 메타데이터 상태 헬퍼 (위젯 key = m_{필드}_{사진해시})
# ---------------------------------------------------------------------------
def ensure_meta_state(h: str) -> None:
    for k in META_FIELDS:
        st.session_state.setdefault(f"m_{k}_{h}", "")
    st.session_state.setdefault(f"m_cat_{h}", "")
    st.session_state.setdefault(f"m_adobe_cat_{h}", "")
    st.session_state.setdefault(f"m_hint_{h}", "")


def meta_from_state(h: str) -> Dict[str, Any]:
    return {
        "titleEn": str(st.session_state.get(f"m_titleEn_{h}", "")).strip(),
        "descEn": str(st.session_state.get(f"m_descEn_{h}", "")).strip(),
        "kwEn": se.uniq_kw(st.session_state.get(f"m_kwEn_{h}", "")),
        "titleKo": str(st.session_state.get(f"m_titleKo_{h}", "")).strip(),
        "descKo": str(st.session_state.get(f"m_descKo_{h}", "")).strip(),
        "kwKo": se.uniq_kw(st.session_state.get(f"m_kwKo_{h}", "")),
    }


def meta_has_content(meta: Dict[str, Any], include_ko: bool = False) -> bool:
    keys = ("titleEn", "descEn", "kwEn") + (("titleKo", "descKo", "kwKo") if include_ko else ())
    return any(bool(meta.get(k)) for k in keys)


def attach_metadata(jpeg: bytes, meta: Dict[str, Any], asset_type: str, ai_tool: str = "",
                    include_ko: bool = False) -> bytes:
    """JPEG에 XMP·IPTC(제목·설명·키워드)를 넣고, AI 모드면 AI 생성 표시를 함께 넣습니다.

    기존 EXIF·GPS·옛 XMP는 버리고 새로 만든 세그먼트만 붙입니다.
    """
    has_fields = meta_has_content(meta, include_ko)
    if asset_type != "ai" and not has_fields:
        return jpeg
    ai = {"tool": ai_tool} if asset_type == "ai" else None
    xmp = se.build_xmp(meta, include_ko=include_ko, ai=ai)
    iptc = se.build_iptc(meta, include_ko=include_ko) if has_fields else None
    return se.inject_jpeg_metadata(jpeg, xmp, iptc)


def ai_checklist_missing() -> List[str]:
    return [c["short"] for c in se.AI_CHECKS if not st.session_state.get(f"ai_chk_{c['key']}", False)]


def build_report(metrics: Dict[str, Any], name: str, asset_type: str, focus: Optional[Dict[str, Any]],
                 quality: Optional[Dict[str, Any]], specs: Optional[Dict[str, Any]],
                 ai_missing: Optional[List[str]] = None, ai_warning_groups: int = 0,
                 has_alpha: bool = False) -> Dict[str, Any]:
    return se.evaluate_preflight(metrics, name, asset_type=asset_type, focus=focus, quality=quality,
                                 specs=specs, ai_missing=ai_missing, ai_warning_groups=ai_warning_groups,
                                 has_alpha=has_alpha)


def csv_row(out_name: str, meta: Dict[str, Any], cat_key: str, adobe_cat: str = "") -> Dict[str, Any]:
    cat = se.CATEGORY_HINT_MAP.get(cat_key or "")
    return {
        "filename": out_name,
        "title": meta["titleEn"] or meta["titleKo"],
        "description": meta["descEn"] or meta["descKo"] or meta["titleEn"] or meta["titleKo"],
        "title_ko": meta["titleKo"] or meta["titleEn"],
        "description_ko": meta["descKo"] or meta["descEn"],
        "keywords": meta["kwEn"][:30],
        "keywords_ko": meta["kwKo"],
        "category": (cat["adobe_name"] if cat else "") or adobe_cat,
        "category_ko": cat["ko"] if cat else "",
        "shutter_category": cat["shutter"] if cat else "",
    }


def _cat_label(k: str) -> str:
    if not k:
        return "선택 안 함"
    return se.CATEGORY_HINT_MAP.get(k, {}).get("ko", k)


def _on_draft_click(h: str, name: str, metrics: Dict[str, Any], asset_type: str) -> None:
    """'초안 채우기' 콜백 — 위젯이 만들어지기 전에 상태를 바꿔야 해서 on_click 으로 돌립니다."""
    hint = str(st.session_state.get(f"m_hint_{h}", "") or "")
    fallback = str(st.session_state.get(f"m_cat_{h}", "") or "")
    draft = se.draft_metadata(name, metrics, hint, asset_type, fallback_cat=fallback)
    if draft.get("needs_category"):
        st.session_state[f"draft_msg_{h}"] = "need_cat"
        return
    st.session_state[f"draft_msg_{h}"] = "ok:" + draft["category_ko"]
    for k in ("titleEn", "descEn", "titleKo", "descKo"):
        st.session_state[f"m_{k}_{h}"] = draft[k]
    st.session_state[f"m_kwEn_{h}"] = ", ".join(draft["kwEn"])
    st.session_state[f"m_kwKo_{h}"] = ", ".join(draft["kwKo"])
    st.session_state[f"m_cat_{h}"] = draft["cat"]
    st.session_state[f"m_adobe_cat_{h}"] = draft["category"]


def _gemini_meta_fill(h: str, gres: Dict[str, Any]) -> None:
    st.session_state[f"m_titleEn_{h}"] = gres.get("title_en", "")
    st.session_state[f"m_descEn_{h}"] = gres.get("description_en", "")
    st.session_state[f"m_kwEn_{h}"] = ", ".join(gres.get("keywords_en", []))
    st.session_state[f"m_titleKo_{h}"] = gres.get("title_ko", "")
    st.session_state[f"m_descKo_{h}"] = ""
    st.session_state[f"m_kwKo_{h}"] = ""
    catname = gres.get("category", "")
    if catname:
        st.session_state[f"m_adobe_cat_{h}"] = catname
        for c in se.CATEGORY_HINTS:
            if c["adobe_name"] == catname:
                st.session_state[f"m_cat_{h}"] = c["key"]
                break


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------
def _apply_preset_values(preset_key: str) -> None:
    """프리셋 값을 슬라이더 상태에 채워 넣습니다(콜백에서만 호출 → 위젯 재생성 안전)."""
    for k, v in se.preset_params(preset_key, guard=True).items():
        st.session_state[f"ft_{k}"] = float(v)


def _on_preset_change() -> None:
    picked = st.session_state.get("preset_widget", se.PRESET_ORDER[0])
    st.session_state["preset_key"] = picked
    _apply_preset_values(picked)


def _reset_to_preset() -> None:
    _apply_preset_values(st.session_state.get("preset_key", se.PRESET_ORDER[0]))


if not any(k.startswith("ft_") for k in st.session_state):
    _apply_preset_values(st.session_state.get("preset_key", se.PRESET_ORDER[0]))

with st.sidebar:
    st.markdown("### 📸 스톡 심사 통과 스튜디오")
    st.caption("어도비 스톡 · 셔터스톡 · 미리캔버스 · 크라우드픽 · 통로이미지 심사 기준에 맞춰 진단하고, "
               "과보정 없이 상업용으로 다듬습니다.")

    st.markdown("#### 🖼️ 사진 유형")
    st.radio(
        "사진 유형",
        ["실사 사진", "AI 생성 이미지"],
        horizontal=True,
        key="asset_mode_widget",
        label_visibility="collapsed",
        help="AI 생성 이미지 모드에서는 어도비 스톡·미리캔버스만 제출할 수 있고 "
             "셔터스톡·크라우드픽·통로이미지는 자동 차단(제출 금지)됩니다.",
    )
    asset_type = "ai" if str(st.session_state.get("asset_mode_widget", "실사 사진")).startswith("AI") else "photo"
    if asset_type == "ai":
        st.caption("✨ AI 모드: **어도비 스톡 · 미리캔버스** 전용 — 셔터스톡·크라우드픽·통로이미지 자동 차단")
    else:
        st.caption("📷 실사 사진 모드: 5사 규격 판정")

    with st.expander("🔑 Gemini AI (선택)", expanded=False):
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza... (없어도 모든 기능 동작)",
            help="https://aistudio.google.com/app/apikey 에서 무료 발급. "
                 "리스크 점검·제목·키워드·카테고리 자동 생성에만 사용됩니다.",
        )
        model = st.text_input("모델", value=gs.DEFAULT_MODEL,
                              help="모델이 없으면 자동으로 다른 모델을 시도합니다.")
        if st.button("연결 테스트", key="test_gemini"):
            with st.spinner("확인 중..."):
                res = gs.test_connection(api_key, model)
            if res.get("ok"):
                st.success(f"정상 ({res['model_used']})")
            else:
                st.error(res.get("error", "실패"))
        st.caption("키가 없어도 진단·보정·ZIP·CSV(직접 입력·힌트 초안) 모두 정상 작동합니다.")

    st.markdown("---")
    st.markdown("#### 🎨 스톡 전용 프리셋")
    st.selectbox(
        "프리셋 선택",
        options=se.PRESET_ORDER,
        format_func=lambda k: f"{se.PRESETS[k]['label']} — {se.PRESETS[k]['label_ko']}",
        key="preset_widget",
        on_change=_on_preset_change,
    )
    preset_key = st.session_state.get("preset_widget", se.PRESET_ORDER[0])
    st.session_state["preset_key"] = preset_key
    st.caption(se.PRESETS[preset_key]["desc"])
    auto_tune = st.checkbox("사진 상태에 맞춰 자동 튜닝", value=True,
                            help="측정한 노출·클리핑·선명도·노이즈 지표에 맞춰 프리셋 값을 자동으로 조정합니다. "
                                 "슬라이더를 직접 움직이면 그 값이 우선합니다.")

    with st.expander("🛠️ 세부 미세조정 (스톡 안전 범위)", expanded=False):
        specs_ui = [
            ("wb_strength", "자동 화이트밸런스 강도", 0.05, "회색 세계 가정으로 중립화합니다. 1.0 = 강하게 중립."),
            ("exposure", "노출 (EV)", 0.01, "±0.4EV 이내. 스톡은 과노출 반려가 가장 흔합니다."),
            ("highlight_protect", "하이라이트 보호", 0.05, "밝은 영역을 부드럽게 눌러 날아감을 막습니다."),
            ("shadow_lift", "암부 리프트", 0.05, "어두운 디테일 복원. 올리면 노이즈도 같이 살아납니다."),
            ("contrast", "대비 (S자 커브)", 0.01, "0과 1을 고정하는 S커브라 새로운 클리핑을 만들지 않습니다."),
            ("vibrance", "생동감 (Vibrance)", 0.02, "저채도 픽셀 위주로만 올려 과채도를 피합니다."),
            ("saturation_cap", "채도 상한", 0.01, "이 채도를 넘는 픽셀은 자동으로 눌러줍니다."),
            ("chroma_nr", "크로마 노이즈 억제", 0.05, "색 노이즈만 부드럽게. 휘도 디테일은 보존합니다."),
            ("sharpen", "안전 샤프닝", 0.02, "휘도만, 강한 엣지는 건너뛰는 할로 방지 샤프닝."),
            ("sharpen_threshold", "샤프닝 엣지 임계값", 0.005, "높을수록 엣지에서 샤프닝을 덜 합니다."),
            ("warmth", "색온도 미세 조정", 0.002, "+ 따뜻하게 / − 차갑게 (아주 미세하게만)."),
            ("black_point", "블랙 포인트", 0.001, "살짝 올려 검정을 정돈합니다."),
        ]
        for key, label, step, help_text in specs_ui:
            lo, hi = se.GUARD_RANGES[key]
            st.slider(label, float(lo), float(hi), step=float(step),
                      key=f"ft_{key}", help=help_text)
        st.button("프리셋 값으로 되돌리기", on_click=_reset_to_preset)

    with st.expander("💾 출력 설정", expanded=True):
        quality = st.slider("JPEG 품질", 95, 98, 96,
                            help="스톡 제출 권장 95~98. subsampling 0(4:4:4)과 함께 씁니다.")
        subsampling_label = st.selectbox(
            "색상 서브샘플링", ["4:4:4 (최고 품질)", "4:2:2", "4:2:0 (용량 작음)"], index=0)
        subsampling = {"4:4:4 (최고 품질)": 0, "4:2:2": 1, "4:2:0 (용량 작음)": 2}[subsampling_label]
        meta_label = st.selectbox("메타데이터(EXIF)", ["모두 제거", "촬영정보 유지 (GPS 제거)", "모두 유지"], index=0,
                                  help="개인정보·위치(GPS)·카메라 촬영정보를 모두 지우고 저장하려면 '모두 제거'를 선택하세요. "
                                       "제목·키워드 XMP·IPTC는 아래 설정으로 별도로 넣습니다.")
        keep_metadata = meta_label != "모두 제거"
        strip_location = meta_label == "촬영정보 유지 (GPS 제거)"
        to_srgb = st.checkbox("색공간을 sRGB 로 변환", value=True,
                              help="CMYK·AdobeRGB 등 비 sRGB 프로필을 sRGB 로 변환합니다(스톡 표준).")
        include_ko = st.checkbox("XMP·IPTC에 한글 제목·설명도 함께 삽입", value=False, key="xmp_include_ko",
                                 help="미리캔버스·크라우드픽·통로이미지용 — XMP xml:lang=\"ko-KR\" 로 들어갑니다.")


# 현재 슬라이더 값 → 파라미터
current_params: Dict[str, float] = {}
for _k in se.PARAM_RANGES:
    current_params[_k] = float(st.session_state.get(f"ft_{_k}", se.DEFAULTS[_k]))
current_params = se.sanitize_params(current_params, guard=True)
params_key: Tuple[Tuple[str, float], ...] = tuple(sorted((k, round(v, 5)) for k, v in current_params.items()))


def resolve_params(metrics: Dict[str, Any]) -> Dict[str, float]:
    """자동 튜닝과 사용자 슬라이더 중 무엇을 쓸지 결정합니다.

    슬라이더가 프리셋 기본값 그대로면 → 사진 지표에 맞춘 자동 튜닝
    슬라이더를 직접 만졌으면      → 사용자가 정한 값(존중)
    """
    preset_defaults = tuple(sorted((k, round(v, 5)) for k, v in se.preset_params(preset_key).items()))
    if auto_tune and params_key == preset_defaults:
        return se.auto_tune(metrics, preset_key, guard=True)
    return current_params


# ---------------------------------------------------------------------------
# 헤더
# ---------------------------------------------------------------------------
st.title("📸 스톡사진 심사 통과 자동보정 스튜디오")
st.caption("어도비 스톡 · 셔터스톡 · 미리캔버스 · 크라우드픽 · 통로이미지 **5사 규격 사전 진단** + "
           "**100% 등배 초점 실측** + **과보정 방지 보정 엔진** + **AI 생성 이미지 모드** + **CSV 내보내기**. "
           "Gemini API 키 없이도 진단·보정·일괄처리·CSV 가 100% 동작합니다.")

tab_single, tab_batch, tab_help = st.tabs(["🔍 단일 사진 정밀 진단 · 보정", "🗂️ 다중 파일 일괄 보정", "📚 스톡 기준 · 사용법"])

# ===========================================================================
# TAB 1 — 단일 사진
# ===========================================================================
with tab_single:
    up = st.file_uploader("사진을 선택하세요 (JPG · PNG · HEIC · TIFF · 최대 "
                          f"{MAX_UPLOAD_FILE_MB}MB / {MAX_IMAGE_PIXELS // 1_000_000}백만 화소)",
                          type=["jpg", "jpeg", "png", "heic", "heif", "tif", "tiff", "webp", "bmp"],
                          key="single_upload")

    single_problem = validate_upload(up.name, up.getvalue()) if up else None

    if not up:
        if asset_type == "ai":
            st.info("✨ **AI 생성 이미지 모드** — AI 생성 원본(PNG·JPEG)을 올리면 **① AI 전용 체크리스트·금지어 검사 → "
                    "② 100% 확대 아티팩트 점검 → ③ 어도비 스톡·미리캔버스 제출 판정(2곳)** 순서로 진행됩니다. "
                    "셔터스톡·크라우드픽·통로이미지는 자동 차단됩니다.")
        else:
            st.info("사진을 올리면 **① 심사 사전 진단(100% 등배 초점·5사 규격·bit/px) → ② 프리셋 보정 → "
                    "③ Before/After 비교 → ④ 메타데이터·CSV 내보내기** 순서로 진행됩니다.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**① Pre-flight 진단**")
            st.write("5사 규격 판정, 100% 등배 384px 타일 16개 초점 실측, 평탄부 노이즈, RGB 클리핑, "
                     "bit/px 화질 위험(20MP↑ 제외), 하이라이트/암부 %, Laplacian 선명도까지 로컬에서 정량 측정합니다.")
        with c2:
            st.markdown("**② 과보정 방지 보정**")
            st.write("스톡 전용 프리셋 5종. 채도 상한·할로 방지 샤프닝·하이라이트 보호로 "
                     "디자이너가 2차 편집하기 좋은 상태를 만듭니다.")
        with c3:
            st.markdown("**③ 메타데이터 & CSV**")
            st.write("주제 힌트·카테고리로 초안을 만들고, Gemini 키가 있으면 영문 제목·키워드·IP 리스크를 자동 생성합니다. "
                     "Adobe Stock · Shutterstock · 한글(3사 공통) CSV 로 내보냅니다.")
    elif single_problem:
        st.error(single_problem)
    else:
        data = up.getvalue()
        name = up.name
        h = digest(data)
        ensure_meta_state(h)

        with st.spinner("심사 사전 진단 중... (100% 등배 초점 실측 포함)"):
            ana = cached_analyze(data, name, to_srgb)
        img = open_display(data, to_srgb)
        metrics = ana["metrics"]
        info = ana["info"]
        focus = ana["focus"]
        bitpx = ana["quality"]
        has_alpha = bool(info.get("has_alpha"))
        # 규격 판정은 사진 유형(AI 모드)에 따라 달라지므로 현재 모드로 다시 계산합니다.
        specs = se.evaluate_site_specs(se.dims_from(metrics["width"], metrics["height"], len(data)),
                                       asset_type, has_alpha=has_alpha)
        will_png = asset_type == "ai" and has_alpha
        out_name = se.stock_filename(name, ext=".png" if will_png else ".jpg")

        # ---- AI 모드 전용 입력 (진단 점수에 반영되므로 리포트보다 먼저) ----
        if asset_type == "ai":
            st.warning("✨ **AI 생성 이미지 모드** — 제출 가능 사이트는 **어도비 스톡 · 미리캔버스** 2곳뿐입니다. "
                       "셔터스톡·크라우드픽·통로이미지는 AI 생성물 제출 금지로 **자동 차단(제출 금지)** 됩니다.")
            with st.expander("✅ AI 전용 체크리스트 6항 — 모두 확인해야 감점이 없습니다", expanded=True):
                for c in se.AI_CHECKS:
                    st.checkbox(c["t"], key=f"ai_chk_{c['key']}", help=c["d"])
            ac1, ac2 = st.columns(2)
            ac1.selectbox("AI 생성 툴", se.AI_TOOLS, key="ai_tool_widget",
                          help="관리 기록·소명 자료로 쓰입니다. XMP의 photoshop:Instructions에도 기록됩니다.")
            ac2.text_input("모델·버전 (선택)", key="ai_model_widget", placeholder="예: Midjourney v6.1")

        meta_now = meta_from_state(h)
        ai_warn = se.scan_ai_meta(meta_now) if asset_type == "ai" else []
        ai_missing = ai_checklist_missing() if asset_type == "ai" else None
        report = build_report(metrics, name, asset_type, focus, bitpx, specs,
                              ai_missing=ai_missing, ai_warning_groups=len(ai_warn), has_alpha=has_alpha)

        # ---- 요약 카드 ----
        st.markdown(f"### 🔍 `{name}` 진단 결과"
                    + ("  ·  ✨ AI 생성 이미지" if asset_type == "ai" else ""))
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("심사 준비 점수", f"{report['score']}/100",
                  delta={"pass": "통과권", "caution": "거의 통과", "warn": "손볼 곳 있음", "fail": "반려 위험"}[report["verdict"]],
                  delta_color="normal" if report["verdict"] in ("pass", "caution") else "inverse")
        k2.metric("해상도", f"{metrics['megapixels']:.1f} MP", f"{metrics['width']}×{metrics['height']} {metrics['aspect_label']}")
        k3.metric("하이라이트 날아감", f"{metrics['highlight_clip_pct']:.2f}%", "권장 2% 이하",
                  delta_color="off")
        k4.metric("암부 뭉개짐", f"{metrics['shadow_clip_pct']:.2f}%", "권장 8% 이하", delta_color="off")
        k5.metric("선명도 / 깨끗함", f"{metrics['sharpness_score']} / {metrics['noise_score']}", "100점 만점", delta_color="off")

        color = VERDICT_COLOR[report["verdict"]]
        st.markdown(
            f"<div style='padding:10px 14px;border-left:6px solid {color};background:{color}14;border-radius:6px'>"
            f"<b style='color:{color}'>{report['verdict_ko']}</b> — "
            f"통과 {report['counts']['pass']} · 주의 {report['counts']['warn']} · 위험 {report['counts']['fail']}"
            f"</div>", unsafe_allow_html=True)

        with st.expander("📋 점검 항목 전체 보기 (스톡 심사 체크리스트)",
                         expanded=report["counts"]["fail"] > 0 or bool(ai_warn) or bool(ai_missing)):
            df_block(check_table(report), hide_index=True)
            st.caption(f"파일 형식 {metrics['format']} · 색공간 {metrics['icc_name'] or 'sRGB(프로필 없음)'} · "
                       f"용량 {metrics['file_size_mb']:.1f} MB" if metrics["file_size_mb"] else "")

        # ---- 5사 규격 판정 ----
        st.markdown("#### 🏷️ " + ("AI 생성 이미지 제출 가능 판정 (어도비 스톡 · 미리캔버스)" if asset_type == "ai"
                                 else "5사 사진 규격 판정"))
        df_block(spec_table(specs), hide_index=True)
        st.caption(specs["summary"])
        if bitpx is not None and asset_type != "ai":
            qline = (f"원본 파일 {human_mb(bitpx['bytes'])} · {bitpx['bpp']:.2f} bit/px"
                     + (" · 고화소 원본(20MP 이상, bit/px 경고 제외)" if bitpx["high_res"]
                        else (" · 압축 의심" if bitpx["low"] else "")))
            if bitpx["low"]:
                st.warning(qline + " — " + (bitpx["short"] or ""))
            else:
                st.caption(qline)
        if asset_type == "ai":
            st.caption("통로이미지는 공식 업로드 가이드에는 AI 생성 콘텐츠 등록 금지가 명시돼 있으나, "
                       "기여자 약관(2026-05-01 시행)에는 AI 생성 조항이 있어 문서가 엇갈립니다 — "
                       "제출 전 photo@tongro.co.kr · 02-2270-1749로 확인하세요. (일단 자동 차단)")

        st.markdown("---")

        # ---- 보정 ----
        params = resolve_params(metrics)
        strip_all_single = st.checkbox(
            "🧹 메타데이터(EXIF·GPS·촬영정보) 모두 삭제하고 저장",
            value=(meta_label == "모두 제거"),
            key="strip_all_single",
            help="체크하면 카메라 기종·촬영일시·GPS 위치 등 메타데이터를 완전히 지운 뒤 저장합니다.",
        )
        eff_keep_meta = False if strip_all_single else keep_metadata
        eff_strip_loc = False if strip_all_single else strip_location
        out_params_key = tuple(sorted((k, round(v, 5)) for k, v in params.items()))

        with st.spinner("보정 중..."):
            if will_png:
                res_png = cached_enhance_png(data, out_params_key, to_srgb)
                out_img = Image.open(io.BytesIO(res_png["png"]))
                post = res_png["stats"]
                out_bytes_preview = res_png["png"]
                applied_params = res_png["params"]
            else:
                res = cached_enhance(data, out_params_key, quality, subsampling, to_srgb,
                                     eff_keep_meta, eff_strip_loc)
                out_img = Image.open(io.BytesIO(res["jpeg"]))
                post = res["stats"]
                out_bytes_preview = res["jpeg"]
                applied_params = res["params"]

        st.markdown(f"### 🔧 보정 결과 — **{se.PRESETS[preset_key]['label']}** "
                    f"{'(자동 튜닝)' if auto_tune and params_key == tuple(sorted((k, round(v, 5)) for k, v in se.preset_params(preset_key).items())) else '(수동 설정)'}"
                    + ("  ·  ✨ 투명 PNG 알파 보존 저장" if will_png else ""))
        c1, c2 = st.columns(2)
        with c1:
            img_block(img, "보정 전 (Before)")
        with c2:
            img_block(out_img, "보정 후 (After)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("하이라이트", f"{post['highlight_clip_pct']:.2f}%",
                  f"{post['highlight_clip_pct'] - metrics['highlight_clip_pct']:+.2f}%p", delta_color="inverse")
        m2.metric("암부", f"{post['shadow_clip_pct']:.2f}%")
        m3.metric("평균 채도", f"{post['saturation_mean']:.3f}")
        m4.metric("출력 크기", f"{post['size'][0]}×{post['size'][1]}")

        with st.expander("🔬 1:1 원본 크기 부분 비교 (디테일·할로 확인)", expanded=False):
            zc1, zc2 = st.columns([1, 1])
            region = zc1.selectbox("확대 위치", ["중앙", "좌상단", "우상단", "좌하단", "우하단"], index=0)
            crop_side = zc2.slider("크롭 크기(px)", 400, 1200, 700, 50)
            w, h_px = img.size
            side = min(crop_side, w, h_px)
            xs = {"중앙": (w - side) // 2, "좌상단": 0, "우상단": w - side, "좌하단": 0, "우하단": w - side}[region]
            ys = {"중앙": (h_px - side) // 2, "좌상단": 0, "우상단": 0, "좌하단": h_px - side, "우하단": h_px - side}[region]
            za, zb = st.columns(2)
            za.caption("Before 1:1")
            za.image(img.crop((xs, ys, xs + side, ys + side)))
            zb.caption("After 1:1")
            zb.image(out_img.crop((xs, ys, xs + side, ys + side)))

        with st.expander("🎛️ 실제 적용된 파라미터", expanded=False):
            df_block([{"파라미터": k, "값": v} for k, v in applied_params.items()], hide_index=True)

        # ---- 메타데이터 (제목·설명·키워드) ----
        st.markdown("---")
        st.markdown("### 📝 메타데이터 · CSV 내보내기")
        if asset_type == "ai":
            st.info("✨ AI 모드 — 어도비 스톡(AI 라벨 필수) · 미리캔버스(생성형 AI 체크 필수)에만 제출합니다. "
                    "제목·키워드의 photo·camera·DSLR·작가명·브랜드명 같은 금지어는 아래에서 자동 검사합니다.")
        else:
            st.caption("제목·키워드는 저장본 JPEG의 XMP·IPTC에도 들어갑니다(EXIF·GPS는 지운 뒤입니다). "
                       "통로이미지(CP)는 자체 메타데이터 템플릿(CSV/XLS)을 쓰므로 한글 CSV의 제목·설명·키워드를 복사해 입력하세요 "
                       "(키워드 7개 이상·설명 5~200자).")

        # Gemini 섹션
        gres = st.session_state.get(f"gem_{h}")
        g1, g2 = st.columns([1, 1])
        with g1:
            if not api_key:
                st.info("사이드바에 **Gemini API 키**를 넣으면 로고·상표·차량 번호판·초상권 리스크 점검과 "
                        "영문 제목·키워드 25~30개 자동 생성이 열립니다. 키가 없으면 아래 '주제 힌트'로 초안을 만들 수 있습니다.")
            else:
                if st.button("🤖 AI 심사 리스크 + 메타데이터 생성", type="primary", key=f"gem_btn_{h}"):
                    with st.spinner("Gemini 가 사진을 심사하고 메타데이터를 작성 중..."):
                        gres = gs.analyze_image(out_img, api_key, model=model, local_metrics=metrics)
                    st.session_state[f"gem_{h}"] = gres
                    if gres.get("ok"):
                        _gemini_meta_fill(h, gres)
        if gres and gres.get("ok"):
            with g2:
                lvl = {"low": "낮음", "medium": "보통", "high": "높음"}.get(gres["risk_level"], gres["risk_level"])
                mark = {"low": "🟢", "medium": "🟠", "high": "🔴"}.get(gres["risk_level"], "⚪")
                st.markdown(f"**IP 리스크: {mark} {lvl}** · 릴리즈 필요: "
                            f"{'필요' if gres['release_needed'] else '불필요'} · 에디토리얼 전용: "
                            f"{'권장' if gres['editorial_use'] else '아니오'}")
                if gres["risk_items"]:
                    df_block([{"유형": i["type"], "심각도": i["severity"], "위치": i["where"] or "-",
                               "조치": i["advice"] or "-"} for i in gres["risk_items"]], hide_index=True)
                else:
                    st.success("탐지된 로고·상표·초상권 리스크 요소가 없습니다.")
                st.write(gres["summary_ko"])
                if gres["quality_notes_ko"]:
                    st.caption(gres["quality_notes_ko"])
        elif gres and not gres.get("ok"):
            st.error(gres.get("error", "AI 분석에 실패했습니다."))

        # 주제 힌트 · 카테고리
        hc1, hc2 = st.columns([2, 1])
        hc1.text_input("주제 힌트 (한 줄)", key=f"m_hint_{h}",
                       placeholder="예: 크리스마스 미니어처 굿즈 / 지하수 시추 현장 / 카페 라떼")
        hc2.selectbox("카테고리 (주제)", [""] + [c["key"] for c in se.CATEGORY_HINTS],
                      key=f"m_cat_{h}", format_func=_cat_label)
        st.button("🧠 힌트·카테고리로 메타 초안 채우기", key=f"draft_btn_{h}",
                  on_click=_on_draft_click, args=(h, name, metrics, asset_type),
                  help="힌트·파일명에 단서가 있을 때만 카테고리를 고릅니다. 단서가 없으면 추측하지 않고 카테고리를 골라 달라고 안내합니다.")
        dmsg = st.session_state.get(f"draft_msg_{h}")
        if dmsg == "need_cat":
            st.warning("사진 주제를 위 카테고리에서 고르거나 힌트 칸에 한 줄로 적어 주세요 — "
                       "이름에 단서가 없으면 추측하지 않습니다(미추측 원칙).")
        elif isinstance(dmsg, str) and dmsg.startswith("ok:"):
            st.success(f"'{dmsg[3:]}' 기준으로 제목·설명·키워드·카테고리 초안을 채웠습니다. 자유롭게 고쳐 쓰세요.")

        # 메타데이터 입력 칸
        me1, me2 = st.columns(2)
        with me1:
            st.text_area("Title (영문, 200자 이내)", key=f"m_titleEn_{h}", height=70)
            st.text_area("Description (영문)", key=f"m_descEn_{h}", height=70)
            st.text_area("Keywords (영문, 쉼표 구분)", key=f"m_kwEn_{h}", height=100)
        with me2:
            st.text_area("제목 (한글 — 미리캔버스·크라우드픽·통로)", key=f"m_titleKo_{h}", height=70)
            st.text_area("설명 (한글)", key=f"m_descKo_{h}", height=70)
            st.text_area("한글 태그 (쉼표 구분)", key=f"m_kwKo_{h}", height=100)

        adobe_cats = [n for _num, n in se.ADOBE_CATEGORIES]
        st.selectbox("Adobe Stock 공식 카테고리 (CSV용)", ["-"] + adobe_cats, key=f"m_adobe_cat_{h}",
                     help="주제 힌트로 초안을 채우면 자동으로 맞춰집니다. '-'면 CSV 카테고리가 비어 나옵니다.")

        meta_now = meta_from_state(h)
        kw_en = meta_now["kwEn"]
        kw_ko = meta_now["kwKo"]
        ai_warn = se.scan_ai_meta(meta_now) if asset_type == "ai" else []
        cat_key = st.session_state.get(f"m_cat_{h}", "")
        adobe_cat = st.session_state.get(f"m_adobe_cat_{h}", "")
        if adobe_cat == "-":
            adobe_cat = ""

        if asset_type == "ai":
            if ai_warn:
                for wtext in ai_warn:
                    st.warning(f"⚠ **{wtext['label']}** · {', '.join(wtext['terms'])} — "
                               f"{' · '.join(wtext['fields'])}: {wtext['tip']}")
            else:
                st.success("✓ AI 메타 자동 검사: 실존 작가·브랜드·실존 인물·기만 표현·프롬프트 용어가 발견되지 않았습니다.")

        if kw_en:
            if len(kw_en) < 7:
                st.warning(f"영문 키워드 {len(kw_en)}개 — 셔터스톡은 7개 이상, 어도비 스톡은 25~30개를 권장합니다.")
            elif len(kw_en) < 25:
                st.caption(f"영문 키워드 {len(kw_en)}개 — 어도비 스톡은 25~30개를 권장합니다(셔터스톡 최소 7개 충족).")
            elif len(kw_en) > 30:
                st.warning(f"영문 키워드 {len(kw_en)}개 — 어도비 CSV에는 앞 30개만 사용합니다.")
            else:
                st.success(f"영문 키워드 {len(kw_en)}개 — 어도비 권장 범위(25~30)입니다.")

        # CSV 행
        crow = csv_row(out_name, meta_now, cat_key, adobe_cat)
        csv_adobe = se.build_adobe_csv([crow])
        csv_shutter = se.build_shutterstock_csv([crow])
        csv_ko = se.build_korean_csv([crow])

        # ---- 다운로드 ----
        st.markdown("---")
        dl1, dl2, dl3 = st.columns(3)
        if will_png:
            final_bytes = out_bytes_preview
            dl1.download_button("⬇️ 보정본 저장 (투명 PNG · 알파 보존)", data=final_bytes,
                                file_name=out_name, mime="image/png", type="primary",
                                help="투명 PNG는 알파를 살려 PNG로 저장합니다(메타 미삽입).")
        else:
            final_bytes = attach_metadata(out_bytes_preview, meta_now, asset_type,
                                          ai_tool=str(st.session_state.get("ai_tool_widget", "") or ""),
                                          include_ko=bool(include_ko))
            meta_tag = "메타삭제" if not eff_keep_meta else ("GPS삭제" if eff_strip_loc else "메타유지")
            xmp_tag = " · XMP" if (asset_type == "ai" or meta_has_content(meta_now, include_ko)) else ""
            dl1.download_button(f"⬇️ 보정본 저장 (Q{quality} · {meta_tag}{xmp_tag})", data=final_bytes,
                                file_name=out_name, mime="image/jpeg", type="primary")
        clean_only_bytes = cached_strip_metadata_only(data, quality, subsampling, to_srgb)
        clean_only_name = f"{os.path.splitext(name)[0]}_nometa.jpg"
        dl2.download_button("🧹 원본 그대로 메타데이터만 삭제 저장", data=clean_only_bytes,
                            file_name=clean_only_name, mime="image/jpeg")
        dl3.download_button("⬇️ 진단 리포트 (Markdown)",
                            data=report_markdown(name, metrics, report, applied_params, post, focus, specs, asset_type),
                            file_name=f"{os.path.splitext(name)[0]}_report.md", mime="text/markdown")
        st.caption(f"보정본: {out_name} ({human_mb(len(final_bytes))}) · 메타삭제 원본: {clean_only_name} "
                   f"({human_mb(len(clean_only_bytes))}) · 품질 {quality}"
                   + (" · AI 생성 표시(XMP) 자동 삽입" if asset_type == "ai" and not will_png else ""))

        # 저장본 기준 5사 판정(실제 파일 용량)
        out_specs = se.evaluate_site_specs(
            se.dims_from(out_img.size[0], out_img.size[1], len(final_bytes)), asset_type, has_alpha=has_alpha)
        st.caption("**저장본 기준 판정** · " + out_specs["summary"])
        for r in out_specs["rows"]:
            if r["state"] == "fail":
                st.error(f"{r['name']}: {r['label']} — {r['why']}")

        # ---- CSV 다운로드 ----
        st.markdown("#### 📤 CSV 내보내기")
        cc1, cc2, cc3 = st.columns(3)
        cc1.download_button("⬇️ Adobe Stock CSV", csv_adobe,
                            file_name=f"{os.path.splitext(out_name)[0]}_adobe.csv", mime="text/csv",
                            type="primary", disabled=not bool(crow["title"]))
        if asset_type == "ai":
            cc2.download_button("⬇️ Shutterstock CSV", data=b"", file_name="disabled.csv",
                                mime="text/csv", disabled=True, help="AI 생성물은 셔터스톡 제출 금지입니다.")
        else:
            cc2.download_button("⬇️ Shutterstock CSV", csv_shutter,
                                file_name=f"{os.path.splitext(out_name)[0]}_shutterstock.csv", mime="text/csv",
                                disabled=not bool(crow["title"]))
        cc3.download_button("⬇️ 한글 CSV (미리캔버스·크라우드픽·통로)", csv_ko,
                            file_name=f"{os.path.splitext(out_name)[0]}_korean.csv", mime="text/csv",
                            disabled=not bool(crow["title"] or crow["title_ko"]))
        with st.expander("CSV 미리보기"):
            if asset_type != "ai":
                st.caption("Adobe Stock CSV")
                st.code(csv_adobe, language="text")
                st.caption("Shutterstock CSV")
                st.code(csv_shutter, language="text")
            else:
                st.caption("Adobe Stock CSV (AI 이미지 — 어도비 스톡 전용)")
                st.code(csv_adobe, language="text")
            st.caption("한글 CSV (미리캔버스·크라우드픽·통로이미지 입력용)")
            st.code(csv_ko, language="text")


# ===========================================================================
# TAB 2 — 일괄 보정
# ===========================================================================
with tab_batch:
    st.markdown("여러 장을 한 번에 진단·보정합니다. 진단 점수표와 함께 **보정본 ZIP** 과 "
                "**Adobe Stock CSV** 를 한꺼번에 받을 수 있습니다.")
    if asset_type == "ai":
        st.warning("✨ AI 생성 이미지 모드 — 어도비 스톡·미리캔버스 전용으로 일괄 처리합니다. "
                   "AI 생성물은 셔터스톡·크라우드픽·통로이미지에 제출할 수 없어 CSV도 어도비 스톡만 만듭니다. "
                   "투명 PNG는 원본 알파를 살려 PNG로 저장합니다.")

    uploaded_files = st.file_uploader(
        "사진들을 한꺼번에 선택하세요 (복수 선택 가능 · JPG · PNG · HEIC · TIFF · "
        f"최대 {MAX_UPLOAD_FILES}장, 장당 {MAX_UPLOAD_FILE_MB}MB)",
        type=["jpg", "jpeg", "png", "heic", "heif", "tif", "tiff", "webp", "bmp"],
        accept_multiple_files=True, key="batch_upload")
    if uploaded_files:
        st.write(f"선택된 사진: **{len(uploaded_files)}장** · "
                 f"전체 {human_mb(sum(len(f.getvalue()) for f in uploaded_files))}")

    batch_problem = validate_upload_set(uploaded_files) if uploaded_files else None
    if batch_problem:
        st.error(batch_problem)

    n_items = len(uploaded_files)
    b1, b2 = st.columns([2, 2])
    with b1:
        batch_auto = st.checkbox("사진별 자동 튜닝", value=True, key="batch_auto",
                                 help="각 사진의 클리핑·노출·선명도에 맞춰 프리셋을 자동 보정합니다.")
        batch_strip_all = st.checkbox("🧹 메타데이터(EXIF·GPS·촬영정보) 모두 삭제하고 저장",
                                      value=(meta_label == "모두 제거"), key="batch_strip_all")
    with b2:
        use_gemini_batch = st.checkbox("AI 메타데이터도 함께 생성 (사진당 1회 호출)", value=False,
                                       disabled=not bool(api_key))
        if not api_key:
            st.caption("Gemini 키를 넣으면 일괄 메타데이터 생성이 가능합니다.")

    run_batch = st.button(f"🚀 {n_items}장 일괄 진단·보정 시작", type="primary",
                          disabled=n_items == 0 or bool(batch_problem))

    if run_batch and n_items:
        items: List[Tuple[str, bytes]] = [(f.name, f.getvalue()) for f in uploaded_files]

        progress = st.progress(0.0)
        status = st.empty()
        zip_buf = io.BytesIO()
        rows: List[Dict[str, Any]] = []
        csv_rows: List[Dict[str, Any]] = []
        params_for_batch = current_params if not batch_auto else None
        results: List[Dict[str, Any]] = []
        ai_tool_batch = str(st.session_state.get("ai_tool_widget", "") or "")

        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, (fname, raw) in enumerate(items, start=1):
                status.text(f"처리 중 ({idx}/{len(items)}): {fname}")
                problem = validate_upload(fname, raw, idx)
                if problem:
                    st.warning(problem)
                    rows.append({"파일": fname, "MP": 0, "크기": "-", "점수": 0, "판정": "건너뜀",
                                 "초점100%": "-", "규격미달": "-", "하이라이트%": 0, "암부%": 0,
                                 "선명도": 0, "노이즈": 0,
                                 "주의/위험": "업로드 제한 초과 또는 열 수 없는 파일", "출력파일": "-"})
                    progress.progress(idx / len(items))
                    continue
                try:
                    ana = cached_analyze(raw, fname, to_srgb)
                    metrics = ana["metrics"]
                    focus = ana["focus"]
                    b_has_alpha = bool(ana["info"].get("has_alpha"))
                    b_png = asset_type == "ai" and b_has_alpha
                    b_specs = se.evaluate_site_specs(
                        se.dims_from(metrics["width"], metrics["height"], len(raw)), asset_type, has_alpha=b_has_alpha)
                    params = params_for_batch or se.auto_tune(metrics, preset_key, guard=True)
                    b_keep_meta = False if batch_strip_all else keep_metadata
                    b_strip_loc = False if batch_strip_all else strip_location
                    p_key = tuple(sorted((k, round(v, 5)) for k, v in params.items()))
                    if b_png:
                        res = cached_enhance_png(raw, p_key, to_srgb)
                        out_name = se.stock_filename(fname, ext=".png")
                        out_bytes = res["png"]
                    else:
                        res = cached_enhance(raw, p_key, quality, subsampling, to_srgb, b_keep_meta, b_strip_loc)
                        out_name = se.stock_filename(fname, ext=".jpg")
                        out_bytes = attach_metadata(res["jpeg"], {"titleEn": "", "descEn": "", "kwEn": [],
                                                                    "titleKo": "", "descKo": "", "kwKo": []},
                                                    asset_type, ai_tool=ai_tool_batch, include_ko=False)
                    zf.writestr(out_name, out_bytes)

                    report = build_report(metrics, fname, asset_type, focus, ana["quality"], b_specs,
                                          ai_missing=ai_checklist_missing() if asset_type == "ai" else None,
                                          ai_warning_groups=0, has_alpha=b_has_alpha)
                    issues = [c["label"] for c in report["checks"] if c["severity"] in ("fail", "warn")]
                    rows.append({
                        "파일": fname,
                        "MP": round(metrics["megapixels"], 2),
                        "크기": f"{metrics['width']}×{metrics['height']}",
                        "점수": report["score"],
                        "판정": report["verdict_ko"],
                        "초점100%": ({"pass": "통과", "warn": "주의", "fail": "흐림", "info": "참고"}.get(focus["focus_state"], "-") if focus else "-"),
                        "규격미달": b_specs["fail"],
                        "하이라이트%": metrics["highlight_clip_pct"],
                        "암부%": metrics["shadow_clip_pct"],
                        "선명도": metrics["sharpness_score"],
                        "노이즈": metrics["noise_score"],
                        "주의/위험": ", ".join(issues) if issues else "-",
                        "출력파일": out_name,
                    })
                    results.append({"filename": fname, "out_name": out_name, "metrics": metrics,
                                    "report": report, "params": res["params"], "size": len(out_bytes),
                                    "out_bytes": out_bytes})

                    csv_row_b = {"filename": out_name, "title": "", "keywords": [], "category": ""}
                    if use_gemini_batch and api_key:
                        try:
                            gres = gs.analyze_image(Image.open(io.BytesIO(out_bytes)), api_key,
                                                    model=model, local_metrics=metrics)
                            if gres.get("ok"):
                                csv_row_b.update({"title": gres["title_en"],
                                                  "keywords": gres["keywords_en"][:30],
                                                  "category": gres["category"]})
                                rows[-1]["제목(AI)"] = gres["title_en"][:60]
                            else:
                                rows[-1]["제목(AI)"] = f"실패: {gres.get('error', '')[:40]}"
                            time.sleep(0.6)
                        except Exception:  # noqa: BLE001 — 원인은 서버 로그로만
                            LOG.exception("AI 메타데이터 생성 실패: %s", fname)
                            rows[-1]["제목(AI)"] = "오류 (AI 메타데이터 생성 실패)"
                    csv_rows.append(csv_row_b)
                except Exception:  # noqa: BLE001 — 경로·예외 원문은 화면에 내보내지 않는다(F-10)
                    LOG.exception("배치 처리 실패: %s", fname)
                    rows.append({"파일": fname, "MP": 0, "크기": "-", "점수": 0, "판정": "처리 실패",
                                 "초점100%": "-", "규격미달": "-", "하이라이트%": 0, "암부%": 0,
                                 "선명도": 0, "노이즈": 0,
                                 "주의/위험": "파일을 열지 못했습니다. 형식·손상 여부를 확인해 주세요.",
                                 "출력파일": "-"})
                progress.progress(idx / len(items))

        status.text("완료")
        st.success(f"{len(items)}장 처리 완료 · 보정본 {len(results)}장")
        df_block(rows, hide_index=True)

        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ 보정본 ZIP", zip_buf.getvalue(),
                           file_name=f"stock_batch_{stamp}.zip", mime="application/zip", type="primary")
        d2.download_button("⬇️ Adobe Stock CSV", se.build_adobe_csv(csv_rows),
                           file_name=f"stock_batch_{stamp}_adobe.csv", mime="text/csv",
                           disabled=not use_gemini_batch)
        rep_buf = io.StringIO()
        w = csv.writer(rep_buf)
        if rows:
            w.writerow(list(rows[0].keys()))
            for r in rows:
                w.writerow(list(r.values()))
        d3.download_button("⬇️ 진단 리포트 CSV", rep_buf.getvalue(),
                           file_name=f"stock_batch_{stamp}_report.csv", mime="text/csv")

        if use_gemini_batch and csv_rows and any(r["title"] for r in csv_rows):
            with st.expander("Adobe Stock CSV 미리보기"):
                st.code(se.build_adobe_csv(csv_rows), language="text")
        elif use_gemini_batch:
            st.caption("AI 메타데이터가 생성된 사진이 없어 CSV 가 비어 있습니다.")

        with st.expander("개별 결과 다시 보기"):
            for r in results:
                st.markdown(f"**{r['filename']}** → `{r['out_name']}` · {r['report']['score']}점 · "
                            f"{r['report']['verdict_ko']} · {human_mb(r['size'])}")
                st.image(r["out_bytes"])


# ===========================================================================
# TAB 3 — 기준 / 사용법
# ===========================================================================
with tab_help:
    st.markdown("## 📚 5사 사진 심사 규격 요약 (2026-12-15 · 12-23 확인)")
    st.markdown(
        """
| 사이트 | 규격 | 비고 |
|---|---|---|
| **어도비 스톡** | 4~100MP · 45MB 이하 · JPEG(sRGB) | AI 라벨('Created using generative AI tools') 필수 |
| **셔터스톡** | 4MP 이상(5MP 권장) · 150MP 미만 · 50MB 이하 | 기고자 AI 생성물 제출 불가(2025-07-16) |
| **미리캔버스** | 가로·세로 2,500~9,800px · 120dpi · 50MB 이하 | 스마트폰 촬영본·필터본 반려 / AI 사용 체크 필수(미체크 시 계약 해지·로열티 반환) |
| **크라우드픽** | 최소 1,024px · 50MB 이하 · JPG 1MB 이상 | AI 생성·편집·재가공 업로드·판매 금지 |
| **통로이미지(CP)** | JPG · 4MP 이상 · 300dpi · Adobe RGB · 300MB 이하 · 키워드 7~50개 | 공식 가이드는 AI 생성 금지, 약관(2026-05-01)은 조항 있음 — 엇갈림, photo@tongro.co.kr 확인 |

> 이 앱의 저장본은 sRGB이며 300dpi 표기가 없어, 통로이미지는 규격을 넘어도 '색상 확인' 주의로 표시합니다.
        """
    )

    st.markdown("## 🤖 AI 생성 이미지 모드 기준")
    st.markdown(
        """
- **제출 가능: 어도비 스톡 · 미리캔버스 2곳뿐** — 셔터스톡·크라우드픽·통로이미지는 자동 차단(제출 금지)
- 어도비 스톡: 'Created using generative AI tools' 체크 필수, 실존 인물·재산이 보이면 'People and Property are fictional'도 체크.
  제목·키워드에 `generative AI`·프롬프트 파라미터·실존 작가·브랜드·실존 인물 금지.
- 미리캔버스: '생성형 AI로 만든 콘텐츠라면 체크해주세요' 필수. 실사 촬영본처럼 보이는 AI만 '사진' 제출, 그래픽·일러스트형은 투명 PNG·SVG 요소로.
- AI 전용 체크리스트 6항: 아티팩트(−18) · 해부·비율(−8) · 권리(−18) · 글자·워터마크(−10) · 중복 변형(−5) · 툴 라이선스(−8).
- 저장 시 JPEG의 XMP에 `xmp:Label=AI Generated` · `Iptc4xmpExt:DigitalSourceType=trainedAlgorithmicMedia` 를 넣습니다(사이트의 AI 라벨 체크는 제출할 때 별도로).
- 투명 PNG(알파 있음)는 알파를 살려 PNG 그대로 저장합니다(메타 미삽입).
        """
    )

    st.markdown("## 📷 실사 사진 심사 기준 요약")
    st.markdown(
        """
| 항목 | 기준 | 이 앱의 처리 |
|---|---|---|
| 해상도 | **최소 4 MP** (권장 6MP↑) | 4MP 미만이면 즉시 경고, 업스케일 대신 원본 사용 권고 |
| 파일 형식 | 사진은 JPEG | PNG/TIFF 입력도 고품질 JPEG(Q95~98, 4:4:4)로 변환 저장 |
| 파일 용량 | 어도비 45MB · 셔터 50MB · 통로 300MB | 초과 시 규격 미달로 표시 |
| 색공간 | sRGB 권장 | 비 sRGB 프로필은 원클릭 변환 |
| 노출 | 과노출/노출부족 반려 | 하이라이트/암부 클리핑 % + 100% RGB 클리핑 실측 |
| 화질 | 노이즈·흐림 반려 | **100% 등배 384px 타일 16개 초점 실측** + 평탄부 노이즈 + bit/px 업스케일 가려내기(20MP↑ 제외) |
| 가공 | 과도한 보정·필터 반려 | 채도 상한·할로 방지 샤프닝·클리핑 없는 S커브 |
| 권리 | 로고·상표·차량 번호판·초상권 | Gemini Vision 리스크 점검 + 릴리즈 필요 여부 표시 |
| 메타데이터 | 영문 제목 + 키워드 25~30개 + 카테고리 | 힌트 초안·자동 생성 후 수정 가능, XMP·IPTC 삽입, CSV 내보내기 |
        """
    )

    st.markdown("## 🎨 프리셋 5종 가이드")
    for key in se.PRESET_ORDER:
        p = se.PRESETS[key]
        with st.expander(f"**{p['label']}** — {p['label_ko']}", expanded=False):
            st.write(p["desc"])
            df_block([{"파라미터": k, "값": round(float(p[k]), 4)} for k in se.PARAM_RANGES], hide_index=True)

    st.markdown("## 📐 측정 지표 읽는 법")
    st.markdown(
        """
- **100% 등배 초점(Lap p90)**: 실제 제출 파일과 같은 1:1 픽셀 384px 타일 16개(4×4)의 라플라시안 분산. 25 미만이면 '초점 흐림' 반려 위험(점수 42점 상한), 60 미만이면 주의(78점 상한).
- **선명 타일 %**: Lap ≥ 60 인 타일 비율. 20% 미만이면 일부만 초점이 맞았거나 업스케일·압축본 의심.
- **평탄부 노이즈 σ**: 기울기가 작은 평탄 영역(±1픽셀 차 6 미만)의 고주파 잔차 RMS. 4.5 초과 주의, 9.0 초과 위험.
- **RGB 클리핑**: 타일 픽셀 중 R/G/B 최댓값 ≥252(상단) / ≤3(하단) 비율.
- **bit/px**: 파일 용량 ×8 ÷ 화소. 20MP 미만에서 0.75 미만이면 업스케일·압축 의심, 3MB 미만이면서 1.5 미만이면 압축본 의심. **20MP 이상 고화소 카메라 원본은 이 경고를 하지 않습니다.**
- **하이라이트 날아감(%)**: 휘도 250 이상 픽셀 비율. 2% 이하면 안전, 6% 이상이면 '과노출' 반려 위험.
- **암부 뭉개짐(%)**: 휘도 4 이하 픽셀 비율. 8% 이하면 안전, 20% 이상이면 '노출 부족' 위험.
- **선명도(Laplacian σ)**: 장변 1600px 로 정규화한 뒤 라플라시안 표준편차(참고값).
- **심사 준비 점수**: 위험 1건당 −18, 주의 1건당 −7 → 초점 흐림·bit/px 위험은 상한 적용. AI 모드는 체크리스트·금지어로만 감점.
        """
    )

    st.markdown("## ❓ 자주 묻는 질문")
    with st.expander("해상도가 4MP 미만이면 업스케일해서 내면 되나요?"):
        st.write("권장하지 않습니다. Adobe Stock 은 업스케일 흔적(보간 아티팩트)을 화질 저하로 판정할 수 있습니다. "
                 "원본 해상도로 다시 현상하거나, 다른 사진을 선택하는 편이 안전합니다.")
    with st.expander("보정을 얼마나 해도 되나요?"):
        st.write("스톡은 '디자이너가 이어서 편집할 수 있는 상태'를 좋아합니다. "
                 "이 앱은 채도 상한·할로 방지·하이라이트 보호로 그 선을 넘지 않게 설계되어 있습니다. "
                 "과한 필름 룩·비네팅·HDR 느낌은 반려 사유입니다.")
    with st.expander("CSV 는 어떻게 쓰나요?"):
        st.write("Adobe Stock 웹 → **Contributor → Upload → Bulk upload** 에서 CSV 를 함께 올리면 "
                 "파일명 기준으로 제목·키워드·카테고리가 자동 입력됩니다. "
                 "헤더는 `Filename,Title,Keywords,Category,Releases` 이고, 카테고리는 1~21 숫자입니다. "
                 "Shutterstock CSV(Description·Keywords·Categories)와, 미리캔버스·크라우드픽·통로이미지에 붙여 넣을 한글 CSV도 내보냅니다.")
    with st.expander("왜 이름만으로 카테고리를 정해 주지 않나요?"):
        st.write("파일명에 단서가 없을 때 임의로 '풍경/자연' 같은 카테고리를 채우면 실제 내용과 어긋납니다. "
                 "그래서 주제 힌트 칸에 한 줄(예: '크리스마스 미니어처 굿즈')을 적거나 카테고리를 직접 고를 때만 초안을 채웁니다(미추측 원칙).")
    with st.expander("Gemini API 키는 꼭 필요한가요?"):
        st.write("아니요. 진단·보정·일괄처리·ZIP·CSV(직접 입력·힌트 초안) 는 키 없이 100% 동작합니다. "
                 "키를 넣으면 ① 로고·상표·번호판·초상권 리스크 점검 ② 영문 제목·키워드 25~30개·카테고리 자동 생성 "
                 "③ 일괄 CSV 자동 채우기가 추가됩니다.")

    st.markdown("## 🚀 실행 방법 (README 참고)")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.caption("Windows 는 run_windows.bat 더블클릭으로 실행할 수 있습니다.")

st.markdown("---")
st.caption("📸 스톡사진 심사 통과 자동보정 스튜디오 · 로컬 처리(사진은 외부로 전송되지 않습니다 — "
           "Gemini 를 켠 경우에만 해당 사진 1장이 Google API 로 전송됩니다)")
