"""
stock_engine.py — 스톡사진(Adobe Stock / Shutterstock 등) 심사 기준 특화 엔진

두 가지 일을 합니다.
  1) Pre-flight 진단 : 해상도 / 노출(클리핑) / 선명도 / 노이즈 / 색공간 / 파일 규격을
     로컬에서 정량 측정하고 심사 통과 가능성을 점수로 환산합니다. (API 키 불필요)
  2) 보정 엔진 : 과보정(과채도·할로·클리핑)을 피하는 스톡 전용 프리셋 5종과
     세부 미세조정 파라미터를 Pillow/NumPy 로 적용합니다. (API 키 불필요)

Streamlit 에 의존하지 않는 순수 모듈이므로 self_check.py 에서 그대로 테스트할 수 있습니다.
"""

from __future__ import annotations

import io
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageCms, ImageFilter, ImageOps

# ---------------------------------------------------------------------------
# 스톡사진 기준 상수
# ---------------------------------------------------------------------------
ADOBE_MIN_MEGAPIXELS = 4.0        # Adobe Stock 사진 최소 4 MP
ADOBE_RECOMMENDED_MEGAPIXELS = 6.0
ADOBE_MAX_FILE_MB = 100.0         # 업로드 파일 최대 용량
ADOBE_MIN_SIDE = 1600             # 실무상 권장 최소 변 길이

JPEG_QUALITY_MIN = 95             # 스톡 제출용 최소 품질
JPEG_QUALITY_MAX = 98

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")

# Adobe Stock 공식 카테고리 (1~21)
ADOBE_CATEGORIES: List[Tuple[int, str]] = [
    (1, "Animals"),
    (2, "Buildings and Architecture"),
    (3, "Business"),
    (4, "Drinks"),
    (5, "The Environment"),
    (6, "States of Mind"),
    (7, "Food"),
    (8, "Graphic Resources"),
    (9, "Hobbies and Leisure"),
    (10, "Industry"),
    (11, "Landscapes"),
    (12, "Lifestyle"),
    (13, "People"),
    (14, "Plants and Flowers"),
    (15, "Culture and Religion"),
    (16, "Science"),
    (17, "Social Issues"),
    (18, "Sports"),
    (19, "Technology"),
    (20, "Transport"),
    (21, "Travel"),
]
ADOBE_CATEGORY_MAP = {name.lower(): num for num, name in ADOBE_CATEGORIES}

# ---------------------------------------------------------------------------
# 5사 공식 사진 규격 (2026-12-15 · 12-23 공식 문서 확인)
#  · 어도비 스톡   : 4~100MP · 45MB 이하 · JPEG(sRGB)
#  · 셔터스톡     : 4MP 이상(5MP 권장) · 150MP 미만 · 50MB 이하
#  · 미리캔버스    : 가로·세로 2,500~9,800px · 120dpi · 50MB 이하 · JPG/PNG
#  · 크라우드픽    : 최소 1,024px · 50MB 이하 · JPG 1MB 이상
#  · 통로이미지 CP : JPG · 4MP 이상 · 300dpi · Adobe RGB · 300MB 이하
# ---------------------------------------------------------------------------
SITE_KEYS: Tuple[str, ...] = ("adobe", "shutterstock", "miricanvas", "crowdpic", "tongro")

SITE_SPECS: Dict[str, Dict[str, Any]] = {
    "adobe": {"abbr": "A", "name": "어도비 스톡", "min_mp": 4.0, "max_mp": 100.0,
              "max_mb": 45.0, "min_px": 0, "max_px": 0, "min_mb": 0.0,
              "line": "4~100MP · 45MB 이하 · JPEG(sRGB)"},
    "shutterstock": {"abbr": "S", "name": "셔터스톡", "min_mp": 4.0, "max_mp": 150.0,
                     "max_mb": 50.0, "min_px": 0, "max_px": 0, "min_mb": 0.0,
                     "line": "4MP 이상(5MP 권장) · 150MP 미만 · 50MB 이하"},
    "miricanvas": {"abbr": "M", "name": "미리캔버스", "min_mp": 0.0, "max_mp": 0.0,
                   "max_mb": 50.0, "min_px": 2500, "max_px": 9800, "min_mb": 0.0,
                   "line": "가로·세로 2,500~9,800px · 120dpi · 50MB 이하 · JPG/PNG"},
    "crowdpic": {"abbr": "C", "name": "크라우드픽", "min_mp": 0.0, "max_mp": 0.0,
                 "max_mb": 50.0, "min_px": 1024, "max_px": 0, "min_mb": 1.0,
                 "line": "최소 1,024px · 50MB 이하 · JPG 1MB 이상"},
    "tongro": {"abbr": "T", "name": "통로이미지", "min_mp": 4.0, "max_mp": 0.0,
               "max_mb": 300.0, "min_px": 0, "max_px": 0, "min_mb": 0.0,
               "line": "JPG · 4MP 이상 · 300dpi · Adobe RGB · 300MB 이하"},
}

# ---------------------------------------------------------------------------
# AI 생성 이미지 모드 (공식 규정 확인 2026-12-23)
#  · 어도비 스톡 생성형 AI 가이드: 'Created using generative AI tools' 체크 필수,
#    실존 인물·재산이면 'People and Property are fictional', 제목·키워드에 실존 작가·인물·
#    가상 캐릭터·기관·제3자 지식재산·저작권 작품·'generative AI'·프롬프트 파라미터 금지
#  · 미리캔버스: '생성형 AI로 만든 콘텐츠라면 체크해주세요' 필수 — 미고지 시 계약 해지·
#    기지급 로열티 반환(기여자 약관 제11조), 실사 촬영본처럼 보이는 AI만 '사진' 가능
#  · 셔터스톡(2025-07-16 공지): 기고자 AI 생성물 제출 불가
#  · 크라우드픽: AI 생성·편집·재가공 이미지 업로드·판매 금지
#  · 통로이미지: 공식 업로드 가이드는 AI 생성 콘텐츠 등록 금지, 약관(2026-05-01) 조항은
#    엇갈림 → 올리기 전 photo@tongro.co.kr · 02-2270-1749 확인 필요, 일단 자동 차단
# ---------------------------------------------------------------------------
ASSET_TYPES: Tuple[str, ...] = ("photo", "ai")
AI_SPEC_KEYS: Tuple[str, ...] = ("adobe", "miricanvas")
AI_BLOCKED_SITES: Tuple[str, ...] = ("shutterstock", "crowdpic", "tongro")

AI_TOOLS: List[str] = ["", "Midjourney", "Grok (xAI)", "Google Imagen", "Google Gemini",
                       "DALL·E / ChatGPT", "Adobe Firefly", "Stable Diffusion", "FLUX",
                       "Leonardo AI", "Ideogram", "기타"]

AI_CHECKS: List[Dict[str, Any]] = [
    {"key": "artifact", "short": "아티팩트", "penalty": 18,
     "t": "손가락·눈·글자·배경 왜곡(아티팩트) 육안 점검",
     "d": "손·눈·치아·글자, 배경의 뒤틀림·이어짐 오류를 100% 확대(1:1)로 확인했습니다."},
    {"key": "anatomy", "short": "해부·비율", "penalty": 8,
     "t": "해부·비율·조명이 자연스러움",
     "d": "어도비 스톡은 해부학적으로 틀린 신체·비현실적 비율·부자연스러운 조명을 반려합니다."},
    {"key": "rights", "short": "권리", "penalty": 18,
     "t": "실존 인물·브랜드/로고·특정 작가 스타일 모방 없음",
     "d": "프롬프트·제목·키워드에 실존 작가명, 실제 인물, 가상 캐릭터, 정부기관, 제3자 지식재산, 저작권 작품을 넣지 않았습니다."},
    {"key": "textmark", "short": "글자·워터마크", "penalty": 10,
     "t": "글자·워터마크·서명 없음",
     "d": "어도비 스톡 생성형 AI 사진은 박힌 글자·서명·워터마크·모델 불일치를 반려합니다."},
    {"key": "variety", "short": "중복 변형", "penalty": 5,
     "t": "같은 프롬프트의 유사 변형 중복 아님",
     "d": "어도비 스톡 스팸 정책 — 같은 프롬프트의 비슷한 변형을 여러 장 올리지 않았습니다."},
    {"key": "license", "short": "툴 라이선스", "penalty": 8,
     "t": "생성 툴 라이선스가 상업적 스톡 제출을 허용",
     "d": "사용한 생성 툴 약관이 상업 라이선스와 스톡 제출을 허용하는지 확인했습니다."},
]
AI_CHECK_PENALTY: Dict[str, int] = {c["key"]: int(c["penalty"]) for c in AI_CHECKS}

# 제목·설명·키워드 자동 경고 — Adobe 금지어(실존 작가·인물·브랜드·기관·기만 표현)
AI_TERM_GROUPS: List[Dict[str, Any]] = [
    {"key": "deceptive", "label": "기만 표현(사진·카메라 용어)",
     "tip": "AI 생성물에 photo·camera·DSLR 같은 촬영 표현은 오해를 줄 수 있습니다. 'digital illustration'·'AI artwork' 등으로 바꾸세요.",
     "terms": ["photo", "photograph", "photography", "photorealistic", "camera", "dslr", "mirrorless", "shot on", "bokeh", "lens", "35mm", "50mm", "raw photo", "film photo", "kodak", "canon", "nikon", "sony", "fujifilm", "leica", "사진", "카메라", "촬영", "렌즈", "미러리스"]},
    {"key": "artist", "label": "실존 작가·작품 스타일",
     "tip": "실존 작가 이름·스타일 모방은 Adobe 금지어입니다. 빼거나 일반 표현으로 바꾸세요.",
     "terms": ["van gogh", "vangogh", "고흐", "반고흐", "monet", "모네", "picasso", "피카소", "da vinci", "davinci", "다빈치", "rembrandt", "렘브란트", "klimt", "클림트", "munch", "뭉크", "warhol", "워홀", "banksy", "뱅크시", "miyazaki", "미야자키", "ghibli", "지브리", "disney", "디즈니", "pixar", "픽사", "marvel", "마블", "in the style of"]},
    {"key": "brand", "label": "브랜드·캐릭터",
     "tip": "브랜드·로고·캐릭터는 제3자 지식재산입니다. 빼거나 로고가 보이지 않게 다시 생성하세요.",
     "terms": ["nike", "나이키", "adidas", "아디다스", "samsung", "삼성", "starbucks", "스타벅스", "coca-cola", "coca cola", "코카콜라", "pepsi", "펩시", "mcdonald", "맥도날드", "google", "구글", "microsoft", "마이크로소프트", "tesla", "테슬라", "ikea", "이케아", "lego", "레고", "pokemon", "포켓몬", "hello kitty", "헬로키티", "mickey", "미키", "batman", "배트맨", "star wars", "스타워즈", "harry potter", "해리포터", "bmw", "mercedes", "ferrari", "hyundai", "현대자동차", "kia", "기아", "iphone", "아이폰", "instagram", "인스타그램", "youtube", "유튜브", "tiktok", "틱톡", "chatgpt", "midjourney", "disneyland", "디즈니랜드"]},
    {"key": "person", "label": "실존 인물·기관·뉴스",
     "tip": "실존 인물·정부기관·실제 뉴스 사건을 암시하는 표현은 Adobe 금지어입니다.",
     "terms": ["trump", "트럼프", "biden", "바이든", "obama", "오바마", "elon musk", "일론 머스크", "putin", "푸틴", "kim jong", "김정은", "moon jae", "문재인", "윤석열", "이재명", "bts", "blackpink", "블랙핑크", "taylor swift", "테일러 스위프트", "messi", "메시", "ronaldo", "호날두", "nasa", "나사", "fbi", "cia", "white house", "백악관", "국회", "대통령", "국방부", "경찰청", "breaking news", "속보"]},
    {"key": "prompt", "label": "생성형 AI·프롬프트 기술 용어",
     "tip": "Adobe는 제목에 'generative AI'나 프롬프트 파라미터를 넣지 말라고 합니다. 제목은 주제만 쓰세요.",
     "fields": ["titleEn", "titleKo"],
     "terms": ["generative ai", "생성형 ai", "인공지능", "midjourney", "stable diffusion", "dall-e", "dalle", "--ar", "--v", "prompt", "8k", "4k", "hdr", "ultra detailed", "artstation", "3d render", "octane render", "unreal engine"]},
]
AI_META_FIELDS: List[Tuple[str, str]] = [
    ("titleEn", "영문 제목"), ("descEn", "영문 설명"), ("kwEn", "영문 키워드"),
    ("titleKo", "한글 제목"), ("descKo", "한글 설명"), ("kwKo", "한글 태그"),
]

# ---------------------------------------------------------------------------
# 카테고리 · 주제 힌트 (굿즈·일러스트·동물·식물 포함, 이름에 단서가 없으면 추측하지 않음)
# ---------------------------------------------------------------------------
CATEGORY_HINTS: List[Dict[str, Any]] = [
    {"key": "goods", "ko": "굿즈·소품/제품", "en": "Cute goods and objects", "adobe": 9, "adobe_name": "Hobbies and Leisure", "shutter": "Objects"},
    {"key": "illust", "ko": "일러스트·캐릭터", "en": "Character and illustration", "adobe": 8, "adobe_name": "Graphic Resources", "shutter": "Arts"},
    {"key": "animals", "ko": "동물·반려동물", "en": "Animals and pets", "adobe": 1, "adobe_name": "Animals", "shutter": "Animals/Wildlife"},
    {"key": "food", "ko": "음식/음료", "en": "Food and drink", "adobe": 7, "adobe_name": "Food", "shutter": "Food and Drink"},
    {"key": "lifestyle", "ko": "라이프스타일", "en": "Lifestyle", "adobe": 12, "adobe_name": "Lifestyle", "shutter": "Miscellaneous"},
    {"key": "nature", "ko": "풍경/자연", "en": "Nature landscape", "adobe": 11, "adobe_name": "Landscapes", "shutter": "Nature"},
    {"key": "plants", "ko": "식물·꽃", "en": "Plants and flowers", "adobe": 14, "adobe_name": "Plants and Flowers", "shutter": "Nature"},
    {"key": "industry", "ko": "비즈니스/산업", "en": "Business and industry", "adobe": 10, "adobe_name": "Industry", "shutter": "Industrial"},
    {"key": "tech", "ko": "기술/과학", "en": "Technology and science", "adobe": 19, "adobe_name": "Technology", "shutter": "Technology"},
    {"key": "city", "ko": "건축/도시", "en": "Architecture and city", "adobe": 2, "adobe_name": "Buildings and Architecture", "shutter": "Buildings/Landmarks"},
    {"key": "abstract", "ko": "추상/배경", "en": "Abstract background", "adobe": 8, "adobe_name": "Graphic Resources", "shutter": "Backgrounds/Textures"},
]
CATEGORY_HINT_MAP: Dict[str, Dict[str, Any]] = {c["key"]: c for c in CATEGORY_HINTS}

CATEGORY_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "goods": {"label": "굿즈/소품·키링", "sub": "인형·피규어·문구", "cat": "goods",
              "titleEn": "Cute collectible goods and miniature accessories",
              "descEn": "Close-up studio photo of cute merchandise, miniature collectibles and gift accessories with soft lighting.",
              "titleKo": "귀여운 굿즈와 아기자기한 소품",
              "descKo": "부드러운 조명 아래 놓인 귀여운 굿즈와 미니 소품, 선물용 액세서리 사진입니다.",
              "en": "cute, goods, merchandise, souvenir, keyring, miniature, toy, figurine, gift, stationery, pastel, collectible, decoration, kawaii, indoor, cozy, studio shot, product photography, accessory, aesthetic",
              "ko": "귀여운, 굿즈, 소품, 기념품, 키링, 미니어처, 장난감, 피규어, 선물, 문구, 파스텔, 소장품, 인테리어 소품, 아기자기한, 실내, 감성, 스튜디오, 제품 사진, 액세서리, 캐릭터"},
    "illust": {"label": "캐릭터/일러스트", "sub": "스티커·그림·디자인", "cat": "illust",
               "titleEn": "Cute character illustration and graphic design",
               "descEn": "Playful cute character design and colorful graphic artwork ideal for stickers, cards and digital media.",
               "titleKo": "귀여운 캐릭터 일러스트와 디자인",
               "descKo": "스티커와 카드, 디지털 콘텐츠에 어울리는 아기자기한 캐릭터 일러스트입니다.",
               "en": "character, cute, illustration, graphic, cartoon, mascot, sticker, kawaii, drawing, art, colorful, pastel, playful, charming, icon, badge, creative, design, print, digital art",
               "ko": "캐릭터, 귀여운, 일러스트, 그래픽, 만화, 마스코트, 스티커, 아기자기한, 그림, 아트, 컬러풀, 파스텔, 유쾌한, 아이콘, 배지, 디자인, 인쇄물, 디지털 아트, 창작"},
    "animals": {"label": "반려동물/동물", "sub": "강아지·고양이·새", "cat": "animals",
                "titleEn": "Cute pet animal portrait in natural light",
                "descEn": "Warm close-up portrait of a lovely pet animal resting comfortably indoors.",
                "titleKo": "자연광 아래 사랑스러운 반려동물",
                "descKo": "실내에서 편안하게 쉬고 있는 사랑스러운 반려동물의 따뜻한 모습입니다.",
                "en": "pet, animal, cute, puppy, dog, cat, kitten, furry, adorable, portrait, indoor, cozy, companion, domestic, mammal, soft, playful, happy, lovely, closeup",
                "ko": "반려동물, 동물, 귀여운, 강아지, 개, 고양이, 아기 고양이, 털복숭이, 사랑스러운, 인물, 실내, 포근한, 반려견, 반려묘, 클로즈업, 행복한, 일상"},
    "food": {"label": "음식/카페", "sub": "커피·디저트·식탁", "cat": "food",
             "titleEn": "Cafe table with coffee and dessert top view",
             "descEn": "Top view of a wooden cafe table with a latte, freshly baked bread and a slice of cake.",
             "titleKo": "커피와 디저트가 놓인 카페 식탁",
             "descKo": "라떼와 갓 구운 빵, 케이크가 놓인 나무 카페 식탁을 위에서 담았습니다.",
             "en": "food, cafe, coffee, latte, dessert, bakery, bread, table, restaurant, breakfast, homemade, delicious, fresh, mug, wooden table, cozy, menu, top view",
             "ko": "음식, 카페, 커피, 라떼, 디저트, 베이커리, 빵, 식탁, 레스토랑, 아침식사, 수제, 맛있는, 신선한, 머그컵, 나무 테이블, 아늑한, 메뉴, 위에서 본"},
    "industry": {"label": "지하수/현장·산업", "sub": "시추·관정·장비", "cat": "industry",
                 "titleEn": "Groundwater drilling site with heavy machinery",
                 "descEn": "Engineers operate a drilling rig at a groundwater well construction site on a clear day.",
                 "titleKo": "중장비가 있는 지하수 시추 현장",
                 "descKo": "맑은 날 지하수 관정 공사 현장에서 시추 장비를 운용하는 모습입니다.",
                 "en": "groundwater, water well, drilling, borehole, water pump, construction site, engineer, heavy machinery, pipe, soil, aquifer, environment, industry, infrastructure, survey, safety helmet, fieldwork, groundwater monitoring",
                 "ko": "지하수, 관정, 시추, 착정, 양수기, 공사현장, 엔지니어, 중장비, 파이프, 토양, 대수층, 환경, 산업, 기반시설, 측량, 안전모, 현장작업, 지하수 관측"},
    "city": {"label": "도시/건축", "sub": "스카이라인·건물", "cat": "city",
             "titleEn": "Modern city skyline and architecture at blue hour",
             "descEn": "A modern city skyline in blue hour light with glass facades and warm window lights.",
             "titleKo": "푸른 시간의 현대 도시 스카이라인",
             "descKo": "유리 외벽과 따뜻한 창문 불빛이 어우러진 푸른 시간의 현대 도시 풍경입니다.",
             "en": "city, architecture, building, skyline, urban, street, skyscraper, window, facade, downtown, bridge, modern, concrete, cityscape, viewpoint, blue hour, travel destination, geometric",
             "ko": "도시, 건축, 건물, 스카이라인, 도심, 거리, 마천루, 창문, 외벽, 다운타운, 다리, 현대적, 콘크리트, 도시풍경, 전망, 푸른 시간, 여행지, 기하학"},
    "nature": {"label": "자연/풍경", "sub": "산·바다·하늘", "cat": "nature",
               "titleEn": "Mountain landscape with clear sky and copy space",
               "descEn": "A serene mountain landscape under a clear blue sky, shot with generous copy space for text.",
               "titleKo": "맑은 하늘과 여백이 있는 산 풍경",
               "descKo": "구름 한 점 없는 맑은 하늘 아래, 글자를 넣기 좋은 여백을 남긴 고요한 산 풍경입니다.",
               "en": "nature, landscape, mountain, forest, sky, clouds, sunrise, sunset, outdoors, scenery, green, serene, hiking, national park, blue sky, horizon, travel, copy space, background, seasons",
               "ko": "자연, 풍경, 산, 숲, 하늘, 구름, 일출, 일몰, 야외, 경치, 초록, 고요, 등산, 국립공원, 맑은 하늘, 지평선, 여행, 여백, 배경, 사계절"},
    "abstract": {"label": "추상/배경", "sub": "질감·패턴·여백", "cat": "abstract",
                 "titleEn": "Minimal clean texture and soft background",
                 "descEn": "Clean minimal surface texture with soft tones and generous copy space for graphic design.",
                 "titleKo": "깔끔한 질감과 여백의 배경",
                 "descKo": "디자인 배경이나 텍스트 배치에 활용하기 좋은 부드러운 톤의 미니멀 질감입니다.",
                 "en": "background, texture, pattern, minimal, clean, surface, soft, pastel, gradient, copy space, wallpaper, abstract, modern, simple, template, backdrop, light, aesthetic",
                 "ko": "배경, 질감, 패턴, 미니멀, 깔끔한, 표면, 부드러운, 파스텔, 그라데이션, 여백, 배경화면, 추상, 모던, 심플, 템플릿, 디자인 배경"},
}

KO_DICT: Dict[str, str] = {
    "water": "물", "groundwater": "지하수", "well": "관정", "drill": "시추", "drilling": "시추", "borehole": "착정",
    "pump": "펌프", "pipe": "파이프", "soil": "토양", "site": "현장", "engineer": "엔지니어", "safety": "안전",
    "mountain": "산", "sea": "바다", "ocean": "바다", "beach": "해변", "forest": "숲", "sky": "하늘", "sunset": "일몰",
    "sunrise": "일출", "river": "강", "lake": "호수", "tree": "나무", "flower": "꽃", "park": "공원", "snow": "눈", "rain": "비",
    "city": "도시", "street": "거리", "building": "건물", "architecture": "건축", "skyline": "스카이라인", "tower": "타워",
    "bridge": "다리", "urban": "도심", "cafe": "카페", "coffee": "커피", "latte": "라떼", "food": "음식", "bread": "빵",
    "cake": "케이크", "dessert": "디저트", "tea": "차", "table": "테이블", "tech": "기술", "laptop": "노트북", "phone": "휴대폰",
    "robot": "로봇", "lab": "실험실", "science": "과학", "texture": "질감", "pattern": "패턴", "background": "배경",
    "cute": "귀여운", "goods": "굿즈", "merchandise": "굿즈", "souvenir": "기념품", "keyring": "키링", "keychain": "키링",
    "doll": "인형", "plush": "인형", "figure": "피규어", "figurine": "피규어", "toy": "장난감", "sticker": "스티커",
    "stationery": "문구", "gift": "선물", "character": "캐릭터", "mascot": "마스코트", "miniature": "미니어처",
    "pastel": "파스텔", "pouch": "파우치", "mug": "머그컵", "tumbler": "텀블러", "badge": "배지", "pin": "핀배지",
    "cat": "고양이", "dog": "강아지", "puppy": "강아지", "pet": "반려동물", "plant": "식물", "pot": "화분",
}

KO_TO_EN: Dict[str, str] = {
    "귀여운": "cute", "굿즈": "goods", "소품": "accessories", "기념품": "souvenir", "키링": "keyring",
    "열쇠고리": "keychain", "인형": "plush doll", "피규어": "figurine", "장난감": "toy", "스티커": "sticker",
    "문구": "stationery", "선물": "gift", "캐릭터": "character", "마스코트": "mascot", "미니어처": "miniature",
    "파스텔": "pastel", "파우치": "pouch", "머그컵": "mug", "텀블러": "tumbler", "배지": "badge",
    "고양이": "cat", "강아지": "dog", "반려동물": "pet", "동물": "animal", "새": "bird",
    "꽃": "flower", "식물": "plant", "화분": "potted plant", "나무": "tree",
    "카페": "cafe", "커피": "coffee", "라떼": "latte", "음식": "food", "빵": "bread", "케이크": "cake", "디저트": "dessert",
    "지하수": "groundwater", "관정": "water well", "시추": "drilling", "현장": "site", "공사": "construction",
    "산": "mountain", "바다": "sea", "해변": "beach", "숲": "forest", "하늘": "sky", "노을": "sunset", "호수": "lake",
    "도시": "city", "건물": "building", "거리": "street", "야경": "night view", "다리": "bridge",
    "배경": "background", "질감": "texture", "패턴": "pattern", "책상": "desk", "실내": "indoor",
}

# 화소 대비 용량(bit/px)으로 '압축본을 키운' 파일(업스케일)을 가려낸다 — 화질 반려 위험.
# 20MP 이상 고화소 카메라 원본은 제외한다(단색 배경·HEIF·고효율 JPEG이면 2MB대도 정상).
# 20MP 미만에서도 폰 촬영본은 1.0~1.3 bit/px가 정상이라, 용량까지 작거나 극단적으로 낮을 때만 경고한다.
Q_EXTREME_BPP = 0.75
Q_SMALL_BYTES = 3 * 1024 * 1024
Q_SMALL_BPP = 1.5
Q_HIGHRES_MP = 20.0

# 100% 등배(1:1) 타일 초점 실측
FOCUS_TILE = 384          # 100% 등배 타일 한 변(px)
FOCUS_GRID = 4            # 4×4 = 16 타일
FOCUS_FAIL = 25.0         # Lap p90 < 25 → 초점 흐림(반려 위험)
FOCUS_WARN = 60.0         # < 60 → 약간 무름(주의)
FOCUS_LOWTEX = 8.0        # 가장 높은 타일 대비(표준편차)가 이보다 낮으면 저대비 → 판정 보류
FOCUS_NOISE_WARN = 4.5    # 평탄부 고주파 잔차 σ
FOCUS_NOISE_FAIL = 9.0


# ---------------------------------------------------------------------------
# 프리셋 정의
# ---------------------------------------------------------------------------
# 모든 값은 "스톡 안전 범위" 안에서 설계되었습니다.
#  - 과채도 금지: vibrance 위주 + saturation_cap 으로 상한 제한
#  - 할로 방지  : sharpen_threshold 로 강한 엣지에서는 샤프닝을 건너뜀
#  - 클리핑 방지: highlight_protect / shadow_lift 로 여유를 남김
PRESETS: Dict[str, Dict[str, Any]] = {
    "natural_commercial": {
        "label": "Natural Commercial",
        "label_ko": "균형 잡힌 표준 상업 스톡 톤",
        "desc": "가장 무난한 기본값. 화이트밸런스와 노출만 정돈하고 색은 거의 건드리지 않아 "
                "디자이너가 2차 편집하기 좋습니다.",
        "wb_strength": 0.75,
        "exposure": 0.04,
        "highlight_protect": 0.45,
        "shadow_lift": 0.28,
        "contrast": 1.04,
        "vibrance": 0.20,
        "saturation_cap": 0.88,
        "chroma_nr": 0.25,
        "sharpen": 0.30,
        "sharpen_threshold": 0.045,
        "black_point": 0.004,
        "warmth": 0.0,
    },
    "bright_airy": {
        "label": "Bright & Airy",
        "label_ko": "밝고 깨끗한 라이프스타일/인테리어 톤",
        "desc": "하이키 톤. 밝기를 살짝 올리고 암부를 부드럽게 들어 올려 깨끗한 느낌을 냅니다. "
                "흰 벽·침구·카페 소품 사진에 적합합니다.",
        "wb_strength": 0.85,
        "exposure": 0.20,
        "highlight_protect": 0.60,
        "shadow_lift": 0.42,
        "contrast": 1.00,
        "vibrance": 0.26,
        "saturation_cap": 0.86,
        "chroma_nr": 0.20,
        "sharpen": 0.22,
        "sharpen_threshold": 0.05,
        "black_point": 0.000,
        "warmth": 0.006,
    },
    "crisp_architecture": {
        "label": "Crisp Architecture & Product",
        "label_ko": "선명한 디테일·중립 화이트밸런스",
        "desc": "건축·제품·산업 사진용. 화이트밸런스를 중립으로 강하게 잡고 대비와 디테일을 "
                "살리되, 엣지 할로는 임계값으로 억제합니다.",
        "wb_strength": 0.95,
        "exposure": 0.02,
        "highlight_protect": 0.50,
        "shadow_lift": 0.20,
        "contrast": 1.10,
        "vibrance": 0.12,
        "saturation_cap": 0.85,
        "chroma_nr": 0.30,
        "sharpen": 0.55,
        "sharpen_threshold": 0.030,
        "black_point": 0.006,
        "warmth": 0.0,
    },
    "clean_editorial": {
        "label": "Clean Editorial",
        "label_ko": "부드러운 대비·필름 과장 없는 다큐/여행 톤",
        "desc": "다큐·여행·보도성 스톡용. 대비를 낮추고 색은 억제해 사실적이고 차분한 톤을 "
                "만듭니다. 그림 같은 과장이 없습니다.",
        "wb_strength": 0.70,
        "exposure": 0.00,
        "highlight_protect": 0.65,
        "shadow_lift": 0.32,
        "contrast": 0.98,
        "vibrance": 0.14,
        "saturation_cap": 0.82,
        "chroma_nr": 0.25,
        "sharpen": 0.25,
        "sharpen_threshold": 0.05,
        "black_point": 0.002,
        "warmth": 0.0,
    },
    "copy_space_neutral": {
        "label": "Copy Space / Neutral Soft",
        "label_ko": "텍스트 배치용 여백 사진에 어울리는 차분한 톤",
        "desc": "카피 스페이스용. 대비·채도를 낮춰 텍스트를 얹어도 시끄럽지 않게, "
                "밝은 여백이 살아나도록 만듭니다.",
        "wb_strength": 0.80,
        "exposure": 0.10,
        "highlight_protect": 0.50,
        "shadow_lift": 0.45,
        "contrast": 0.94,
        "vibrance": 0.08,
        "saturation_cap": 0.78,
        "chroma_nr": 0.30,
        "sharpen": 0.18,
        "sharpen_threshold": 0.055,
        "black_point": 0.000,
        "warmth": 0.0,
    },
}

PRESET_ORDER = [
    "natural_commercial",
    "bright_airy",
    "crisp_architecture",
    "clean_editorial",
    "copy_space_neutral",
]

# 슬라이더 및 안전 가드 범위
PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "wb_strength": (0.0, 1.0),
    "exposure": (-0.60, 0.60),
    "highlight_protect": (0.0, 1.0),
    "shadow_lift": (0.0, 1.0),
    "contrast": (0.85, 1.22),
    "vibrance": (0.0, 0.60),
    "saturation_cap": (0.60, 1.00),
    "chroma_nr": (0.0, 1.0),
    "sharpen": (0.0, 0.80),
    "sharpen_threshold": (0.0, 0.15),
    "black_point": (0.0, 0.02),
    "warmth": (-0.02, 0.02),
}

# 과보정 방지 가드: 스톡 제출용 상한 (사용자가 아무리 올려도 이 선을 넘지 않음)
GUARD_RANGES: Dict[str, Tuple[float, float]] = {
    "wb_strength": (0.0, 1.0),
    "exposure": (-0.35, 0.40),
    "highlight_protect": (0.0, 1.0),
    "shadow_lift": (0.0, 0.65),
    "contrast": (0.90, 1.14),
    "vibrance": (0.0, 0.38),
    "saturation_cap": (0.72, 1.00),
    "chroma_nr": (0.0, 0.80),
    "sharpen": (0.0, 0.62),
    "sharpen_threshold": (0.02, 0.15),
    "black_point": (0.0, 0.012),
    "warmth": (-0.012, 0.012),
}

DEFAULTS: Dict[str, float] = {k: float(PRESETS["natural_commercial"][k]) for k in PARAM_RANGES}


# ---------------------------------------------------------------------------
# 유틸
# ---------------------------------------------------------------------------
def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sanitize_params(params: Optional[Dict[str, Any]] = None, guard: bool = True) -> Dict[str, float]:
    """파라미터를 사전 정의된 범위(가드 적용 시 스톡 안전 범위)로 정규화합니다."""
    out: Dict[str, float] = {}
    src = dict(DEFAULTS)
    if params:
        for k, v in params.items():
            if k in PARAM_RANGES and isinstance(v, (int, float)):
                src[k] = float(v)
    for key, (low, high) in PARAM_RANGES.items():
        val = float(src.get(key, DEFAULTS[key]))
        if guard:
            gl, gh = GUARD_RANGES[key]
            val = clamp(val, max(low, gl), min(high, gh))
        else:
            val = clamp(val, low, high)
        out[key] = val
    return out


def preset_params(key: str, guard: bool = True) -> Dict[str, float]:
    return sanitize_params(PRESETS.get(key, PRESETS["natural_commercial"]), guard=guard)


def _gcd_ratio(w: int, h: int) -> str:
    g = math.gcd(int(w), int(h)) or 1
    rw, rh = w // g, h // g
    if rw > 40 or rh > 40:  # 기약분수가 너무 복잡하면 소수비로 표기
        return f"{w / h:.2f}:1"
    return f"{rw}:{rh}"


def _icc_description(icc_bytes: Optional[bytes]) -> Optional[str]:
    if not icc_bytes:
        return None
    try:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        return (ImageCms.getProfileDescription(prof) or "").strip() or None
    except Exception:
        return None


def _is_srgb_ish(desc: Optional[str]) -> bool:
    if not desc:
        return True  # 프로필 없음 = 대부분 sRGB 로 가정
    d = desc.lower()
    return ("srgb" in d) or ("iec61966" in d) or ("apple rgb" in d)


# ---------------------------------------------------------------------------
# 이미지 로드
# ---------------------------------------------------------------------------
def load_image(source: Any) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    경로 / bytes / file-like 어디서든 열어 EXIF 회전을 적용한 RGB 이미지와 메타 정보를 돌려줍니다.
    투명 PNG 는 흰 배경에 합성하고, CMYK/비 sRGB 프로필은 sRGB 로 변환합니다.
    """
    img = Image.open(source)
    img.load()
    fmt = (img.format or "UNKNOWN").upper()
    icc = img.info.get("icc_profile")
    exif_raw = img.info.get("exif")
    icc_desc = _icc_description(icc)

    # 투명 알파가 실제로 있는지(가장 투명한 픽셀의 알파 < 250) 미리 확인
    has_alpha = False
    if img.mode in ("RGBA", "LA", "P"):
        try:
            has_alpha = int(img.convert("RGBA").getchannel("A").getextrema()[0]) < 250
        except Exception:
            has_alpha = "transparency" in img.info

    info: Dict[str, Any] = {
        "format": fmt,
        "source_mode": img.mode,
        "icc_profile": icc,
        "icc_name": icc_desc,
        "is_srgb": _is_srgb_ish(icc_desc),
        "exif_bytes": exif_raw,
        "has_exif": bool(exif_raw),
        "has_icc": bool(icc),
        "has_alpha": bool(has_alpha),
        "is_png": fmt == "PNG",
        "converted": [],
    }

    # EXIF 회전
    try:
        rotated = ImageOps.exif_transpose(img)
        if rotated is not None and rotated is not img:
            img = rotated
            info["converted"].append("EXIF 회전 적용")
    except Exception:
        pass

    # 알파 합성 / 색공간 변환
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
        info["converted"].append("투명 영역 흰색 합성")
    elif img.mode == "CMYK":
        converted = False
        if icc:
            try:
                src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                dst_prof = ImageCms.createProfile("sRGB")
                img = ImageCms.profileToProfile(img, src_prof, dst_prof, outputMode="RGB")
                converted = True
            except Exception:
                converted = False
        if not converted:
            img = img.convert("RGB")
        info["converted"].append("CMYK → sRGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
        info["converted"].append(f"{info['source_mode']} → RGB")

    return img, info


def convert_to_srgb(img: Image.Image, icc_bytes: Optional[bytes]) -> Image.Image:
    """비 sRGB ICC 프로필을 sRGB 로 변환합니다(가능할 때만)."""
    if not icc_bytes or _is_srgb_ish(_icc_description(icc_bytes)):
        return img
    try:
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        dst_prof = ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(img, src_prof, dst_prof, outputMode="RGB")
    except Exception:
        return img


def strip_gps(exif_bytes: Optional[bytes]) -> Optional[bytes]:
    """EXIF 에서 GPS(위치) 정보만 제거합니다. 실패하면 None(메타데이터 전체 제거)을 돌려줍니다."""
    if not exif_bytes:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
        # 34853 = GPSInfo IFD 포인터
        try:
            exif.pop(34853, None)
        except Exception:
            pass
        try:
            exif.pop(0x8825, None)
        except Exception:
            pass
        return exif.tobytes()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1) Pre-flight 진단
# ---------------------------------------------------------------------------
def _box_blur(a: np.ndarray, radius: int = 1) -> np.ndarray:
    """float32 2D 배열의 분리형 박스 블러(엣지 패딩)."""
    if radius < 1:
        return a
    k = 2 * radius + 1
    p = np.pad(a, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.cumsum(p, axis=0, dtype=np.float32)
    cs = np.vstack([np.zeros((1, cs.shape[1]), np.float32), cs])
    out = (cs[k:] - cs[:-k]) / k
    cs = np.cumsum(out, axis=1, dtype=np.float32)
    cs = np.hstack([np.zeros((cs.shape[0], 1), np.float32), cs])
    return (cs[:, k:] - cs[:, :-k]) / k


def _laplacian_sigma(gray01: np.ndarray) -> float:
    lap = (4.0 * gray01[1:-1, 1:-1]
           - gray01[:-2, 1:-1] - gray01[2:, 1:-1]
           - gray01[1:-1, :-2] - gray01[1:-1, 2:])
    return float(lap.std())


def _noise_sigma(gray01: np.ndarray) -> float:
    """평탄 영역의 고주파 잔차(MAD 기반)로 노이즈를 추정합니다(0~1 스케일).

    표준편차는 디테일 많은 사진에서 과대평가되므로, 하위 15% 평탄 영역의
    중위절대편차(MAD)를 씨서 질감과 노이즈를 구분합니다.
    """
    blur = _box_blur(gray01, 1)
    resid = gray01 - blur
    gy, gx = np.gradient(blur)
    grad = np.hypot(gx, gy)
    flat = grad <= float(np.percentile(grad, 15))
    sample = resid[flat] if int(flat.sum()) >= 200 else resid.ravel()
    return float(np.median(np.abs(sample)) * 1.4826)


def _chroma_noise_sigma(arr: np.ndarray) -> float:
    """Cb/Cr 채널의 고주파 잔차(MAD)로 색 노이즈를 추정합니다(0~1 스케일)."""
    h, w = arr.shape[:2]
    step = max(1, int(math.sqrt((h * w) / 1_500_000)))
    sub = arr[::step, ::step].astype(np.float32) / 255.0
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    vals = []
    for ch in (cb, cr):
        blur = _box_blur(ch, 1)
        resid = ch - blur
        gy, gx = np.gradient(blur)
        grad = np.hypot(gx, gy)
        flat = grad <= float(np.percentile(grad, 15))
        sample = resid[flat] if int(flat.sum()) >= 200 else resid.ravel()
        vals.append(float(np.median(np.abs(sample)) * 1.4826))
    return float(np.mean(vals))


def measure_image(img: Image.Image, info: Optional[Dict[str, Any]] = None,
                  source_size_bytes: Optional[int] = None) -> Dict[str, Any]:
    """로컬 정량 지표를 모두 계산해 딕셔너리로 돌려줍니다."""
    info = info or {}
    img = img.convert("RGB") if img.mode != "RGB" else img
    w, h = img.size
    mp = (w * h) / 1_000_000.0

    arr = np.asarray(img, dtype=np.uint8)
    gray_full = np.asarray(img.convert("L"), dtype=np.uint8)   # 8bit 휘도(대용량에서도 가벼움)

    # 히스토그램 기반 지표(대형 이미지는 서브샘플)
    step = max(1, int(math.sqrt((w * h) / 2_000_000)))
    lum_sub = gray_full[::step, ::step]
    mean_luma = float(lum_sub.mean() / 255.0)
    p01, p50, p99 = (float(np.percentile(lum_sub, p) / 255.0) for p in (1, 50, 99))
    highlight_pct = float((lum_sub >= 250).mean() * 100.0)
    shadow_pct = float((lum_sub <= 4).mean() * 100.0)
    pure_white_pct = float((arr[::step, ::step].min(axis=2) >= 254).mean() * 100.0)

    # 선명도: 해상도 의존성을 줄이기 위해 장변 1600px 로 정규화한 뒤 측정
    scale = min(1.0, 1600.0 / max(w, h))
    if scale < 1.0:
        sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
        gray_small = np.asarray(img.convert("L").resize((sw, sh), Image.LANCZOS), dtype=np.float32) / 255.0
    else:
        gray_small = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    lap_sigma = _laplacian_sigma(gray_small)
    lap_var = lap_sigma ** 2

    # 노이즈: 네이티브 해상도 중앙 크롭(최대 1400px)
    cw, ch = min(w, 1400), min(h, 1400)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop_gray = gray_full[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
    noise_sigma = _noise_sigma(crop_gray)
    chroma_sigma = _chroma_noise_sigma(arr[y0:y0 + ch, x0:x0 + cw])

    # 색 성향
    sub = arr[::step, ::step].astype(np.float32)
    r_mean, g_mean, b_mean = (float(sub[:, :, i].mean()) for i in range(3))
    gray_ref = (0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean) or 1.0
    cast = {
        "r": (r_mean - gray_ref) / gray_ref,
        "g": (g_mean - gray_ref) / gray_ref,
        "b": (b_mean - gray_ref) / gray_ref,
    }
    max_cast = max(abs(v) for v in cast.values())

    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    sat_mean = float(sat.mean())
    hot_pct = float((sat > 0.92).mean() * 100.0)

    file_mb = (source_size_bytes / (1024 * 1024)) if source_size_bytes else None

    metrics: Dict[str, Any] = {
        "width": w,
        "height": h,
        "megapixels": mp,
        "aspect_label": _gcd_ratio(w, h),
        "aspect_value": round(w / h, 4),
        "orientation": "가로" if w >= h else "세로",
        "min_side": min(w, h),
        "max_side": max(w, h),
        "format": info.get("format", "UNKNOWN"),
        "source_mode": info.get("source_mode", ""),
        "icc_name": info.get("icc_name"),
        "is_srgb": info.get("is_srgb", True),
        "has_exif": info.get("has_exif", False),
        "file_size_mb": file_mb,
        "mean_luma": round(mean_luma, 4),
        "median_luma": round(p50, 4),
        "p01_luma": round(p01, 4),
        "p99_luma": round(p99, 4),
        "dynamic_range": round(p99 - p01, 4),
        "highlight_clip_pct": round(highlight_pct, 3),
        "pure_white_pct": round(pure_white_pct, 3),
        "shadow_clip_pct": round(shadow_pct, 3),
        "laplacian_sigma": round(lap_sigma, 5),
        "laplacian_var": round(lap_var, 8),
        "noise_sigma": round(noise_sigma, 5),
        "chroma_noise_sigma": round(chroma_sigma, 5),
        "saturation_mean": round(sat_mean, 4),
        "oversaturated_pct": round(hot_pct, 3),
        "color_cast": {k: round(v, 4) for k, v in cast.items()},
        "color_cast_max": round(max_cast, 4),
    }
    metrics["sharpness_score"] = _sharpness_score(lap_sigma)
    metrics["noise_score"] = _noise_score(noise_sigma, chroma_sigma)
    return metrics


def _sharpness_score(lap_sigma: float) -> int:
    """라플라시안 표준편차(장변 1600px 정규화) → 0~100 선명도 점수."""
    # 실측 기준: 가우시안 흐림 3px ≈ 0.007, 약간 무름 ≈ 0.02, 보통 0.045, 선명 0.09+
    lo, hi = 0.008, 0.090
    v = math.log10(max(lap_sigma, 1e-6))
    lo_l, hi_l = math.log10(lo), math.log10(hi)
    score = (v - lo_l) / (hi_l - lo_l) * 100.0
    return int(round(clamp(score, 0, 100)))


def _noise_score(noise_sigma: float, chroma_sigma: float) -> int:
    """노이즈(0~1 MAD 잔차) → 0~100 '깨끗함' 점수(높을수록 깨끗)."""
    # 8bit 환산: 0.4 미만은 매우 깨끗, 5.0 이상이면 심한 노이즈
    combined = (noise_sigma * 255.0) * 0.80 + (chroma_sigma * 255.0) * 0.50
    score = 100.0 - (combined - 0.40) / (5.00 - 0.40) * 100.0
    return int(round(clamp(score, 0, 100)))


def _status(sev: str) -> str:
    return {"pass": "통과", "warn": "주의", "fail": "위험", "info": "참고"}[sev]


# ---------------------------------------------------------------------------
# 100% 등배(1:1) 타일 초점 · 평탄부 노이즈 · RGB 클리핑 실측
# ---------------------------------------------------------------------------
# 다운스케일 미리보기에서 잰 선명도는 초점이 흐린 고해상도 사진도 통과시켰다.
# 실제 제출 파일과 같은 100%(1:1) 픽셀 타일 16개를 4×4로 떼어 Laplacian variance ·
# Sobel 기울기 · 평탄부 노이즈 · RGB 클리핑을 측정한다.
def _pct_linear(values: Sequence[float], q: float) -> float:
    """JS pctOf 와 같은 선형 보간 분위수."""
    if not len(values):
        return 0.0
    a = np.sort(np.asarray(values, dtype=np.float64))
    pos = (a.size - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return float(a[lo] + (a[hi] - a[lo]) * (pos - lo))


def measure_focus_100(img: Image.Image, tile_side: int = FOCUS_TILE,
                      grid: int = FOCUS_GRID) -> Optional[Dict[str, Any]]:
    """100% 등배 타일 실측. 이미지가 너무 작으면(타일 64px 미만) None."""
    w, h = img.size
    T = min(int(tile_side), w, h)
    if not w or not h or T < 64:
        return None
    work = img if img.mode == "RGB" else img.convert("RGB")
    G = int(grid)
    lap_vars: List[float] = []
    sobel_means: List[float] = []
    tex_vars: List[float] = []
    noise_vals: List[float] = []
    center_laps: List[float] = []
    hi_count = lo_count = px_count = 0
    mid0, mid1 = G // 2 - 1, G // 2

    for gy in range(G):
        for gx in range(G):
            cxp = int(round((gx + 0.5) * w / G))
            cyp = int(round((gy + 0.5) * h / G))
            x0 = max(0, min(w - T, cxp - (T >> 1)))
            y0 = max(0, min(h - T, cyp - (T >> 1)))
            t = np.asarray(work.crop((x0, y0, x0 + T, y0 + T)), dtype=np.float32)
            r, g, b = t[:, :, 0], t[:, :, 1], t[:, :, 2]
            L = 0.299 * r + 0.587 * g + 0.114 * b
            mx = np.maximum(np.maximum(r, g), b)
            hi_count += int((mx >= 252).sum())
            lo_count += int((mx <= 3).sum())
            px_count += T * T
            tex_vars.append(float(L.var()))

            c = L[1:-1, 1:-1]
            l = L[1:-1, :-2]
            rr = L[1:-1, 2:]
            u = L[:-2, 1:-1]
            d = L[2:, 1:-1]
            lap = 4.0 * c - l - rr - u - d
            lv = float(lap.var())
            lap_vars.append(lv)
            if mid0 <= gy <= mid1 and mid0 <= gx <= mid1:
                center_laps.append(lv)
            sxx = (L[:-2, 2:] + 2.0 * rr + L[2:, 2:]) - (L[:-2, :-2] + 2.0 * l + L[2:, :-2])
            syy = (L[2:, :-2] + 2.0 * d + L[2:, 2:]) - (L[:-2, :-2] + 2.0 * u + L[:-2, 2:])
            sobel_means.append(float((np.sqrt(sxx * sxx + syy * syy) / 8.0).mean()))
            flat = (np.abs(rr - l) + np.abs(d - u)) < 6.0
            ncnt = int(flat.sum())
            if ncnt > 300:
                res = c[flat] - 0.25 * (l[flat] + rr[flat] + u[flat] + d[flat])
                noise_vals.append(float(np.sqrt((res * res).mean())))

    if not lap_vars:
        return None
    lap_p90 = _pct_linear(lap_vars, 0.9)
    sobel_p90 = _pct_linear(sobel_means, 0.9)
    tex_max = math.sqrt(max(0.0, _pct_linear(tex_vars, 1.0)))
    noise_sigma = _pct_linear(noise_vals, 0.5) if noise_vals else None
    sharp_frac = sum(1 for v in lap_vars if v >= FOCUS_WARN) / len(lap_vars)

    if tex_max < FOCUS_LOWTEX:
        state = "info"
    elif lap_p90 < FOCUS_FAIL:
        state = "fail"
    elif lap_p90 < FOCUS_WARN:
        state = "warn"
    elif sharp_frac < 0.2:
        state = "warn"
    else:
        state = "pass"

    return {
        "tiles": len(lap_vars),
        "tile": T,
        "lap_med": round(_pct_linear(lap_vars, 0.5), 2),
        "lap_p90": round(lap_p90, 2),
        "lap_max": round(float(max(lap_vars)), 2),
        "lap_center": round(_pct_linear(center_laps, 0.5) if center_laps else 0.0, 2),
        "sharp_frac": round(sharp_frac, 3),
        "sobel_p90": round(sobel_p90, 3),
        "sobel_max": round(float(max(sobel_means)), 3),
        "tex_max": round(tex_max, 2),
        "noise_sigma": None if noise_sigma is None else round(float(noise_sigma), 3),
        "hi_rgb_pct": round(hi_count / px_count * 100.0, 3) if px_count else 0.0,
        "lo_rgb_pct": round(lo_count / px_count * 100.0, 3) if px_count else 0.0,
        "focus_state": state,
    }


def focus_noise_state(noise_sigma: Optional[float]) -> str:
    if noise_sigma is None:
        return "info"
    if noise_sigma > FOCUS_NOISE_FAIL:
        return "fail"
    if noise_sigma > FOCUS_NOISE_WARN:
        return "warn"
    return "pass"


# ---------------------------------------------------------------------------
# 화소 대비 용량(bit/px) — 압축본·업스케일 가려내기 (20MP 이상은 제외)
# ---------------------------------------------------------------------------
def _fmt_mb(nbytes: int) -> str:
    if not nbytes:
        return "–"
    mb = nbytes / 1048576.0
    if mb >= 10:
        return f"{mb:.1f}MB"
    if mb >= 1:
        return f"{mb:.2f}MB"
    return f"{round(nbytes / 1024)}KB"


def quality_risk(width: int, height: int, nbytes: Optional[int]) -> Optional[Dict[str, Any]]:
    if not width or not height or not nbytes:
        return None
    bpp = nbytes * 8.0 / (width * height)
    mp = width * height / 1e6
    high_res = mp >= Q_HIGHRES_MP
    extreme = (not high_res) and bpp < Q_EXTREME_BPP
    small = (not high_res) and nbytes < Q_SMALL_BYTES and bpp < Q_SMALL_BPP
    low = extreme or small
    short = None
    if extreme:
        short = (f"화소에 비해 용량이 아주 적습니다({_fmt_mb(nbytes)} · {bpp:.2f} bit/px). "
                 "압축본을 키운 파일(업스케일)일 가능성이 큽니다 — 원본 파일로 다시 불러오세요.")
    elif small:
        short = (f"화소에 비해 용량이 적습니다({_fmt_mb(nbytes)} · {bpp:.2f} bit/px). "
                 "메신저로 오간 압축본을 키운 파일이면 화질 반려 위험이 큽니다 — 원본 파일로 다시 불러오세요.")
    return {
        "bpp": round(bpp, 3), "mp": round(mp, 2), "low": bool(low),
        "level": "high" if extreme else ("mid" if small else None),
        "high_res": bool(high_res), "short": short, "bytes": int(nbytes),
    }


# ---------------------------------------------------------------------------
# 5사 사진 규격 판정 (AI 모드면 어도비·미리캔버스만 보고 나머지는 자동 차단)
# ---------------------------------------------------------------------------
def dims_from(width: int, height: int, nbytes: int = 0) -> Dict[str, Any]:
    return {"w": int(width), "h": int(height), "mp": width * height / 1e6, "bytes": int(nbytes or 0)}


def spec_verdict(key: str, dims: Optional[Dict[str, Any]]) -> Dict[str, str]:
    sp = SITE_SPECS.get(key)
    if not sp or not dims or not dims.get("w"):
        return {"state": "info", "label": "확인 불가", "why": "화소 정보가 없습니다"}
    fail: List[str] = []
    warn: List[str] = []
    short_low = False
    w, h = int(dims["w"]), int(dims["h"])
    mp = float(dims["mp"])
    nbytes = int(dims.get("bytes") or 0)
    if sp["min_mp"] and mp < sp["min_mp"]:
        fail.append(f"화소 {mp:.2f}MP < 최소 {sp['min_mp']:g}MP")
        short_low = True
    if sp["max_mp"] and mp > sp["max_mp"]:
        fail.append(f"화소 {mp:.1f}MP > 최대 {sp['max_mp']:g}MP")
    if sp["min_px"] and min(w, h) < sp["min_px"]:
        fail.append(f"짧은 변 {min(w, h)}px < 최소 {sp['min_px']}px")
        short_low = True
    if sp["max_px"] and max(w, h) > sp["max_px"]:
        fail.append(f"긴 변 {max(w, h)}px > 최대 {sp['max_px']}px")
    if sp["max_mb"] and nbytes > sp["max_mb"] * 1048576:
        fail.append(f"용량 {_fmt_mb(nbytes)} > 최대 {sp['max_mb']:g}MB")
    if sp["min_mb"] and nbytes and nbytes < sp["min_mb"] * 1048576:
        warn.append(f"용량 {_fmt_mb(nbytes)} < {sp['min_mb']:g}MB — 이 JPG는 업로드가 막힙니다")
    if fail:
        why = " · ".join(fail) + (" — 업스케일해서 채워도 화질 반려 위험이 큽니다" if short_low else "")
        return {"state": "fail", "label": "규격 미달", "why": why}
    if warn:
        return {"state": "warn", "label": "주의", "why": " · ".join(warn)}
    if key == "tongro":
        return {"state": "warn", "label": "규격 충족 · 색상 확인",
                "why": "JPG · 4MP 이상 · 용량 충족. 다만 통로이미지는 300dpi · Adobe RGB를 요구합니다 — "
                       "sRGB이고 300dpi 표기가 없으면 제출 전 프로파일·해상도 변환을 확인하세요. 키워드 7개 이상, 설명 5~200자."}
    return {"state": "pass", "label": "규격 충족", "why": ""}


def evaluate_site_specs(dims: Optional[Dict[str, Any]], asset_type: str = "photo",
                        has_alpha: bool = False) -> Dict[str, Any]:
    """5사(또는 AI 모드 2사 + 차단 3사) 규격 판정 행과 요약."""
    rows: List[Dict[str, Any]] = []
    fail_n = warn_n = 0
    if asset_type == "ai":
        v_a = spec_verdict("adobe", dims)
        a_ok = v_a["state"] == "pass"
        rows.append({
            "key": "adobe", "abbr": "A", "name": "어도비 스톡",
            "line": SITE_SPECS["adobe"]["line"] + " · AI 라벨 필수",
            "state": v_a["state"],
            "label": "제출 가능 (AI 라벨 필수)" if a_ok else v_a["label"],
            "why": ("제출 시 기여자 포털에서 'Created using generative AI tools' 체크 필수(누락 시 반려). "
                    "실존 인물·재산이 보이면 'People and Property are fictional'도 체크. "
                    "제목·키워드에 'generative AI'·프롬프트 파라미터 금지.") if a_ok else v_a["why"],
        })
        v_m = spec_verdict("miricanvas", dims)
        m_ok = v_m["state"] == "pass"
        m_why = ("제출 시 '생성형 AI로 만든 콘텐츠라면 체크해주세요' 필수 — 미체크 시 계약 해지·로열티 반환. "
                 "실사 촬영본처럼 보이는 AI만 '사진' 제출 가능; 그래픽·일러스트형은 배경을 제거한 PNG 요소·SVG 요소로만."
                 + (" 이 파일은 투명 PNG라 'PNG 요소'로 제출할 수 있습니다." if has_alpha
                    else " 이 파일은 배경이 있어 '사진'으로만 제출됩니다(실사형이 아니면 반려).")) if m_ok else v_m["why"]
        rows.append({
            "key": "miricanvas", "abbr": "M", "name": "미리캔버스",
            "line": SITE_SPECS["miricanvas"]["line"],
            "state": v_m["state"],
            "label": "제출 가능 (AI 사용 체크 필수)" if m_ok else v_m["label"],
            "why": m_why,
        })
        for key, label, why in (
            ("shutterstock", "기고자 AI 생성물 제출 불가 (2025-07-16 공지)",
             "셔터스톡은 기고자의 AI 생성물 제출을 받지 않습니다. 업로드·제출하지 마세요."),
            ("crowdpic", "AI 생성·편집·재가공 이미지 업로드·판매 금지",
             "AI로 생성·편집·재가공한 이미지는 업로드·판매할 수 없습니다. 적발 시 탈퇴 및 법적 책임."),
            ("tongro", "공식 업로드 가이드: AI 생성 콘텐츠 등록 금지",
             "공식 업로드 가이드의 등록 금지 항목에 'AI(인공지능)로 생성된 콘텐츠' 명시. 단, 기여자 약관(2026-05-01 시행)은 "
             "AI 생성 콘텐츠를 종류로 두고 독점 배포·라이선스 증빙 조항을 두어 엇갈립니다 — 올리기 전에 "
             "photo@tongro.co.kr · 02-2270-1749로 확인하세요. 일단 자동 차단합니다."),
        ):
            sp = SITE_SPECS[key]
            rows.append({"key": key, "abbr": sp["abbr"], "name": sp["name"], "line": label,
                         "state": "fail", "label": "제출 금지 — AI 생성물 불가", "why": why, "blocked": True})
        for r in rows[:2]:
            if r["state"] == "fail":
                fail_n += 1
            elif r["state"] == "warn":
                warn_n += 1
        if a_ok and m_ok:
            summary = ("어도비 스톡 · 미리캔버스 2곳 제출 가능 — 어도비 'AI 라벨'·미리캔버스 'AI 사용 체크' 필수 · "
                       "셔터스톡·크라우드픽·통로이미지 자동 차단")
        elif a_ok or m_ok:
            summary = (("어도비 스톡" if a_ok else "미리캔버스") + " 1곳만 제출 가능 — 나머지 1곳 규격 미달 · "
                       "셔터스톡·크라우드픽·통로이미지 제출 금지")
        else:
            summary = ("어도비·미리캔버스 모두 규격 미달 — 이 파일로는 제출할 수 없습니다 · "
                       "셔터스톡·크라우드픽·통로이미지 제출 금지")
        return {"rows": rows, "fail": fail_n, "warn": warn_n, "summary": summary}

    for key in SITE_KEYS:
        sp = SITE_SPECS[key]
        v = spec_verdict(key, dims)
        if v["state"] == "fail":
            fail_n += 1
        elif v["state"] == "warn":
            warn_n += 1
        rows.append({"key": key, "abbr": sp["abbr"], "name": sp["name"], "line": sp["line"],
                     "state": v["state"], "label": v["label"], "why": v["why"]})
    if fail_n:
        summary = f"5사 중 {fail_n}곳 규격 미달 — 그 사이트에는 이 파일로 올릴 수 없습니다."
    elif warn_n:
        summary = f"규격은 넘지만 주의 {warn_n}곳 — 조건을 확인하세요."
    else:
        summary = "5곳 규격 모두 충족 — 화질·100% 초점 진단까지 통과해야 제출하세요."
    return {"rows": rows, "fail": fail_n, "warn": warn_n, "summary": summary}


# ---------------------------------------------------------------------------
# AI 생성 이미지: 금지어 검사 · AI 안전 문구 · 점수 감점
# ---------------------------------------------------------------------------
_TERM_PATTERN_CACHE: Dict[str, "re.Pattern[str]"] = {}


def term_hit(text: Any, term: str) -> bool:
    """영문·숫자 용어는 단어 경계로, 한글·기호 용어는 부분 문자열로 검사."""
    t = str(text or "").lower()
    q = str(term or "").lower()
    if not q:
        return False
    if re.fullmatch(r"[a-z0-9 .\-]+", q):
        pat = _TERM_PATTERN_CACHE.get(q)
        if pat is None:
            pat = re.compile("(^|[^a-z0-9])" + re.escape(q) + "($|[^a-z0-9])")
            _TERM_PATTERN_CACHE[q] = pat
        return bool(pat.search(t))
    return q in t


def _meta_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value or "")


def scan_ai_meta(fields: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """제목·설명·키워드에서 AI 금지어 그룹별로 걸린 용어를 돌려줍니다."""
    out: List[Dict[str, Any]] = []
    if not fields:
        return out
    for g in AI_TERM_GROUPS:
        hits: List[str] = []
        where: List[str] = []
        allowed = g.get("fields")
        for key, label in AI_META_FIELDS:
            if allowed and key not in allowed:
                continue
            txt = _meta_text(fields.get(key))
            if not txt:
                continue
            for term in g["terms"]:
                if term_hit(txt, term):
                    if term not in hits:
                        hits.append(term)
                    if label not in where:
                        where.append(label)
        if hits:
            out.append({"key": g["key"], "label": g["label"], "terms": hits,
                        "fields": where, "tip": g["tip"]})
    return out


def ai_meta_penalty(warning_groups: int) -> int:
    return min(18, int(warning_groups) * 6)


def ai_checklist_penalty(missing_keys: Sequence[str]) -> int:
    return sum(AI_CHECK_PENALTY.get(k, 0) for k in missing_keys)


def ai_safe_text(s: Any) -> str:
    """AI 모드에서 촬영 표현(photo·사진 등)을 AI 안전 표현으로 바꿉니다."""
    out = str(s if s is not None else "")
    out = re.sub(r"\b(product photography|photography|photograph|photo)\b", "image", out, flags=re.IGNORECASE)
    out = re.sub(r"\bstudio shot\b", "studio scene", out, flags=re.IGNORECASE)
    out = re.sub(r"\bshot with\b", "with", out, flags=re.IGNORECASE)
    out = re.sub(r"\bshot in\b", "in", out, flags=re.IGNORECASE)
    out = re.sub(r"\bshot on\b", "on", out, flags=re.IGNORECASE)
    return out.replace("사진", "이미지")


_AI_KW_BAN = {"photo", "photograph", "photography", "product photography", "studio shot",
              "camera", "dslr", "image", "사진"}


def ai_kw_clean(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    for k in items or []:
        v = ai_safe_text(str(k)).strip()
        if v and v.lower() not in _AI_KW_BAN:
            out.append(v)
    return uniq_kw(out)


# ---------------------------------------------------------------------------
# 카테고리 추정 · 메타데이터 초안 (이름에 단서가 없으면 추측하지 않는다)
# ---------------------------------------------------------------------------
def kw_list(v: Any) -> List[str]:
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [s.strip() for s in re.split(r"[,，\n]", str(v or "")) if s.strip()]


def uniq_kw(v: Any) -> List[str]:
    seen = set()
    out: List[str] = []
    for k in kw_list(v):
        lk = k.lower()
        if lk not in seen:
            seen.add(lk)
            out.append(k)
    return out


def tokens_of(name: str) -> List[str]:
    stop = {"img", "image", "photo", "picture", "dsc", "dscn", "dji", "pxl", "screenshot", "kakao",
            "kakaotalk", "download", "edited", "final", "copy", "new", "untitled", "jpeg", "jpg", "stk"}
    base = re.sub(r"\.[a-z0-9]+$", "", str(name or ""), flags=re.IGNORECASE).lower()
    toks = [w for w in re.split(r"[^a-z0-9가-힣]+", base)
            if len(w) >= 2 and not w.isdigit() and w not in stop]
    out: List[str] = []
    for w in toks:
        if w not in out:
            out.append(w)
    return out[:3]


_GUESS_RULES: List[Tuple[str, str]] = [
    ("goods", r"(goods|merch|souvenir|keyring|keychain|plush|doll|figurine|figure|toy|sticker|stationery|pouch|tumbler|gift|kawaii|cute|굿즈|소품|키링|열쇠고리|인형|피규어|장난감|스티커|문구|선물|미니어처|귀여운|파우치|배지|아크릴)"),
    ("illust", r"(illust|character|cartoon|mascot|drawing|캐릭터|일러스트|그림|마스코트|이모티콘|드로잉)"),
    ("animals", r"(animal|pet|dog|puppy|cat|kitten|bird|강아지|고양이|반려|동물|댕댕|냥이|새|강쥐)"),
    ("plants", r"(flower|plant|leaf|garden|꽃|식물|화분|다육|나무|잎)"),
    ("industry", r"(ground|water|well|drill|borehole|aquifer|pump|soil|pipe|site|gwand|지하수|관정|시추|착정|양수|현장|공사|토양)"),
    ("food", r"(cafe|coffee|latte|food|bakery|bread|cake|dessert|meal|카페|커피|음식|빵|디저트|식탁|라떼|맛집)"),
    ("tech", r"(tech|laptop|phone|robot|lab|circuit|science|sensor|기술|과학|로봇|실험)"),
    ("city", r"(city|street|build|arch|tower|urban|bridge|downtown|건물|도시|건축|다리|스카이라인|야경)"),
    ("abstract", r"(abstract|texture|pattern|background|gradient|추상|배경|패턴|질감)"),
    ("lifestyle", r"(people|family|child|woman|man|office|work|life|라이프|사람|가족|사무|일상)"),
    ("nature", r"(nature|mountain|sea|ocean|beach|forest|sky|sunset|sunrise|river|lake|park|snow|rain|산|바다|해변|숲|하늘|일출|일몰|강|호수|공원|눈|비|풍경)"),
]


def guess_category(text: str) -> str:
    """힌트·파일명에 단서가 있을 때만 카테고리를 고릅니다(없으면 빈 문자열 = 미추측)."""
    s = str(text or "").lower()
    for key, pat in _GUESS_RULES:
        if re.search(pat, s):
            return key
    return ""


def draft_metadata(filename: str, metrics: Dict[str, Any], hint: str = "",
                   asset_type: str = "photo", fallback_cat: str = "") -> Dict[str, Any]:
    """힌트·파일명·진단값 기반 메타데이터 초안. 카테고리를 정할 수 없으면 needs_category=True."""
    is_ai = asset_type == "ai"
    hint = str(hint or "").strip()
    guessed = guess_category(hint + " " + str(filename or ""))
    cat_key = guessed or (fallback_cat if fallback_cat in CATEGORY_HINT_MAP else "")
    if not cat_key:
        return {"needs_category": True, "guessed": ""}
    cat = CATEGORY_HINT_MAP[cat_key]
    tpl = CATEGORY_TEMPLATES.get(cat_key) or {
        "titleEn": cat["en"] + " photo",
        "descEn": "Clean high-quality photo of " + cat["en"].lower() + " suitable for commercial and editorial use.",
        "titleKo": cat["ko"] + " 사진",
        "descKo": "다양한 콘텐츠와 디자인에 활용하기 좋은 " + cat["ko"] + " 사진입니다.",
        "en": cat["en"].lower() + ", photo, studio, indoor, clean, aesthetic, commercial, copy space",
        "ko": cat["ko"] + ", 사진, 깔끔한, 감성, 상업용, 여백",
    }

    hint_words = [w for w in re.split(r"[\s,]+", hint) if w.strip()]
    toks = tokens_of(filename)
    ascii_toks = [t for t in toks if re.fullmatch(r"[a-z0-9]+", t)]
    en_from_hint: List[str] = []
    for w in hint_words:
        if re.fullmatch(r"[a-z0-9-]+", w, flags=re.IGNORECASE):
            en_from_hint.append(w.lower())
        else:
            for k, v in KO_TO_EN.items():
                if k in w:
                    en_from_hint.append(v)
    en_from_hint = uniq_kw(en_from_hint + ascii_toks)

    mp = float(metrics.get("megapixels") or 0)
    mean = float(metrics.get("mean_luma") or 0)
    wide = float(metrics.get("aspect_value") or 1) >= 1.4

    title_en = (" ".join(w.capitalize() for w in en_from_hint[:5]) + " photo") if en_from_hint else tpl["titleEn"]
    if wide and len(title_en) < 52:
        title_en += " with copy space"
    if len(title_en) > 70:
        title_en = title_en[:70].rstrip(" ,")

    title_ko = (hint + (" 고해상도" if mp >= 6 else "") + " 사진") if hint else tpl["titleKo"]
    if hint and en_from_hint:
        desc_en = "High quality photo featuring " + ", ".join(en_from_hint[:6]) + " in natural lighting."
    else:
        desc_en = tpl["descEn"]
    desc_ko = (hint + " 모습을 깔끔하게 담은 사진입니다.") if hint else tpl["descKo"]

    kw_en = uniq_kw(list(en_from_hint) + kw_list(tpl["en"]))
    if mp >= 6 and "high resolution" not in [k.lower() for k in kw_en]:
        kw_en.append("high resolution")
    if wide and "copy space" not in [k.lower() for k in kw_en]:
        kw_en.append("copy space")
    if mean < 0.32:
        kw_en.append("low key")
    elif mean > 0.62:
        kw_en.append("bright")

    ko_from_toks = [KO_DICT[t] for t in toks if KO_DICT.get(t)]
    kw_ko = uniq_kw(list(hint_words) + ko_from_toks + kw_list(tpl["ko"]))
    if mp >= 6 and "고해상도" not in kw_ko:
        kw_ko.append("고해상도")
    if wide and "여백" not in kw_ko:
        kw_ko.append("여백")

    if is_ai:
        title_en = ai_safe_text(title_en)
        desc_en = ai_safe_text(desc_en)
        title_ko = ai_safe_text(title_ko)
        desc_ko = ai_safe_text(desc_ko)
        kw_en = ai_kw_clean(kw_en)
        kw_ko = ai_kw_clean(kw_ko)

    return {
        "needs_category": False,
        "cat": cat_key,
        "category": cat["adobe_name"],
        "shutter_category": cat["shutter"],
        "category_hint_en": cat["en"],
        "category_ko": cat["ko"],
        "titleEn": title_en,
        "descEn": desc_en,
        "kwEn": uniq_kw(kw_en)[:24],
        "titleKo": title_ko,
        "descKo": desc_ko,
        "kwKo": uniq_kw(kw_ko)[:24],
    }


def evaluate_preflight(metrics: Dict[str, Any], filename: str = "", asset_type: str = "photo",
                       focus: Optional[Dict[str, Any]] = None,
                       quality: Optional[Dict[str, Any]] = None,
                       specs: Optional[Dict[str, Any]] = None,
                       ai_missing: Optional[Sequence[str]] = None,
                       ai_warning_groups: int = 0,
                       has_alpha: bool = False) -> Dict[str, Any]:
    """측정 지표를 스톡 심사 기준 체크리스트로 평가합니다.

    asset_type='ai' 이면 초점·노이즈 감점 대신 AI 체크리스트·금지어로 감점하고,
    초점이 100% 등배에서 흐리거나 화질(bit/px) 위험이면 점수 상한을 건다.
    """
    checks: List[Dict[str, Any]] = []
    is_ai = asset_type == "ai"

    def add(key: str, label: str, sev: str, value: str, advice: str = "",
            score_exempt: bool = False) -> None:
        # score_exempt=True: AI 체크리스트·금지어처럼 별도 penalty 로만 감점하는 항목(이중 감점 방지)
        checks.append({"key": key, "label": label, "severity": sev,
                       "status": _status(sev), "value": value, "advice": advice,
                       "score_exempt": bool(score_exempt)})

    w, h = metrics["width"], metrics["height"]
    mp = metrics["megapixels"]
    min_side = metrics["min_side"]

    if is_ai:
        # AI 생성물은 어도비 스톡·미리캔버스 전용 · 체크리스트·금지어 점검
        missing = list(ai_missing or [])
        done = max(0, len(AI_CHECKS) - len(missing))
        add("ai_check", "AI 전용 체크리스트", "warn" if missing else "pass",
            f"{done}/{len(AI_CHECKS)} 확인" + (f" · 미확인: {', '.join(missing)}" if missing else " · 모두 확인"),
            "손가락·눈·글자 왜곡, 해부·비율, 권리 침해, 글자·워터마크, 중복 변형, 툴 라이선스를 육안으로 확인하세요." if missing else "",
            score_exempt=True)
        add("ai_meta", "AI 메타 금지어", "warn" if ai_warning_groups else "pass",
            f"경고 {ai_warning_groups}종" if ai_warning_groups else "금지어 없음",
            "제목·키워드의 실존 작가·브랜드·실존 인물·기만 표현·프롬프트 용어를 빼고 다시 쓰세요." if ai_warning_groups else "",
            score_exempt=True)
        fmt_txt = ("PNG" if metrics.get("format") == "PNG" else metrics.get("format") or "파일") + (
            " · 투명 배경(알파) 있음 — PNG 그대로 저장하면 투명 유지" if has_alpha else " · 불투명")
        add("orig_format", "원본 형식", "info", fmt_txt)

    # 1. 해상도
    if mp < ADOBE_MIN_MEGAPIXELS:
        add("resolution", "해상도 (최소 4 MP)",
            "fail", f"{mp:.2f} MP ({w}×{h})",
            ("어도비 스톡은 4MP 미만 제출 불가, 미리캔버스는 짧은 변 2,500px 기준입니다(아래 AI 제출 판정)." if is_ai else
             "Adobe Stock 사진 최소 규격 4MP 미만입니다. 원본 파일로 다시 제출하거나 "
             "더 큰 해상도로 촬영/현상하세요. 업스케일은 화질 저하로 반려될 수 있습니다."))
    elif mp < ADOBE_RECOMMENDED_MEGAPIXELS:
        add("resolution", "해상도 (최소 4 MP)",
            "warn", f"{mp:.2f} MP ({w}×{h})",
            "최소 규격은 통과하지만 여유가 적습니다. 크롭 여유를 위해 6MP 이상을 권장합니다.")
    else:
        add("resolution", "해상도 (최소 4 MP)", "pass", f"{mp:.2f} MP ({w}×{h})",
            "심사 규격을 충분히 상회합니다.")

    # 2. 변 길이
    if min_side < ADOBE_MIN_SIDE:
        add("min_side", "최소 변 길이 (권장 1,600px)", "warn",
            f"{min_side}px ({w}×{h})",
            "짧은 변이 1,600px 미만이면 확대 사용 시 화질 문제가 생깁니다. "
            "가능하면 더 큰 원본을 사용하세요.")
    else:
        add("min_side", "최소 변 길이 (권장 1,600px)", "pass", f"{min_side}px")

    # 3. 종횡비
    aspect = metrics["aspect_value"]
    if aspect > 4.0 or aspect < 0.25:
        add("aspect", "종횡비", "info",
            f"{metrics['aspect_label']} ({aspect:.2f}:1)",
            "매우 긴 파노라마 비율입니다. 스톡에서는 정상 통과하지만 썸네일에서 잘릴 수 있습니다.")
    else:
        add("aspect", "종횡비", "pass", f"{metrics['aspect_label']} ({metrics['orientation']} {w}×{h})")

    # 4. 하이라이트 클리핑
    hp = metrics["highlight_clip_pct"]
    if hp > 6.0:
        add("highlight", "하이라이트 날아감", "fail", f"{hp:.2f}%",
            "'노출 과다(Overexposed)' 반려 사유입니다. 하이라이트 보호를 올려 다시 보정하거나, "
            "RAW 원본에서 노출을 -0.5EV 내려 재현하세요.")
    elif hp > 2.0:
        add("highlight", "하이라이트 날아감", "warn", f"{hp:.2f}%",
            "흰 영역이 살짝 넘칩니다. 하이라이트 보호(0.5~0.7)로 디테일을 살리세요.")
    else:
        add("highlight", "하이라이트 날아감", "pass", f"{hp:.2f}%")

    # 5. 암부 클리핑
    sp = metrics["shadow_clip_pct"]
    if sp > 20.0:
        add("shadow", "암부 뭉개짐", "fail", f"{sp:.2f}%",
            "'노출 부족(Underexposed)' 판정 위험. 암부 리프트를 올려 디테일을 복원하세요.")
    elif sp > 8.0:
        add("shadow", "암부 뭉개짐", "warn", f"{sp:.2f}%",
            "어두운 영역이 넓게 뭉개졌습니다. 암부 리프트 0.3~0.5 를 적용해 보세요.")
    else:
        add("shadow", "암부 뭉개짐", "pass", f"{sp:.2f}%")

    # 6. 선명도 — 100% 등배 초점 실측이 있으면 그쪽이 기준(아래에서 판정)
    ss = metrics["sharpness_score"]
    if focus is not None or is_ai:
        add("sharpness", "선명도 (Laplacian · 참고)", "info",
            f"{ss}/100 (σ={metrics['laplacian_sigma']})",
            "100% 등배 초점 실측 판정을 기준으로 봅니다.")
    elif ss < 25:
        add("sharpness", "선명도 (Laplacian)", "fail",
            f"{ss}/100 (σ={metrics['laplacian_sigma']})",
            "초점 흐림/손떨림 반려 위험. 보정으로 해결되지 않습니다 — 원본 재촬영이 정답입니다.")
    elif ss < 45:
        add("sharpness", "선명도 (Laplacian)", "warn",
            f"{ss}/100 (σ={metrics['laplacian_sigma']})",
            "약간 무릅니다. 안전 샤프닝을 0.35~0.5 로 적용해 보세요.")
    else:
        add("sharpness", "선명도 (Laplacian)", "pass", f"{ss}/100 (σ={metrics['laplacian_sigma']})")

    # 7. 노이즈
    ns = metrics["noise_score"]
    raw_noise = metrics["noise_sigma"] * 255
    if focus is not None or is_ai:
        add("noise", "노이즈 (휘도 추정 · 참고)", "info", f"{ns}/100 (휘도 σ={raw_noise:.2f})",
            "100% 등배 평탄부 노이즈 실측을 기준으로 봅니다.")
    elif ns < 25:
        add("noise", "노이즈", "fail", f"{ns}/100 (휘도 σ={raw_noise:.2f})",
            "노이즈로 '화질 불량(Noise)' 반려 위험. 크로마 노이즈 억제를 올리고, "
            "저ISO 원본 사용을 권장합니다.")
    elif ns < 50:
        add("noise", "노이즈", "warn", f"{ns}/100 (휘도 σ={raw_noise:.2f})",
            "노이즈가 보입니다. 크로마 노이즈 억제 0.3~0.5 로 정돈하세요.")
    else:
        add("noise", "노이즈", "pass", f"{ns}/100 (휘도 σ={raw_noise:.2f})")

    # 7b. 100% 등배 초점 · 평탄부 노이즈 · RGB 클리핑 (실제 제출 파일과 같은 1:1 픽셀)
    if focus is not None:
        fs = focus["focus_state"]
        fv = (f"100% Lap {focus['lap_p90']:.1f} · Sobel {focus['sobel_p90']:.2f} · 선명타일 "
              f"{round(focus['sharp_frac'] * 100)}% · 최고/중앙 {focus['lap_max']:.0f}/{focus['lap_center']:.1f} · "
              f"RGB 클리핑 상단 {focus['hi_rgb_pct']:.1f}% / 하단 {focus['lo_rgb_pct']:.1f}%")
        if is_ai:
            fadv = ("AI 이미지는 초점 감점 대상이 아닙니다 — 100% 확대로 손·눈·글자·배경의 왜곡(아티팩트)을 "
                    "눈으로 확인하는 용도입니다.")
            add("focus100", "100% 확대(아티팩트 점검)", "info", fv, fadv)
        else:
            if fs == "fail":
                fadv = ("초점 흐림(소프트 포커스) — 어도비 스톡은 'Quality Issues', 셔터스톡은 '최소 품질 표준 미충족'으로 "
                        "반려되는 사유입니다. 선명도 보정으로 되살아나지 않으니 초점이 맞는 원본으로 다시 불러오거나 "
                        "다시 촬영하세요. 아래 1:1 확대 비교로 피사체를 확인하세요.")
            elif fs == "warn" and focus["sharp_frac"] < 0.2:
                fadv = ("선명한 영역이 사진의 20% 미만입니다 — 초점이 피사체 일부에만 맞았거나 업스케일·압축본일 수 "
                        "있습니다. 1:1 확대 비교로 중앙과 피사체를 확인하세요.")
            elif fs == "warn":
                fadv = ("초점이 다소 무릅니다. 어도비·셔터스톡 심사는 100% 등배에서 조금만 흐려도 반려할 수 "
                        "있습니다. 1:1 확대 비교로 피사체를 확인하세요.")
            elif fs == "info":
                fadv = "대비가 낮은 사진이라 자동 초점 판정을 보류했습니다. 1:1 확대 비교로 직접 확인하세요."
            else:
                fadv = ""
            add("focus100", "초점 100% 등배 실측", fs, fv, fadv)

        nz = focus.get("noise_sigma")
        nsev = "info" if is_ai else focus_noise_state(nz)
        if nz is None:
            nv = "평탄 영역 없음"
        else:
            nv = f"평탄부 σ {nz:.2f}" + (" · 참고값" if is_ai else (" · 깨끗" if nsev == "pass" else (" · 다소 있음" if nsev == "warn" else " · 많음")))
        nadv = ""
        if not is_ai and nsev == "fail":
            nadv = "노이즈가 많습니다 — 어도비·셔터스톡 품질 반려 요인입니다. 약한 노이즈 제거를 적용하거나 ISO를 낮춰 다시 촬영하세요."
        elif not is_ai and nsev == "warn":
            nadv = "어두운 평탄 영역에 노이즈가 다소 보입니다. 1:1 확대 비교로 확인하고, 심하면 약한 노이즈 제거를 권합니다."
        add("noise100", "노이즈 100% 평탄부 실측", nsev, nv, nadv)

    # 7c. 화소 대비 용량(bit/px) — 20MP 이상 고화소 원본은 경고하지 않는다
    if quality is not None and not is_ai:
        qv = f"{_fmt_mb(quality['bytes'])} · {quality['bpp']:.2f} bit/px" + (
            " · 고화소 원본" if quality["high_res"] else (" · 압축 의심" if quality["low"] else ""))
        if quality["low"]:
            add("bitpx", "화질 (bit/px)", "warn", qv,
                (quality["short"] or "") + " 화소를 채워도 어도비 스톡은 'Quality Issues', 셔터스톡은 '최소 품질 표준 미충족', "
                "크라우드픽은 '해상도 손상'으로 반려될 수 있습니다. 폰에 있는 원본 파일로 불러오세요.")
        else:
            add("bitpx", "화질 (bit/px)", "pass", qv)

    # 8. 과채도
    over = metrics["oversaturated_pct"]
    if over > 3.0:
        add("saturation", "과채도", "warn", f"고채도 픽셀 {over:.2f}%",
            "'과도한 보정(Over-processed)' 반려 위험. 생동감을 낮추고 채도 상한을 조이세요.")
    else:
        add("saturation", "과채도", "pass", f"고채도 픽셀 {over:.2f}%")

    # 9. 색공간
    if not metrics["is_srgb"]:
        add("colorspace", "색공간", "warn", f"{metrics['icc_name'] or '비 sRGB'}",
            "Adobe Stock 은 sRGB 를 기준으로 합니다. 앱에서 'sRGB로 변환'을 켜고 내보내세요.")
    else:
        add("colorspace", "색공간", "pass", metrics["icc_name"] or "sRGB(프로필 없음)")

    # 10. 파일 형식
    fmt = metrics["format"]
    if fmt in ("JPEG", "JPG"):
        add("format", "파일 형식", "pass", fmt)
    elif is_ai and fmt == "PNG":
        add("format", "파일 형식", "pass", "PNG",
            "AI 그래픽·일러스트형은 투명 PNG 요소로 제출할 수 있습니다(미리캔버스).")
    else:
        add("format", "파일 형식", "warn", fmt,
            "Adobe Stock 사진은 JPEG 제출이 표준입니다. 이 앱이 JPEG 로 변환해 저장합니다.")

    # 11. 파일 용량
    fmb = metrics["file_size_mb"]
    if fmb is None:
        add("filesize", "파일 용량 (최대 100MB)", "info", "미확인")
    elif fmb > ADOBE_MAX_FILE_MB:
        add("filesize", "파일 용량 (최대 100MB)", "fail", f"{fmb:.1f} MB",
            "100MB 초과 파일은 업로드되지 않습니다. 품질 95 로 다시 저장하세요.")
    else:
        add("filesize", "파일 용량 (최대 100MB)", "pass", f"{fmb:.1f} MB")

    # 12. 파일명
    if filename:
        base = os.path.basename(filename)
        if any(ord(c) > 127 for c in base):
            add("filename", "파일명", "warn", base,
                "한글/특수문자 파일명은 CSV 매칭 오류를 만듭니다. 영문·숫자·_ 로 바꾸세요.")
        else:
            add("filename", "파일명", "pass", base)

    # 13. 5사 규격 판정 요약
    if specs is not None:
        if is_ai:
            s_val = f"제출 가능 2곳 중 {specs['fail']}곳 규격 미달 · 셔터스톡·크라우드픽·통로이미지 자동 차단"
            s_sev = "fail" if specs["fail"] else "pass"
            s_adv = specs["summary"]
        else:
            # 통로이미지는 통과해도 300dpi·Adobe RGB 확인이 필요해 항상 '규격 충족 · 색상 확인'(warn)으로 나온다.
            # 이 정적 안내는 사진 자체의 결함이 아니므로 점수 감점(주의)에서는 뺀다.
            tongro_note = any(r.get("key") == "tongro" and str(r.get("label", "")).startswith("규격 충족")
                              for r in specs["rows"])
            real_warn = max(0, specs["warn"] - (1 if tongro_note else 0))
            s_val = f"5곳 중 미달 {specs['fail']}곳 · 주의 {specs['warn']}곳"
            s_sev = "fail" if specs["fail"] else ("warn" if real_warn else "pass")
            s_adv = specs["summary"] + (" (통로이미지는 통과해도 300dpi·Adobe RGB 변환 확인 필요)" if tongro_note else "")
        add("site_specs", "5사 규격 판정(사진 기준)", s_sev, s_val, s_adv)

    # 14. 로고/초상권 — 로컬 판별 불가 안내
    add("rights", "로고·상표·초상권", "info", "로컬 판별 불가",
        "AI(Gemini) 심사 리스크 점검이나 육안 확인이 필요합니다. "
        "브랜드 로고·차량 번호판·얼굴·사유 건물은 릴리즈 필요 여부를 확인하세요.")

    counts = {sev: sum(1 for c in checks if c["severity"] == sev) for sev in ("pass", "warn", "fail", "info")}
    sc_counts = {sev: sum(1 for c in checks if c["severity"] == sev and not c.get("score_exempt"))
                 for sev in ("pass", "warn", "fail", "info")}

    # 점수: 위험 -18, 주의 -7 (참고는 감점 없음 · score_exempt 항목은 별도 penalty 로만)
    score = 100 - sc_counts["fail"] * 18 - sc_counts["warn"] * 7
    has_fail = sc_counts["fail"] > 0

    if is_ai:
        # AI 모드: 초점·업스케일 감점 대신 미체크 항목·금지어로만 감점
        missing_keys = [c["key"] for c in AI_CHECKS if c["short"] in (ai_missing or [])]
        score -= ai_checklist_penalty(missing_keys)
        score -= ai_meta_penalty(ai_warning_groups)
        score = int(clamp(score, 0, 100))
        if sc_counts["fail"]:
            verdict, verdict_ko = "fail", "이 파일로는 제출할 수 없습니다 — 위험 항목을 먼저 해결하세요"
        elif ai_warning_groups:
            verdict, verdict_ko = "warn", "AI 메타 경고 — 금지어를 고친 뒤 제출하세요"
        elif missing_keys:
            verdict, verdict_ko = "warn", f"AI 체크 {len(AI_CHECKS) - len(missing_keys)}/{len(AI_CHECKS)} — 체크리스트를 모두 확인하세요"
        elif score >= 85:
            verdict, verdict_ko = "pass", "제출 가능 — 어도비 'AI 라벨'·미리캔버스 'AI 사용 체크' 필수"
        elif score >= 70:
            verdict, verdict_ko = "caution", "보정 권장"
        elif score >= 55:
            verdict, verdict_ko = "warn", "손볼 곳 있음"
        else:
            verdict, verdict_ko = "fail", "반려 위험"
        return {"score": score, "verdict": verdict, "verdict_ko": verdict_ko,
                "counts": counts, "checks": checks}

    # 사진 모드: 초점 흐림·압축(업스케일) 화질 위험은 보정으로 되살아나지 않으므로 점수 상한
    if focus is not None and focus.get("focus_state") == "fail":
        score = min(score, 42)
    elif focus is not None and focus.get("focus_state") == "warn":
        score = min(score, 78)
    if quality is not None and quality.get("low"):
        score = min(score, 68)
    score = int(clamp(score, 0, 100))

    if counts["fail"]:
        verdict, verdict_ko = "fail", "지금 상태로는 반려 가능성이 큽니다"
    elif counts["warn"] >= 3:
        verdict, verdict_ko = "warn", "통과 가능하지만 손볼 곳이 몇 군데 있습니다"
    elif counts["warn"]:
        verdict, verdict_ko = "caution", "거의 통과 수준입니다 (주의 항목 1~2개)"
    else:
        verdict, verdict_ko = "pass", "스톡 심사 규격에 잘 맞습니다"

    if focus is not None and focus.get("focus_state") == "fail":
        verdict, verdict_ko = "fail", "초점 흐림 — 100% 등배 초점 불량입니다 (반려 위험)"
    elif quality is not None and quality.get("low") and verdict in ("pass", "caution"):
        verdict, verdict_ko = "warn", "화질(압축·업스케일) 반려 위험 — 원본 파일로 다시 불러오세요"
    elif focus is not None and focus.get("focus_state") == "warn" and verdict in ("pass", "caution"):
        verdict, verdict_ko = "warn", "초점이 약간 무릅니다 — 100% 등배 확인 필요"

    return {
        "score": score,
        "verdict": verdict,
        "verdict_ko": verdict_ko,
        "counts": counts,
        "checks": checks,
    }


def analyze(source: Any, filename: str = "", source_size_bytes: Optional[int] = None,
            to_srgb: bool = False, asset_type: str = "photo",
            measure_focus: bool = True) -> Dict[str, Any]:
    """이미지 → (PIL 이미지, 메타정보, 지표, 체크리스트, 100% 초점, 화질, 5사 규격) 한 번에."""
    img, info = load_image(source)
    if to_srgb and info.get("icc_profile"):
        img = convert_to_srgb(img, info.get("icc_profile"))
    if source_size_bytes is None and isinstance(source, (str, os.PathLike)):
        try:
            source_size_bytes = os.path.getsize(source)
        except OSError:
            source_size_bytes = None
    metrics = measure_image(img, info, source_size_bytes)
    focus = measure_focus_100(img) if measure_focus else None
    quality = quality_risk(metrics["width"], metrics["height"], source_size_bytes)
    dims = dims_from(metrics["width"], metrics["height"], source_size_bytes or 0)
    has_alpha = bool(info.get("has_alpha"))
    specs = evaluate_site_specs(dims, asset_type, has_alpha=has_alpha)
    report = evaluate_preflight(metrics, filename, asset_type=asset_type, focus=focus,
                                quality=quality, specs=specs, has_alpha=has_alpha)
    return {"image": img, "info": info, "metrics": metrics, "report": report,
            "focus": focus, "quality": quality, "specs": specs}


# ---------------------------------------------------------------------------
# 2) 보정 엔진
# ---------------------------------------------------------------------------
def _white_balance_gains(arr: np.ndarray, strength: float) -> Tuple[float, float, float]:
    """회색 세계(gray-world) 가정으로 채널 게인을 계산합니다. 강도만큼만 적용."""
    h, w = arr.shape[:2]
    step = max(1, int(math.sqrt((h * w) / 400_000)))
    sub = arr[::step, ::step].astype(np.float32)
    flat = sub.reshape(-1, 3)
    lum = flat.mean(axis=1)
    # 중간 톤만 사용해 하늘/그림자 편향을 줄임
    mask = (lum > 30) & (lum < 235)
    sample = flat[mask] if int(mask.sum()) > 1000 else flat
    means = sample.mean(axis=0)
    means = np.maximum(means, 1.0)
    target = float(means.mean())
    gains = target / means
    gains = np.clip(gains, 0.82, 1.22)
    gains = 1.0 + (gains - 1.0) * float(strength)
    return float(gains[0]), float(gains[1]), float(gains[2])


def _tone_curve(x: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    """노출 → 하이라이트 보호 → 암부 리프트 → 블랙 포인트 → S자 대비 순서의 톤 커브."""
    y = x.copy()

    exposure = p["exposure"]
    if abs(exposure) > 1e-6:
        y = y * (2.0 ** exposure)

    hp = p["highlight_protect"]
    if hp > 1e-6:
        knee = 0.78
        k = 1.0 + 1.15 * hp
        z = np.clip((y - knee) / (1.0 - knee), 0.0, None)
        y = np.where(y > knee, knee + (1.0 - knee) * np.power(z, k), y)

    sl = p["shadow_lift"]
    if sl > 1e-6:
        g = 1.0 / (1.0 + 0.95 * sl)
        lifted = np.power(np.clip(y, 0.0, 1.0), g)
        mask = np.clip((0.5 - y) / 0.5, 0.0, 1.0) ** 1.4
        y = y + (lifted - y) * mask

    bp = p["black_point"]
    if bp > 1e-6:
        y = np.clip((y - bp) / (1.0 - bp), 0.0, 1.0)

    c = p["contrast"]
    s = (c - 1.0) * 2.2          # S자 대비: 0과 1을 고정하므로 클리핑을 새로 만들지 않음
    if abs(s) > 1e-6:
        y = y + s * (y * (1.0 - y) * (2.0 * y - 1.0))

    # 웜/쿨 미세 틸트는 채널별 LUT 에서 처리하므로 여기서는 톤만
    return np.clip(y, 0.0, 1.0)


def _apply_wb_tone(arr_u8: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    """화이트밸런스 + 톤 커브를 채널별 256단 LUT 로 적용합니다(8bit 고속 경로)."""
    gains = list(_white_balance_gains(arr_u8, p["wb_strength"]))
    warm = p["warmth"]
    gains[0] *= (1.0 + warm * 6.0)
    gains[2] *= (1.0 - warm * 6.0)

    levels = np.arange(256, dtype=np.float32) / 255.0
    out = np.empty_like(arr_u8)
    for c in range(3):
        shifted = np.clip(levels * gains[c], 0.0, 1.0)
        lut = (_tone_curve(shifted, p) * 255.0 + 0.5).astype(np.uint8)
        np.take(lut, arr_u8[:, :, c], out=out[:, :, c])
    return out


def _apply_vibrance(arr_f: np.ndarray, vibrance: float, sat_cap: float) -> np.ndarray:
    """저채도 픽셀 위주로 생동감을 올리고, 채도 상한으로 과채도를 막습니다.

    메모리·속도를 위해 arr_f 를 제자리에서(in-place) 수정하며,
    axis=2 축소(max/min)와 불리언 인덱싱 대신 채널별 요소 연산을 씁니다(대용량 사진에서 훨씬 빠름).
    """
    if vibrance > 1e-6:
        r_ch, g_ch, b_ch = arr_f[:, :, 0], arr_f[:, :, 1], arr_f[:, :, 2]
        mx = np.maximum(np.maximum(r_ch, g_ch), b_ch)
        mn = np.minimum(np.minimum(r_ch, g_ch), b_ch)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        np.clip(sat, 0.0, 1.0, out=sat)
        weight = 1.0 - sat
        del sat
        weight *= weight                                  # (1-sat)^2 : 저채도 위주 가중
        weight *= (vibrance * 1.15)
        weight += 1.0
        gray = arr_f.mean(axis=2, dtype=np.float32)       # 중립축(채널 평균)
        for c in range(3):                                # 채널별 제자리 연산(대형 임시배열 회피)
            ch = arr_f[:, :, c]
            ch -= gray
            ch *= weight
            ch += gray
        del mx, mn, gray, weight
        np.clip(arr_f, 0.0, 1.0, out=arr_f)

    # 채도 상한: 상한을 넘는 픽셀만 회색 쪽으로 압축 (클리핑 없이)
    if sat_cap < 0.999:
        mx2 = np.maximum(np.maximum(arr_f[:, :, 0], arr_f[:, :, 1]), arr_f[:, :, 2])
        mn2 = np.minimum(np.minimum(arr_f[:, :, 0], arr_f[:, :, 1]), arr_f[:, :, 2])
        sat2 = (mx2 - mn2) / np.maximum(mx2, 1e-6)
        if float(sat2.max()) > sat_cap:
            scale = sat_cap / np.maximum(sat2, 1e-6)
            np.minimum(scale, 1.0, out=scale)             # 상한 이하 픽셀은 1.0 그대로
            del sat2
            gray2 = arr_f.mean(axis=2, dtype=np.float32)
            for c in range(3):
                ch = arr_f[:, :, c]
                ch -= gray2
                ch *= scale
                ch += gray2
            np.clip(arr_f, 0.0, 1.0, out=arr_f)
            del gray2, scale
        del mx2, mn2
    return arr_f


def _apply_chroma_nr(img: Image.Image, strength: float) -> Image.Image:
    """휘도는 그대로 두고 색차(Cb/Cr)만 반해상도에서 부드럽게 만들어 색 노이즈를 줄입니다.

    32비트 float 전면 배열을 만들지 않고 8bit(PIL) 경로로 처리해 대용량 사진에서도 메모리가 작습니다.
    """
    if strength <= 1e-6:
        return img
    small_size = (max(1, img.width // 2), max(1, img.height // 2))
    ycbcr = img.resize(small_size, Image.BILINEAR).convert("YCbCr")
    _y, cb, cr = ycbcr.split()
    radius = 0.8 + 1.6 * strength
    cb = Image.blend(cb, cb.filter(ImageFilter.GaussianBlur(radius)), clamp(strength, 0.0, 1.0))
    cr = Image.blend(cr, cr.filter(ImageFilter.GaussianBlur(radius)), clamp(strength, 0.0, 1.0))
    cb_full = cb.resize(img.size, Image.BILINEAR)
    cr_full = cr.resize(img.size, Image.BILINEAR)
    y_full = img.convert("YCbCr").split()[0]      # 원본 휘도 = 디테일 보존
    return Image.merge("YCbCr", (y_full, cb_full, cr_full)).convert("RGB")


def _apply_safe_sharpen(arr_f: np.ndarray, amount: float, threshold: float) -> np.ndarray:
    """휘도만 샤프닝하고, 강한 엣지(할로 발생 지점)는 임계값으로 건너뜁니다.

    arr_f 를 제자리에서 수정하고 중간 배열을 재사용해 대용량 사진에서도 메모리가 작습니다.
    """
    if amount <= 1e-6:
        return arr_f
    # 휘도(0~1)
    y = arr_f[:, :, 0] * 0.299 + arr_f[:, :, 1] * 0.587 + arr_f[:, :, 2] * 0.114
    y8 = Image.fromarray((np.clip(y, 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L")
    blur = np.asarray(y8.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32)
    blur /= 255.0
    del y8

    detail = y - blur                       # 디테일(고주파)
    del blur
    keep = np.abs(detail)                   # 할로 가드용 가중치 → 같은 배열 재사용
    keep /= max(threshold * 4.0, 1e-4)
    np.clip(keep, 0.0, 1.0, out=keep)
    np.subtract(1.0, keep, out=keep)        # 강한 엣지일수록 0 에 가깝게
    detail *= (amount * 1.6)
    detail *= keep
    del keep
    np.clip(detail, -0.05, 0.05, out=detail)

    # 상대 부스트 → 채널 게인 (색비 유지, y=0 픽셀은 그대로)
    detail /= np.maximum(y, 1e-4)
    detail += 1.0
    detail[y < 1e-4] = 1.0
    for c in range(3):
        arr_f[:, :, c] *= detail
    del detail, y
    np.clip(arr_f, 0.0, 1.0, out=arr_f)
    return arr_f


def enhance(img: Image.Image, params: Optional[Dict[str, Any]] = None,
            guard: bool = True, max_workers: int = 1) -> Dict[str, Any]:
    """
    스톡 전용 보정을 적용합니다.

    반환: {"image": PIL, "params": 실제 적용 파라미터, "stats": 처리 요약}
    """
    p = sanitize_params(params, guard=guard)
    work = ImageOps.exif_transpose(img.convert("RGB")) if img.mode != "RGB" else img
    arr_u8 = np.asarray(work, dtype=np.uint8)

    # (1) 화이트밸런스 + 노출 + 하이라이트/암부 + 대비  → 채널별 LUT
    arr_u8 = _apply_wb_tone(arr_u8, p)

    # (2) 생동감/채도 상한 (float, 제자리 연산)
    need_vib = p["vibrance"] > 1e-6 or p["saturation_cap"] < 0.999
    if need_vib:
        arr_f = arr_u8.astype(np.float32)
        arr_f /= 255.0
        _apply_vibrance(arr_f, p["vibrance"], p["saturation_cap"])
        arr_f *= 255.0
        arr_f += 0.5
        np.clip(arr_f, 0.0, 255.0, out=arr_f)
        arr_u8 = arr_f.astype(np.uint8)
        del arr_f

    out_img = Image.fromarray(arr_u8)

    # (3) 크로마 노이즈 억제 (8bit/PIL 경로 — 휘도 디테일 보존)
    if p["chroma_nr"] > 1e-6:
        out_img = _apply_chroma_nr(out_img, p["chroma_nr"])
        arr_u8 = np.asarray(out_img, dtype=np.uint8)

    # (4) 안전 샤프닝(할로 방지)
    if p["sharpen"] > 1e-6:
        arr_f = arr_u8.astype(np.float32)
        arr_f /= 255.0
        _apply_safe_sharpen(arr_f, p["sharpen"], p["sharpen_threshold"])
        arr_f *= 255.0
        arr_f += 0.5
        np.clip(arr_f, 0.0, 255.0, out=arr_f)
        out_img = Image.fromarray(arr_f.astype(np.uint8))
        del arr_f

    # 보정 후 클리핑 통계 — 8bit 휘도(PIL L)로 가볍게 계산
    gray8 = np.asarray(out_img.convert("L"), dtype=np.uint8)
    clip_stats = (round(float((gray8 >= 250).mean() * 100.0), 3),
                  round(float((gray8 <= 4).mean() * 100.0), 3))
    del gray8

    return {
        "image": out_img,
        "params": p,
        "stats": {
            "size": out_img.size,
            "highlight_clip_pct": clip_stats[0],
            "shadow_clip_pct": clip_stats[1],
        },
    }


def auto_tune(metrics: Dict[str, Any], preset_key: str, guard: bool = True) -> Dict[str, float]:
    """
    프리셋을 출발점으로, 이미지 지표에 맞춰 파라미터를 자동으로 다듬습니다.
    (Gemini 없이도 '사진 보정 전문가' 수준의 판단을 흉내내는 규칙 기반 튜닝)
    """
    p = preset_params(preset_key, guard=guard)

    hp = metrics["highlight_clip_pct"]
    sp = metrics["shadow_clip_pct"]
    mean_l = metrics["mean_luma"]
    ss = metrics["sharpness_score"]
    ns = metrics["noise_score"]
    sat = metrics["saturation_mean"]
    cast = metrics["color_cast_max"]

    # 클리핑이 있으면 하이라이트 보호 강화 + 노출 하향
    if hp > 4.0:
        p["highlight_protect"] = min(1.0, p["highlight_protect"] + 0.40)
        p["exposure"] -= 0.18
    elif hp > 1.5:
        p["highlight_protect"] = min(1.0, p["highlight_protect"] + 0.20)
        p["exposure"] -= 0.07

    # 암부가 뭉개졌으면 리프트 강화
    if sp > 12.0:
        p["shadow_lift"] = min(1.0, p["shadow_lift"] + 0.28)
    elif sp > 5.0:
        p["shadow_lift"] = min(1.0, p["shadow_lift"] + 0.12)

    # 전반적 노출 보정
    if mean_l < 0.30:
        p["exposure"] += 0.22
    elif mean_l < 0.40:
        p["exposure"] += 0.10
    elif mean_l > 0.72:
        p["exposure"] -= 0.12
    elif mean_l > 0.64:
        p["exposure"] -= 0.06

    # 흐리면 샤프닝을 조금 올리되 상한 유지
    if ss < 35:
        p["sharpen"] = min(p["sharpen"] + 0.18, 0.55)
    elif ss > 70:
        p["sharpen"] = max(p["sharpen"] - 0.08, 0.12)

    # 노이즈가 많으면 샤프닝을 줄이고 색노이즈 억제를 올린다
    if ns < 40:
        p["sharpen"] = max(p["sharpen"] - 0.12, 0.10)
        p["chroma_nr"] = min(1.0, p["chroma_nr"] + 0.22)
        p["sharpen_threshold"] = min(0.10, p["sharpen_threshold"] + 0.015)

    # 이미 채도가 높으면 생동감을 낮춘다
    if sat > 0.55:
        p["vibrance"] = max(0.0, p["vibrance"] - 0.08)
        p["saturation_cap"] = max(0.72, p["saturation_cap"] - 0.05)
    elif sat < 0.18:
        p["vibrance"] = min(0.40, p["vibrance"] + 0.08)

    # 색 편향이 크면 화이트밸런스 강도를 올린다
    if cast > 0.035:
        p["wb_strength"] = min(1.0, p["wb_strength"] + 0.20)
        p["warmth"] = 0.0  # 자동 판단 시 임의 틸트는 넣지 않는다

    return sanitize_params(p, guard=guard)


# ---------------------------------------------------------------------------
# 3) 저장 / 패키징 유틸
# ---------------------------------------------------------------------------
def save_jpeg(img: Image.Image, target: Any, quality: int = 96, subsampling: int = 0,
              exif_bytes: Optional[bytes] = None, icc_bytes: Optional[bytes] = None,
              keep_metadata: bool = True) -> None:
    """스톡 제출용 JPEG 로 저장합니다(기본 quality 96, subsampling 0 = 4:4:4)."""
    kwargs: Dict[str, Any] = {
        "format": "JPEG",
        "quality": int(clamp(quality, JPEG_QUALITY_MIN, JPEG_QUALITY_MAX)),
        "subsampling": int(subsampling),
        "optimize": True,
        "progressive": False,
    }
    if keep_metadata:
        if exif_bytes:
            kwargs["exif"] = exif_bytes
        if icc_bytes:
            kwargs["icc_profile"] = icc_bytes
    img.save(target, **kwargs)


def jpeg_bytes(img: Image.Image, quality: int = 96, subsampling: int = 0,
               exif_bytes: Optional[bytes] = None, icc_bytes: Optional[bytes] = None,
               keep_metadata: bool = True) -> bytes:
    buf = io.BytesIO()
    save_jpeg(img, buf, quality=quality, subsampling=subsampling,
              exif_bytes=exif_bytes, icc_bytes=icc_bytes, keep_metadata=keep_metadata)
    return buf.getvalue()


def stock_filename(name: str, suffix: str = "_stock", ext: str = ".jpg") -> str:
    """원본 파일명을 영문/숫자/_ 기반 스톡 제출용 파일명으로 정리합니다."""
    base, _ = os.path.splitext(os.path.basename(str(name)))
    safe = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_" for ch in base)
    safe = "_".join(part for part in safe.split("_") if part) or "image"
    return f"{safe}{suffix}{ext}"


def iter_image_files(folder: str, recursive: bool = False) -> List[str]:
    """폴더에서 처리 가능한 이미지 경로 목록."""
    found: List[str] = []
    if not folder or not os.path.isdir(folder):
        return found
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for f in sorted(files):
                if f.lower().endswith(SUPPORTED_EXTENSIONS):
                    found.append(os.path.join(root, f))
    else:
        for f in sorted(os.listdir(folder)):
            path = os.path.join(folder, f)
            if os.path.isfile(path) and f.lower().endswith(SUPPORTED_EXTENSIONS):
                found.append(path)
    return found


def process_path(path: str, preset_key: str = "natural_commercial", use_auto_tune: bool = True,
                 params: Optional[Dict[str, Any]] = None, guard: bool = True,
                 quality: int = 96, subsampling: int = 0, keep_metadata: bool = True,
                 strip_location: bool = True, to_srgb: bool = True) -> Dict[str, Any]:
    """파일 1장: 진단 → 보정 → JPEG 바이트 생성. 배치에서 재사용."""
    with open(path, "rb") as fh:
        raw = fh.read()
    result = analyze(io.BytesIO(raw), filename=os.path.basename(path),
                     source_size_bytes=len(raw), to_srgb=to_srgb)
    img, info, metrics, report = result["image"], result["info"], result["metrics"], result["report"]

    effective = dict(params) if params else (
        auto_tune(metrics, preset_key, guard=guard) if use_auto_tune else preset_params(preset_key, guard=guard)
    )
    enhanced = enhance(img, effective, guard=guard)

    exif = info.get("exif_bytes")
    if keep_metadata:
        if strip_location:
            exif = strip_gps(exif)
    else:
        exif = None
    icc = info.get("icc_profile") if keep_metadata else None
    if to_srgb:
        icc = None  # sRGB 변환했으므로 원본 프로필은 버린다(뷰어가 sRGB 로 해석)

    data = jpeg_bytes(enhanced["image"], quality=quality, subsampling=subsampling,
                      exif_bytes=exif, icc_bytes=icc, keep_metadata=keep_metadata)

    return {
        "source_path": path,
        "filename": os.path.basename(path),
        "out_name": stock_filename(path),
        "metrics": metrics,
        "report": report,
        "params": enhanced["params"],
        "enhanced": enhanced["image"],
        "data": data,
        "bytes": len(data),
        "post_stats": enhanced["stats"],
        "info": {k: v for k, v in info.items() if k not in ("icc_profile", "exif_bytes")},
    }


# ---------------------------------------------------------------------------
# 4) Adobe Stock CSV
# ---------------------------------------------------------------------------
def adobe_category_number(category: Any) -> str:
    """카테고리 이름/번호를 Adobe Stock CSV 용 번호 문자열로 변환합니다."""
    if category is None or category == "":
        return ""
    if isinstance(category, (int, float)):
        return str(int(category))
    text = str(category).strip()
    if text.isdigit():
        return text
    return str(ADOBE_CATEGORY_MAP.get(text.lower(), ""))


def build_adobe_csv(rows: Sequence[Dict[str, Any]]) -> str:
    """
    Adobe Stock 일괄 업로드 CSV.
    헤더: Filename,Title,Keywords,Category,Releases
    Keywords 는 쉼표로 구분하고 csv 모듈이 따옴표로 감쌉니다.
    """
    import csv

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Filename", "Title", "Keywords", "Category", "Releases"])
    for row in rows:
        keywords = row.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.replace(";", ",").split(",") if k.strip()]
        writer.writerow([
            row.get("filename", ""),
            (row.get("title") or "").strip(),
            ", ".join(str(k).strip() for k in keywords),
            adobe_category_number(row.get("category")),
            row.get("releases", "") or "",
        ])
    return buf.getvalue()


def build_shutterstock_csv(rows: Sequence[Dict[str, Any]]) -> str:
    """Shutterstock 벌크 업로드 CSV(참고용). Description/Keywords/Categories/Editorial."""
    import csv

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Filename", "Description", "Keywords", "Categories", "Editorial", "Mature content", "Illustration"])
    for row in rows:
        keywords = row.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.replace(";", ",").split(",") if k.strip()]
        cats = row.get("shutter_category") or adobe_category_number(row.get("category"))
        writer.writerow([
            row.get("filename", ""),
            (row.get("description") or row.get("title") or "").strip(),
            ", ".join(str(k).strip() for k in keywords[:50]),
            cats,
            "yes" if row.get("editorial") else "no",
            "no",
            "no",
        ])
    return buf.getvalue()


def build_korean_csv(rows: Sequence[Dict[str, Any]]) -> str:
    """한글 CSV — 미리캔버스·크라우드픽·통로이미지 입력용(파일명·제목·설명·한글태그·영문키워드·카테고리)."""
    import csv

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(["파일명", "제목", "설명", "한글태그", "영문키워드", "카테고리"])
    for row in rows:
        kw_ko = row.get("keywords_ko") or []
        kw_en = row.get("keywords") or []
        if isinstance(kw_ko, str):
            kw_ko = kw_list(kw_ko)
        if isinstance(kw_en, str):
            kw_en = kw_list(kw_en)
        writer.writerow([
            row.get("filename", ""),
            (row.get("title_ko") or row.get("title") or "").strip(),
            (row.get("description_ko") or row.get("description") or "").strip(),
            ", ".join(str(k).strip() for k in kw_ko),
            ", ".join(str(k).strip() for k in kw_en),
            (row.get("category_ko") or row.get("category") or "").strip(),
        ])
    return "\ufeff" + buf.getvalue()


# ---------------------------------------------------------------------------
# XMP · IPTC 메타데이터 삽입 (스톡 사이트가 읽는 표준) + AI 생성 표시
# ---------------------------------------------------------------------------
# JPEG을 다시 인코딩하면 EXIF·GPS까지 메타가 비워진다. 그 바이너리 앞쪽에
# 우리가 만든 APP1(XMP) · APP13(IPTC-IIM) 세그먼트만 끼워 넣는다.
def _xmp_esc(s: Any) -> str:
    out = str(s if s is not None else "")
    out = out.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out = out.replace('"', "&quot;").replace("'", "&apos;")
    return re.sub(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F]", " ", out)


def _merge_kw(meta: Dict[str, Any], include_ko: bool) -> List[str]:
    kws = uniq_kw(meta.get("kwEn"))
    if include_ko:
        seen = {k.lower() for k in kws}
        for k in uniq_kw(meta.get("kwKo")):
            if k.lower() not in seen:
                seen.add(k.lower())
                kws.append(k)
    return kws


def build_xmp(meta: Dict[str, Any], include_ko: bool = False, ai: Optional[Dict[str, str]] = None) -> str:
    """제목·설명·키워드 XMP. ai={'tool': ...} 이면 IPTC 디지털 소스 유형·AI 라벨을 넣는다."""
    t_en = str(meta.get("titleEn") or "").strip()
    t_ko = str(meta.get("titleKo") or "").strip() if include_ko else ""
    d_en = str(meta.get("descEn") or "").strip()
    d_ko = str(meta.get("descKo") or "").strip() if include_ko else ""
    kws = _merge_kw(meta, include_ko)

    l: List[str] = []
    l.append('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>')
    l.append('<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Stock Photo Studio 3.0">')
    l.append(' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">')
    l.append('  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"')
    l.append('    xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
             + (' xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"' if ai else '') + '>')
    if t_en or t_ko:
        l.append('   <dc:title><rdf:Alt>')
        if t_en:
            l.append('    <rdf:li xml:lang="x-default">' + _xmp_esc(t_en) + '</rdf:li>')
        if t_ko:
            l.append('    <rdf:li xml:lang="ko-KR">' + _xmp_esc(t_ko) + '</rdf:li>')
        l.append('   </rdf:Alt></dc:title>')
    if d_en or d_ko:
        l.append('   <dc:description><rdf:Alt>')
        if d_en:
            l.append('    <rdf:li xml:lang="x-default">' + _xmp_esc(d_en) + '</rdf:li>')
        if d_ko:
            l.append('    <rdf:li xml:lang="ko-KR">' + _xmp_esc(d_ko) + '</rdf:li>')
        l.append('   </rdf:Alt></dc:description>')
    if kws:
        l.append('   <dc:subject><rdf:Bag>')
        for k in kws:
            l.append('    <rdf:li>' + _xmp_esc(k) + '</rdf:li>')
        l.append('   </rdf:Bag></dc:subject>')
    if t_en:
        l.append('   <photoshop:Headline><rdf:Alt><rdf:li xml:lang="x-default">' + _xmp_esc(t_en) + '</rdf:li></rdf:Alt></photoshop:Headline>')
    if ai:
        # AI 생성 이미지 표시 — IPTC 디지털 소스 유형 + XMP 라벨(기계가 읽는 표준값)
        l.append('   <xmp:Label>AI Generated</xmp:Label>')
        l.append('   <Iptc4xmpExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia</Iptc4xmpExt:DigitalSourceType>')
        if ai.get("tool"):
            l.append('   <photoshop:Instructions>' + _xmp_esc("Created with generative AI: " + str(ai["tool"])) + '</photoshop:Instructions>')
    l.append('  </rdf:Description>')
    l.append(' </rdf:RDF>')
    l.append('</x:xmpmeta>')
    l.append(' ' * 80)
    l.append('<?xpacket end="w"?>')  
    return "\n".join(l)


def _iim_dataset(rec: int, ds: int, text: str) -> bytes:
    enc = text.encode("utf-8")[:65533]
    return bytes((0x1C, rec, ds, (len(enc) >> 8) & 0xFF, len(enc) & 0xFF)) + enc


def build_iptc(meta: Dict[str, Any], include_ko: bool = False) -> bytes:
    """IPTC-IIM: 제목(ObjectName)·설명(Caption)·키워드(반복)."""
    t = str(meta.get("titleEn") or "").strip() or (str(meta.get("titleKo") or "").strip() if include_ko else "")
    d = str(meta.get("descEn") or "").strip() or (str(meta.get("descKo") or "").strip() if include_ko else "")
    kws = _merge_kw(meta, include_ko)
    parts = [_iim_dataset(1, 90, "\x1b%G")]
    if t:
        parts.append(_iim_dataset(2, 5, t))
    if d:
        parts.append(_iim_dataset(2, 120, d))
    for k in kws:
        parts.append(_iim_dataset(2, 25, str(k)))
    return b"".join(parts)


def _app1_xmp_segment(xmp_text: str) -> bytes:
    body = ("http://ns.adobe.com/xap/1.0/\x00" + xmp_text).encode("utf-8")[:65000]
    seg_len = len(body) + 2
    return b"\xff\xe1" + seg_len.to_bytes(2, "big") + body


def _app13_iptc_segment(iptc: bytes) -> bytes:
    hdr = b"Photoshop 3.0\x00"
    pad = len(iptc) % 2
    body_len = len(hdr) + 4 + 2 + 2 + 4 + len(iptc) + pad
    seg_len = body_len + 2
    out = bytearray()
    out += b"\xff\xed" + seg_len.to_bytes(2, "big")
    out += hdr
    out += b"8BIM\x04\x04\x00\x00"
    out += len(iptc).to_bytes(4, "big")
    out += iptc
    if pad:
        out += b"\x00"
    return bytes(out)


def inject_jpeg_metadata(jpeg: bytes, xmp_text: str, iptc: Optional[bytes] = None) -> bytes:
    """JPEG 앞쪽의 기존 APP1(Exif/XMP)·APP13(Photoshop)은 버리고 새 XMP·IPTC만 넣는다.
    (GPS·기기정보·옛 메타 제거 + 타이틀·키워드·AI 표시 삽입)"""
    if not jpeg or len(jpeg) < 4 or jpeg[0] != 0xFF or jpeg[1] != 0xD8:
        return jpeg
    app1 = _app1_xmp_segment(xmp_text)
    app13 = _app13_iptc_segment(iptc) if iptc else b""

    out = bytearray()
    out += b"\xff\xd8"
    i = 2
    n = len(jpeg)
    while i + 3 < n:
        if jpeg[i] != 0xFF:
            break
        marker = jpeg[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0xD8 or marker == 0xD9:
            break
        if marker < 0xE0 or marker > 0xEF:
            break
        seg_len = (jpeg[i + 2] << 8) | jpeg[i + 3]
        if seg_len < 2 or i + 2 + seg_len > n:
            break
        if marker != 0xE1 and marker != 0xED:
            out += jpeg[i:i + 2 + seg_len]
        i += 2 + seg_len
    out += app1
    out += app13
    out += jpeg[i:]
    return bytes(out)


def extract_alpha(source: Any) -> Optional[Image.Image]:
    """원본 투명 PNG/RGBA의 알파 채널을 돌려줍니다(불투명하거나 알파가 없으면 None)."""
    try:
        im = Image.open(source)
        im.load()
    except Exception:
        return None
    if im.mode not in ("RGBA", "LA", "P") and "transparency" not in im.info:
        return None
    try:
        rgba = im.convert("RGBA")
        tr = ImageOps.exif_transpose(rgba)
        if tr is not None:
            rgba = tr
        alpha = rgba.getchannel("A")
        if alpha.getextrema()[0] >= 250:
            return None
        return alpha
    except Exception:
        return None


def png_bytes(img: Image.Image, optimize: bool = True) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=optimize)
    return buf.getvalue()
