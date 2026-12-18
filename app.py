"""
대전광역시 약수터 수질 예측 및 음용 안전 판별 웹 앱 (Streamlit)
-------------------------------------------------------------------
필요 파일 (app.py와 같은 폴더에 배치):
  - background.jpeg             : 배경 사진 (기본 자동 로드, 사이드바에서 교체 가능)
  - XGB_NO3_N_model.json        : 화학적 지표(NO3-N) 회귀 모델
  - XGB_Coliform_model.json     : 미생물 지표(Total_Coliform) 분류 모델
  - site_stats.csv              : 지점별 통계/인코딩 표
                                  (없으면 Daejeon_Water_Quality_Raw_Data_v2.csv 자동 탐색)

실행 방법:
  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import xgboost as xgb
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# 1. 기본 설정 및 상수
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="대전 약수터 음수 안전 판별",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent

NO3_MODEL_NAME = "XGB_NO3_N_model.json"
COLIFORM_MODEL_NAME = "XGB_Coliform_model.json"
SITE_STATS_NAME = "site_stats.csv"
RAW_DATA_NAME = "Daejeon_Water_Quality_Raw_Data_v2.csv"

# 기본 배경 이미지: background.jpeg 최우선 탐색
PRIMARY_BG_NAME = "background.jpeg"
BG_CANDIDATES = [
    PRIMARY_BG_NAME,
    "background.jpg",
    "background.png",
    "background.webp",
]

DEFAULT_NO3_FEATURES = [
    "Rain_3d",
    "Rain_7d",
    "Temp_1d",
    "Temp_7d",
    "Soil_0_7cm",
    "Soil_7_28cm",
    "Site_Mean_NO3",
]
DEFAULT_COLIFORM_FEATURES = [
    "Rain_3d",
    "Rain_7d",
    "Temp_1d",
    "Temp_7d",
    "Soil_0_7cm",
    "Soil_7_28cm",
    "Site_Coliform_Rate",
]

# 대전광역시청 대표 좌표 (Open-Meteo 기본 조회용)
DAEJEON_LAT = 36.3504
DAEJEON_LON = 127.3845

NO3_DRINKING_LIMIT = 10.0  # 먹는물 수질기준: 질산성질소 10 mg/L 이하

WEATHER_PRESETS: Dict[str, Dict[str, float]] = {
    "평상시 (봄·가을)": {
        "Rain_3d": 2.0,
        "Rain_7d": 8.0,
        "Temp_1d": 15.0,
        "Temp_7d": 14.5,
        "Soil_0_7cm": 0.25,
        "Soil_7_28cm": 0.27,
    },
    "장마·집중호우 직후": {
        "Rain_3d": 65.0,
        "Rain_7d": 140.0,
        "Temp_1d": 24.5,
        "Temp_7d": 23.8,
        "Soil_0_7cm": 0.44,
        "Soil_7_28cm": 0.43,
    },
    "한여름 고온다습": {
        "Rain_3d": 18.0,
        "Rain_7d": 42.0,
        "Temp_1d": 29.5,
        "Temp_7d": 28.2,
        "Soil_0_7cm": 0.34,
        "Soil_7_28cm": 0.35,
    },
    "겨울 건조·저온": {
        "Rain_3d": 0.0,
        "Rain_7d": 1.0,
        "Temp_1d": -1.5,
        "Temp_7d": 0.5,
        "Soil_0_7cm": 0.19,
        "Soil_7_28cm": 0.22,
    },
}


# ---------------------------------------------------------------------------
# 2. 공통 유틸리티 (CSV 인코딩 자동 판별, 배경 이미지 로드)
# ---------------------------------------------------------------------------
def read_csv_flexible(source) -> pd.DataFrame:
    """UTF-8 / UTF-8-SIG / CP949(EUC-KR) 인코딩 순으로 CSV를 안전하게 읽습니다."""
    if isinstance(source, (bytes, bytearray)):
        last_err: Optional[Exception] = None
        for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
            try:
                return pd.read_csv(io.BytesIO(source), encoding=enc)
            except UnicodeDecodeError as err:
                last_err = err
        raise last_err if last_err else ValueError("CSV 인코딩을 판별하지 못했습니다.")

    last_err = None
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return pd.read_csv(source, encoding=enc)
        except UnicodeDecodeError as err:
            last_err = err
    raise last_err if last_err else ValueError("CSV 인코딩을 판별하지 못했습니다.")


def _mime_from_name(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def _find_background_path() -> Optional[Path]:
    """app.py 폴더에서 background.jpeg를 최우선(대소문자 무관)으로 탐색합니다."""
    exact_primary = APP_DIR / PRIMARY_BG_NAME
    if exact_primary.is_file():
        return exact_primary

    # 대소문자 차이(예: background.JPEG) 및 확장자 예비 탐색
    lower_map = {
        p.name.lower(): p
        for p in APP_DIR.iterdir()
        if p.is_file()
    }
    for candidate in BG_CANDIDATES:
        matched = lower_map.get(candidate.lower())
        if matched is not None:
            return matched

    return None


@st.cache_data(show_spinner=False)
def _read_local_bg(path_str: str, mtime: float) -> bytes:
    # mtime을 캐시 키에 포함해 background.jpeg 교체 시 자동 반영
    _ = mtime
    return Path(path_str).read_bytes()


def load_background_bytes(uploaded_bg) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    if uploaded_bg is not None:
        return (
            uploaded_bg.getvalue(),
            _mime_from_name(uploaded_bg.name),
            f"업로드 파일: {uploaded_bg.name}",
        )

    bg_path = _find_background_path()
    if bg_path is not None:
        stat = bg_path.stat()
        return (
            _read_local_bg(str(bg_path), stat.st_mtime),
            _mime_from_name(bg_path.name),
            f"로컬 파일: {bg_path.name}",
        )

    return None, None, None


# ---------------------------------------------------------------------------
# 3. 배경 이미지 및 Glassmorphism 스타일 적용
# ---------------------------------------------------------------------------
def apply_custom_theme(
    bg_bytes: Optional[bytes],
    bg_mime: Optional[str],
    overlay_alpha: float = 0.56,
    blur_px: int = 12,
) -> None:
    if bg_bytes and bg_mime:
        encoded = base64.b64encode(bg_bytes).decode("utf-8")
        bg_css = f"""
        background-image:
            linear-gradient(145deg, rgba(7, 22, 18, {overlay_alpha:.2f}), rgba(10, 28, 34, {min(overlay_alpha + 0.12, 0.90):.2f})),
            url("data:{bg_mime};base64,{encoded}");
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
        background-repeat: no-repeat;
        """
    else:
        bg_css = """
        background: linear-gradient(135deg, #0b241d 0%, #10322b 45%, #0c2230 100%);
        background-attachment: fixed;
        """

    blur_rule = (
        f"backdrop-filter: blur({blur_px}px); -webkit-backdrop-filter: blur({blur_px}px);"
        if blur_px > 0
        else "backdrop-filter: none; -webkit-backdrop-filter: none;"
    )

    st.markdown(
        f"""
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        html, body, [class*="css"] {{
            font-family: 'Pretendard', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
        }}

        .stApp {{
            {bg_css}
            color: #F3F8F6;
        }}

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* 사이드바 반투명 다크 스타일 */
        [data-testid="stSidebar"] {{
            background: rgba(9, 21, 18, 0.86) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-right: 1px solid rgba(255, 255, 255, 0.12);
        }}

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] small {{
            color: #EBF5F1 !important;
        }}

        /* 사이드바 업로더/버튼/입력칸 가독성 보정 */
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
            background: rgba(255, 255, 255, 0.08) !important;
            border: 1px dashed rgba(147, 230, 196, 0.40) !important;
            border-radius: 10px;
        }}
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stSidebar"] button {{
            background: rgba(24, 78, 62, 0.86) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(147, 230, 196, 0.35) !important;
        }}
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: rgba(255, 255, 255, 0.10) !important;
            color: #FFFFFF !important;
            border-color: rgba(255, 255, 255, 0.22) !important;
        }}

        /* 드롭다운 팝업 가독성 */
        [data-baseweb="popover"] [role="listbox"],
        [data-baseweb="popover"] [role="option"] {{
            background-color: #102620 !important;
            color: #F3F8F6 !important;
        }}
        [data-baseweb="popover"] [role="option"]:hover,
        [data-baseweb="popover"] [aria-selected="true"] {{
            background-color: rgba(52, 211, 153, 0.25) !important;
        }}

        /* 메인 영역 컨테이너 여백 */
        .block-container {{
            padding-top: 2.0rem;
            padding-bottom: 2.8rem;
            max-width: 1180px;
        }}

        /* 헤더 배너 */
        .hero-card {{
            background: rgba(11, 29, 24, 0.64);
            {blur_rule}
            border: 1px solid rgba(190, 235, 215, 0.24);
            border-radius: 20px;
            padding: 1.65rem 1.9rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.26);
        }}

        .hero-eyebrow {{
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            color: #93E6C4;
            background: rgba(56, 178, 134, 0.18);
            border: 1px solid rgba(147, 230, 196, 0.35);
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }}

        .hero-title {{
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.25;
            margin: 0 0 0.45rem 0;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }}

        .hero-sub {{
            font-size: 0.96rem;
            color: rgba(235, 246, 241, 0.88);
            margin: 0;
            line-height: 1.5;
        }}

        /* 유리 질감 카드 */
        .glass-card {{
            background: rgba(11, 27, 23, 0.66);
            {blur_rule}
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 18px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        }}

        .section-label {{
            font-size: 0.88rem;
            font-weight: 700;
            color: #A7EBD0;
            letter-spacing: 0.02em;
            margin-bottom: 0.55rem;
        }}

        /* 신호등 결과 카드 */
        .status-card {{
            border-radius: 20px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.15rem;
            {blur_rule}
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        }}
        .status-safe {{
            background: linear-gradient(135deg, rgba(16, 94, 65, 0.84), rgba(14, 58, 45, 0.82));
            border: 1.5px solid rgba(110, 231, 183, 0.55);
        }}
        .status-warn {{
            background: linear-gradient(135deg, rgba(133, 86, 12, 0.86), rgba(84, 56, 12, 0.84));
            border: 1.5px solid rgba(253, 224, 71, 0.55);
        }}
        .status-danger {{
            background: linear-gradient(135deg, rgba(136, 28, 36, 0.88), rgba(84, 18, 24, 0.86));
            border: 1.5px solid rgba(252, 165, 165, 0.60);
        }}

        .status-badge {{
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            color: #FFFFFF;
            margin-bottom: 0.4rem;
        }}

        .status-headline {{
            font-size: 1.6rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0.1rem 0 0.35rem 0;
        }}

        .status-desc {{
            font-size: 0.94rem;
            color: rgba(255, 255, 255, 0.92);
            margin: 0;
            line-height: 1.5;
        }}

        /* 지표 숫자 카드 */
        .metric-value {{
            font-size: 2.1rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.15;
            margin: 0.25rem 0;
        }}
        .metric-unit {{
            font-size: 1rem;
            font-weight: 600;
            color: rgba(226, 240, 235, 0.82);
            margin-left: 0.2rem;
        }}
        .metric-foot {{
            font-size: 0.86rem;
            color: rgba(222, 239, 233, 0.84);
            margin-top: 0.55rem;
            line-height: 1.45;
        }}

        .bar-track {{
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            overflow: hidden;
            margin: 0.55rem 0 0.25rem 0;
        }}
        .bar-fill {{
            height: 100%;
            border-radius: 999px;
        }}

        /* 하단 안내 문구 */
        .disclaimer-box {{
            background: rgba(12, 22, 26, 0.78);
            {blur_rule}
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-left: 4px solid #F59E0B;
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            font-size: 0.84rem;
            color: rgba(235, 242, 245, 0.88);
            line-height: 1.55;
            margin-top: 1rem;
        }}

        /* Streamlit 기본 위젯 가독성 보정 */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(11, 27, 23, 0.62);
            {blur_rule}
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            border-radius: 16px;
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid rgba(147, 230, 196, 0.35);
            background: rgba(19, 68, 53, 0.82);
            color: #F4FBF8;
            transition: all 0.18s ease;
        }}
        .stButton > button:hover {{
            border-color: #93E6C4;
            background: rgba(28, 98, 76, 0.95);
            color: #FFFFFF;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            background: rgba(11, 27, 23, 0.58);
            padding: 0.35rem;
            border-radius: 12px;
            gap: 0.35rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            color: rgba(235, 246, 241, 0.84);
            border-radius: 9px;
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background: rgba(56, 178, 134, 0.30) !important;
            color: #FFFFFF !important;
        }}
        label, .stCaption, p {{
            color: #EEF6F3;
        }}
        div[data-testid="stExpander"] {{
            background: rgba(11, 27, 23, 0.62);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 4. 모델 및 지점 데이터 로더
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_booster_from_path(path_str: str) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(path_str)
    return booster


def load_booster_from_bytes(model_bytes: bytes) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(bytearray(model_bytes))
    return booster


def detect_site_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("Site", "Station", "약수터명", "지점", "지점명"):
        if col in df.columns:
            return col
    return None


def build_site_stats_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """모델 학습 노트북과 동일한 필터링 및 시계열 70:30 분할 기준 인코딩 생성."""
    df = raw_df.copy()
    site_col = detect_site_column(df)
    if site_col is None:
        raise ValueError(
            f"지점 이름 열('Site' 또는 'Station')을 찾지 못했습니다. 현재 열: {df.columns.tolist()}"
        )

    required = ["NO3_N", "Total_Coliform"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"필수 수질 열이 누락되었습니다: {missing}")

    df["NO3_N"] = pd.to_numeric(df["NO3_N"], errors="coerce")
    df["Total_Coliform"] = pd.to_numeric(df["Total_Coliform"], errors="coerce")
    df = df.dropna()

    range_rules = [
        ("Rain_3d", 0.0, None),
        ("Rain_7d", 0.0, None),
        ("Temp_1d", -20.0, 40.0),
        ("Temp_7d", -20.0, 40.0),
        ("Soil_0_7cm", 0.0, 0.6),
        ("Soil_7_28cm", 0.0, 0.6),
        ("NO3_N", 0.0, 20.0),
    ]
    for col, low, high in range_rules:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=[col])
            if low is not None:
                df = df[df[col] >= low]
            if high is not None:
                df = df[df[col] <= high]

    if "Sample_ID" in df.columns:
        df = df.set_index("Sample_ID")

    df["Total_Coliform"] = df["Total_Coliform"].astype(int)

    # 모델 학습과 동일한 시계열 분할 (shuffle=False, 70:30)
    train_df, _ = train_test_split(df, test_size=0.3, shuffle=False)

    train_stats = (
        train_df.groupby(site_col)
        .agg(
            Site_Mean_NO3=("NO3_N", "mean"),
            Site_Coliform_Rate=("Total_Coliform", "mean"),
            Train_Count=("NO3_N", "count"),
        )
        .reset_index()
        .rename(columns={site_col: "Site"})
    )

    all_stats = (
        df.groupby(site_col)
        .agg(
            Total_Count=("NO3_N", "count"),
            All_Mean_NO3=("NO3_N", "mean"),
            Coliform_Detect_Count=("Total_Coliform", "sum"),
            All_Coliform_Rate=("Total_Coliform", "mean"),
        )
        .reset_index()
        .rename(columns={site_col: "Site"})
    )

    merged = pd.merge(all_stats, train_stats, on="Site", how="left")
    merged["Site_Mean_NO3"] = merged["Site_Mean_NO3"].fillna(train_df["NO3_N"].mean())
    merged["Site_Coliform_Rate"] = merged["Site_Coliform_Rate"].fillna(
        train_df["Total_Coliform"].mean()
    )
    merged["Train_Count"] = merged["Train_Count"].fillna(0).astype(int)
    return merged.sort_values("Site").reset_index(drop=True)


def normalize_site_stats(df: pd.DataFrame) -> pd.DataFrame:
    """이미 생성된 site_stats.csv의 열 이름 표준화."""
    out = df.copy()
    if "Site" not in out.columns and "Station" in out.columns:
        out = out.rename(columns={"Station": "Site"})
    if "Site" not in out.columns:
        site_col = detect_site_column(out)
        if site_col:
            out = out.rename(columns={site_col: "Site"})
        else:
            raise ValueError(
                f"site_stats.csv에 지점 열('Site' 또는 'Station')이 없습니다. 열 목록: {out.columns.tolist()}"
            )

    for col in ("Site_Mean_NO3", "Site_Coliform_Rate"):
        if col not in out.columns:
            raise ValueError(f"site_stats.csv에 필수 열 '{col}'이 없습니다.")

    if "All_Mean_NO3" not in out.columns:
        out["All_Mean_NO3"] = out["Site_Mean_NO3"]
    if "All_Coliform_Rate" not in out.columns:
        out["All_Coliform_Rate"] = out["Site_Coliform_Rate"]
    if "Total_Count" not in out.columns:
        out["Total_Count"] = np.nan
    if "Coliform_Detect_Count" not in out.columns:
        out["Coliform_Detect_Count"] = np.nan

    return out.sort_values("Site").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_local_site_stats() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    stats_path = APP_DIR / SITE_STATS_NAME
    if stats_path.is_file():
        return (
            normalize_site_stats(read_csv_flexible(stats_path)),
            f"로컬 파일: {SITE_STATS_NAME}",
        )

    raw_path = APP_DIR / RAW_DATA_NAME
    if raw_path.is_file():
        return (
            build_site_stats_from_raw(read_csv_flexible(raw_path)),
            f"로컬 원본 자동 집계: {RAW_DATA_NAME}",
        )

    return None, None


# ---------------------------------------------------------------------------
# 5. Open-Meteo 최근 기상·토양수분 자동 조회
# ---------------------------------------------------------------------------
def fetch_open_meteo_daejeon(lat: float = DAEJEON_LAT, lon: float = DAEJEON_LON) -> Dict[str, float]:
    """
    Open-Meteo Forecast API(past_days=7)로 최근 기상 시차 변수 조회.
    ※ Forecast API 토양수분 깊이 구간(0-1, 1-3, 3-9, 9-27cm)은 ERA5(0-7, 7-28cm)와
      다소 차이가 있어 가중 평균 근사치로 변환 후 반환합니다.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum,temperature_2m_mean",
        "hourly": "soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm",
        "past_days": 7,
        "forecast_days": 1,
        "timezone": "Asia/Seoul",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    payload = resp.json()

    daily = payload["daily"]
    precip = [0.0 if v is None else float(v) for v in daily.get("precipitation_sum", [])]
    temps = [float(v) for v in daily.get("temperature_2m_mean", []) if v is not None]

    if not precip or not temps:
        raise ValueError("Open-Meteo 응답에 일별 강수량 또는 기온 데이터가 비어 있습니다.")

    # 직전 7일(오늘 제외 가능한 경우 마지막 이전 7일 우선 사용)
    past_precip = precip[:-1] if len(precip) >= 8 else precip[-7:]
    past_temps = temps[:-1] if len(temps) >= 8 else temps[-7:]

    rain_3d = float(sum(past_precip[-3:]))
    rain_7d = float(sum(past_precip[-7:]))
    temp_1d = float(past_temps[-1])
    temp_7d = float(np.mean(past_temps[-7:]))

    hourly = payload.get("hourly", {})

    def _recent_mean(key: str) -> float:
        vals = [float(v) for v in hourly.get(key, [])[-24:] if v is not None]
        return float(np.mean(vals)) if vals else np.nan

    sm_0_1 = _recent_mean("soil_moisture_0_to_1cm")
    sm_1_3 = _recent_mean("soil_moisture_1_to_3cm")
    sm_3_9 = _recent_mean("soil_moisture_3_to_9cm")
    sm_9_27 = _recent_mean("soil_moisture_9_to_27cm")

    # 깊이 가중 근사 (0~7cm / 7~28cm)
    soil_0_7 = (1 * sm_0_1 + 2 * sm_1_3 + 4 * sm_3_9) / 7.0
    soil_7_28 = (2 * sm_3_9 + 18 * sm_9_27) / 20.0

    if np.isnan(soil_0_7):
        soil_0_7 = 0.25
    if np.isnan(soil_7_28):
        soil_7_28 = 0.27

    return {
        "Rain_3d": round(max(0.0, min(300.0, rain_3d)), 1),
        "Rain_7d": round(max(0.0, min(500.0, rain_7d)), 1),
        "Temp_1d": round(max(-20.0, min(40.0, temp_1d)), 1),
        "Temp_7d": round(max(-20.0, min(40.0, temp_7d)), 1),
        "Soil_0_7cm": round(max(0.0, min(0.6, soil_0_7)), 3),
        "Soil_7_28cm": round(max(0.0, min(0.6, soil_7_28)), 3),
    }


# ---------------------------------------------------------------------------
# 6. 예측 및 신호등 판정 함수
# ---------------------------------------------------------------------------
def predict_single(
    booster: xgb.Booster,
    feature_values: Dict[str, float],
    default_features: List[str],
    model_label: str,
) -> Tuple[float, List[str]]:
    expected = booster.feature_names if booster.feature_names else default_features
    missing = [name for name in expected if name not in feature_values]
    if missing:
        raise KeyError(
            f"{model_label} 모델이 요구하는 피처가 입력에 없습니다: {missing} (전체 순서: {expected})"
        )

    row_df = pd.DataFrame([[float(feature_values[name]) for name in expected]], columns=expected)
    dmatrix = xgb.DMatrix(row_df)
    pred = float(booster.predict(dmatrix)[0])
    return pred, expected


def evaluate_safety(
    no3_pred: float,
    coliform_prob: float,
    no3_warn: float,
    coliform_warn: float,
    coliform_danger: float,
) -> Tuple[str, str, str, List[str]]:
    """
    이원화 보수적(OR 조건) 신호등 판정.
    반환: (css_class, 등급명, 요약 문구, 트리거 사유 목록)
    """
    danger_reasons: List[str] = []
    warn_reasons: List[str] = []

    if no3_pred >= NO3_DRINKING_LIMIT:
        danger_reasons.append(f"예측 NO₃-N 농도({no3_pred:.2f} mg/L)가 먹는물 기준(10 mg/L) 이상")
    elif no3_pred >= no3_warn:
        warn_reasons.append(f"예측 NO₃-N 농도({no3_pred:.2f} mg/L)가 주의 기준({no3_warn:.1f} mg/L) 이상")

    if coliform_prob >= coliform_danger:
        danger_reasons.append(
            f"총대장균군 검출 확률({coliform_prob * 100:.1f}%)이 위험 기준({coliform_danger * 100:.0f}%) 이상"
        )
    elif coliform_prob >= coliform_warn:
        warn_reasons.append(
            f"총대장균군 검출 확률({coliform_prob * 100:.1f}%)이 주의 기준({coliform_warn * 100:.0f}%) 이상"
        )

    if danger_reasons:
        return (
            "status-danger",
            "🔴 음용 비권장",
            "화학적 또는 미생물 지표 중 하나 이상이 고위험 구간에 진입했습니다. 직접 음용을 삼가시고 최신 공식 수질검사를 확인하세요.",
            danger_reasons + warn_reasons,
        )
    if warn_reasons:
        return (
            "status-warn",
            "🟡 음용 주의 · 확인 권장",
            "기준치에 미달하거나 경계 구간에 위치합니다. 강우 직후 또는 기온 상승기에는 가급적 끓여 드시거나 최신 검사 결과를 확인하세요.",
            warn_reasons,
        )
    return (
        "status-safe",
        "🟢 상대적 양호",
        "두 예측 지표 모두 설정된 주의 기준 미만입니다. 다만 모델 외 오염원(일반세균 등) 가능성을 고려해 현장 안내판을 함께 확인하세요.",
        ["예측 NO₃-N 농도 및 총대장균군 검출 확률이 모두 주의 기준 미만"],
    )


# ---------------------------------------------------------------------------
# 7. 세션 상태 초기화 (기상 입력값)
# ---------------------------------------------------------------------------
for key, val in WEATHER_PRESETS["평상시 (봄·가을)"].items():
    if key not in st.session_state:
        st.session_state[key] = val

if "weather_source" not in st.session_state:
    st.session_state["weather_source"] = "기본값 (평상시 시나리오)"


# ---------------------------------------------------------------------------
# 8. 사이드바 (배경 사진 설정, 파일 상태, 판정 기준)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ 설정 & 파일 연동")

    with st.expander("🖼️ 배경 사진 (background.jpeg)", expanded=True):
        st.caption("같은 폴더의 `background.jpeg`가 자동 적용됩니다. 다른 사진으로 바꾸려면 아래에 올리세요.")
        uploaded_bg = st.file_uploader(
            "배경 사진 교체 (선택)",
            type=["jpeg", "jpg", "png", "webp"],
        )
        overlay_alpha = st.slider(
            "배경 어두운 정도 (가독성 조절)",
            min_value=0.20,
            max_value=0.85,
            value=0.52,
            step=0.02,
        )
        blur_px = st.slider("유리 카드 블러 강도 (px)", min_value=0, max_value=20, value=12, step=1)

    with st.expander("📁 모델 · 데이터 파일", expanded=False):
        st.caption("같은 폴더에 파일이 있으면 자동 로드되며, 없을 때 아래에서 직접 올릴 수 있습니다.")
        up_no3 = st.file_uploader(NO3_MODEL_NAME, type=["json"], key="up_no3")
        up_col = st.file_uploader(COLIFORM_MODEL_NAME, type=["json"], key="up_col")
        up_stats = st.file_uploader(
            f"{SITE_STATS_NAME} 또는 원본 v2.csv",
            type=["csv"],
            key="up_stats",
        )

    with st.expander("🚦 신호등 판정 기준 조정", expanded=False):
        no3_warn = st.slider("NO₃-N 주의 기준 (mg/L)", 3.0, 9.5, 7.0, 0.5)
        coliform_warn_pct = st.slider("총대장균군 주의 기준 (%)", 10, 60, 30, 5)
        coliform_danger_pct = st.slider("총대장균군 비권장 기준 (%)", 30, 90, 50, 5)
        if coliform_danger_pct <= coliform_warn_pct:
            st.warning("비권장 기준은 주의 기준보다 크게 설정해 주세요.")
            coliform_danger_pct = min(95, coliform_warn_pct + 10)

    with st.expander("📍 Open-Meteo 조회 좌표", expanded=False):
        lat = st.number_input("위도 (Latitude)", value=DAEJEON_LAT, format="%.4f")
        lon = st.number_input("경도 (Longitude)", value=DAEJEON_LON, format="%.4f")


# 배경 CSS 즉시 적용 (background.jpeg 자동 탐색)
bg_bytes, bg_mime, bg_source = load_background_bytes(uploaded_bg)
apply_custom_theme(bg_bytes, bg_mime, overlay_alpha=overlay_alpha, blur_px=blur_px)


# 모델 & 데이터 로드
no3_booster: Optional[xgb.Booster] = None
coliform_booster: Optional[xgb.Booster] = None
site_stats_df: Optional[pd.DataFrame] = None
file_messages: List[str] = []

try:
    if up_no3 is not None:
        no3_booster = load_booster_from_bytes(up_no3.getvalue())
        file_messages.append(f"NO₃-N 모델: 업로드({up_no3.name})")
    elif (APP_DIR / NO3_MODEL_NAME).is_file():
        no3_booster = load_booster_from_path(str(APP_DIR / NO3_MODEL_NAME))
        file_messages.append(f"NO₃-N 모델: 로컬({NO3_MODEL_NAME})")
except Exception as exc:
    st.error(f"NO₃-N 모델 로드 실패: {exc}")

try:
    if up_col is not None:
        coliform_booster = load_booster_from_bytes(up_col.getvalue())
        file_messages.append(f"총대장균군 모델: 업로드({up_col.name})")
    elif (APP_DIR / COLIFORM_MODEL_NAME).is_file():
        coliform_booster = load_booster_from_path(str(APP_DIR / COLIFORM_MODEL_NAME))
        file_messages.append(f"총대장균군 모델: 로컬({COLIFORM_MODEL_NAME})")
except Exception as exc:
    st.error(f"총대장균군 모델 로드 실패: {exc}")

try:
    if up_stats is not None:
        uploaded_df = read_csv_flexible(up_stats.getvalue())
        if "Site_Mean_NO3" in uploaded_df.columns and "Site_Coliform_Rate" in uploaded_df.columns:
            site_stats_df = normalize_site_stats(uploaded_df)
            file_messages.append(f"지점 표: 업로드({up_stats.name})")
        else:
            site_stats_df = build_site_stats_from_raw(uploaded_df)
            file_messages.append(f"지점 표(자동 집계): 업로드({up_stats.name})")
    else:
        local_df, stats_src = load_local_site_stats()
        if local_df is not None and stats_src:
            site_stats_df = local_df
            file_messages.append(f"지점 표: {stats_src}")
except Exception as exc:
    st.error(f"지점 통계 데이터 처리 실패: {exc}")


# ---------------------------------------------------------------------------
# 9. 상단 히어로 배너
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">대전광역시 42개소 약수터 · Dual XGBoost Safety Check</div>
        <h1 class="hero-title">💧 대전 약수터 수질 예측 & 음용 안전 판별</h1>
        <p class="hero-sub">
            화학적 지표(<strong>NO₃-N 회귀</strong>)와 미생물 지표(<strong>총대장균군 분류</strong>)를 이원화하여,
            약수터별 과거 수질 이력과 최근 기상·토양수분 시차(Lag) 변수 기반의 음용 안전도를 실시간 점검합니다.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 누락 파일 안내
missing_items: List[str] = []
if no3_booster is None:
    missing_items.append(NO3_MODEL_NAME)
if coliform_booster is None:
    missing_items.append(COLIFORM_MODEL_NAME)
if site_stats_df is None:
    missing_items.append(f"{SITE_STATS_NAME} (또는 {RAW_DATA_NAME})")

if missing_items:
    st.warning(
        "아직 연결되지 않은 파일이 있습니다: **"
        + ", ".join(missing_items)
        + "**. `app.py`와 같은 폴더에 두거나 왼쪽 사이드바 **[📁 모델 · 데이터 파일]**에서 직접 업로드해 주세요."
    )


# ---------------------------------------------------------------------------
# 10. 입력 섹션 (약수터 선택 + 기상·토양 변수)
# ---------------------------------------------------------------------------
col_site, col_weather = st.columns([1.05, 1.95], gap="large")

with col_site:
    with st.container(border=True):
        st.markdown('<div class="section-label">1. 약수터 선택</div>', unsafe_allow_html=True)

        if site_stats_df is not None and not site_stats_df.empty:
            site_names = site_stats_df["Site"].tolist()
            selected_site = st.selectbox(
                "조회할 대전 약수터",
                options=site_names,
                index=0,
                label_visibility="collapsed",
            )
            site_row = site_stats_df.loc[site_stats_df["Site"] == selected_site].iloc[0]
            site_mean_no3 = float(site_row["Site_Mean_NO3"])
            site_coliform_rate = float(site_row["Site_Coliform_Rate"])
            total_count = site_row.get("Total_Count", np.nan)
            detect_count = site_row.get("Coliform_Detect_Count", np.nan)

            history_line = ""
            if pd.notna(total_count):
                detect_txt = str(int(detect_count)) if pd.notna(detect_count) else "-"
                history_line = f"• <b>전체 검사 이력:</b> {int(total_count)}회 (검출 {detect_txt}회)"

            st.markdown(
                f"""
                <div style="margin-top:0.65rem; font-size:0.9rem; line-height:1.75;">
                    • <b>Train 기준 평균 NO₃-N:</b> {site_mean_no3:.2f} mg/L<br>
                    • <b>Train 기준 대장균군 검출률:</b> {site_coliform_rate * 100:.1f}%<br>
                    {history_line}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            selected_site = "수동 테스트 지점"
            st.info("지점 통계 CSV가 없어 테스트용 기저 값을 직접 입력합니다.")
            site_mean_no3 = st.number_input("테스트 Site_Mean_NO3 (mg/L)", 0.0, 20.0, 2.5, 0.1)
            site_coliform_rate = (
                st.slider("테스트 Site_Coliform_Rate (%)", 0, 100, 25, 1) / 100.0
            )

        if bg_source:
            st.caption(f"🖼️ 배경: {bg_source}")
        else:
            st.caption(f"🖼️ 배경: 기본 그라데이션 (폴더에 {PRIMARY_BG_NAME} 파일을 두면 자동 적용)")

with col_weather:
    with st.container(border=True):
        st.markdown(
            '<div class="section-label">2. 기상 · 토양수분 시차 변수 (최근 조건 입력)</div>',
            unsafe_allow_html=True,
        )

        bcols = st.columns([1.45, 1, 1, 1, 1])
        if bcols[0].button("🌐 Open-Meteo 불러오기", use_container_width=True):
            try:
                fetched = fetch_open_meteo_daejeon(lat=lat, lon=lon)
                for k, v in fetched.items():
                    st.session_state[k] = v
                st.session_state["weather_source"] = f"Open-Meteo 최근 7일 ({lat:.3f}, {lon:.3f})"
                st.toast("대전 최근 기상·토양수분 데이터를 불러왔습니다.", icon="✅")
            except Exception as exc:
                st.error(f"Open-Meteo 조회 실패 (직접 입력으로 계속 진행할 수 있습니다): {exc}")

        preset_labels = [
            ("평상시", "평상시 (봄·가을)"),
            ("호우 직후", "장마·집중호우 직후"),
            ("여름 고온", "한여름 고온다습"),
            ("겨울 건조", "겨울 건조·저온"),
        ]
        for idx, (short_name, full_key) in enumerate(preset_labels, start=1):
            if bcols[idx].button(short_name, use_container_width=True):
                for k, v in WEATHER_PRESETS[full_key].items():
                    st.session_state[k] = v
                st.session_state["weather_source"] = f"시나리오 프리셋: {full_key}"

        st.caption(f"현재 입력 출처: {st.session_state['weather_source']}")

        w1, w2, w3 = st.columns(3)
        with w1:
            rain_3d = st.number_input("3일 누적 강우 (Rain_3d, mm)", 0.0, 500.0, step=1.0, key="Rain_3d")
            soil_0_7 = st.slider("표층 토양수분 (0~7cm)", 0.0, 0.60, step=0.01, key="Soil_0_7cm")
        with w2:
            rain_7d = st.number_input("7일 누적 강우 (Rain_7d, mm)", 0.0, 800.0, step=1.0, key="Rain_7d")
            soil_7_28 = st.slider("심층 토양수분 (7~28cm)", 0.0, 0.60, step=0.01, key="Soil_7_28cm")
        with w3:
            temp_1d = st.number_input("전일 기온 (Temp_1d, °C)", -20.0, 40.0, step=0.5, key="Temp_1d")
            temp_7d = st.number_input("7일 평균기온 (Temp_7d, °C)", -20.0, 40.0, step=0.5, key="Temp_7d")

if rain_3d > rain_7d:
    st.caption("ℹ️ 참고: 일반적으로 7일 누적 강우(Rain_7d)는 3일 누적 강우(Rain_3d) 이상입니다.")


# ---------------------------------------------------------------------------
# 11. 예측 실행 & 결과 표시
# ---------------------------------------------------------------------------
feature_payload = {
    "Rain_3d": float(rain_3d),
    "Rain_7d": float(rain_7d),
    "Temp_1d": float(temp_1d),
    "Temp_7d": float(temp_7d),
    "Soil_0_7cm": float(soil_0_7),
    "Soil_7_28cm": float(soil_7_28),
    "Site_Mean_NO3": float(site_mean_no3),
    "Site_Coliform_Rate": float(site_coliform_rate),
}

if no3_booster is not None and coliform_booster is not None:
    try:
        no3_pred, no3_feats = predict_single(
            no3_booster, feature_payload, DEFAULT_NO3_FEATURES, "NO₃-N 회귀"
        )
        no3_pred = max(0.0, no3_pred)

        coliform_prob, col_feats = predict_single(
            coliform_booster, feature_payload, DEFAULT_COLIFORM_FEATURES, "총대장균군 분류"
        )
        coliform_prob = max(0.0, min(1.0, coliform_prob))

        css_cls, label, desc, reasons = evaluate_safety(
            no3_pred=no3_pred,
            coliform_prob=coliform_prob,
            no3_warn=no3_warn,
            coliform_warn=coliform_warn_pct / 100.0,
            coliform_danger=coliform_danger_pct / 100.0,
        )

        safe_site = html.escape(str(selected_site))
        reasons_html = " · ".join(html.escape(r) for r in reasons)
        st.markdown(
            f"""
            <div class="status-card {css_cls}">
                <div class="status-badge">선택 지점: {safe_site}</div>
                <div class="status-headline">{label}</div>
                <p class="status-desc">{desc}</p>
                <p style="margin:0.65rem 0 0 0; font-size:0.86rem; color:rgba(255,255,255,0.88);">
                    <b>판정 근거:</b> {reasons_html}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 이원화 상세 예측 카드
        m1, m2 = st.columns(2, gap="large")
        no3_ratio = min(100.0, (no3_pred / NO3_DRINKING_LIMIT) * 100.0)
        no3_bar_color = (
            "#F87171"
            if no3_pred >= NO3_DRINKING_LIMIT
            else ("#FBBF24" if no3_pred >= no3_warn else "#34D399")
        )
        col_pct = coliform_prob * 100.0
        col_bar_color = (
            "#F87171"
            if col_pct >= coliform_danger_pct
            else ("#FBBF24" if col_pct >= coliform_warn_pct else "#34D399")
        )

        with m1:
            delta_no3 = no3_pred - site_mean_no3
            sign = "+" if delta_no3 >= 0 else ""
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="section-label">화학적 지표 · NO₃-N 회귀 모델</div>
                    <div class="metric-value">{no3_pred:.2f}<span class="metric-unit">mg/L</span></div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{no3_ratio:.1f}%; background:{no3_bar_color};"></div>
                    </div>
                    <div class="metric-foot">
                        먹는물 수질기준(10 mg/L) 대비 <b>{no3_ratio:.1f}%</b><br>
                        지점 기저 평균({site_mean_no3:.2f} mg/L) 대비 <b>{sign}{delta_no3:.2f} mg/L</b><br>
                        <i>※ SHAP 분석상 지점 고유 특성이 지배적</i>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            delta_col = (coliform_prob - site_coliform_rate) * 100.0
            sign_c = "+" if delta_col >= 0 else ""
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="section-label">미생물 지표 · 총대장균군 분류 모델</div>
                    <div class="metric-value">{col_pct:.1f}<span class="metric-unit">%</span></div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{min(100.0, col_pct):.1f}%; background:{col_bar_color};"></div>
                    </div>
                    <div class="metric-foot">
                        주의 {coliform_warn_pct}% / 비권장 {coliform_danger_pct}% 기준 적용<br>
                        지점 과거 검출률({site_coliform_rate * 100:.1f}%) 대비 <b>{sign_c}{delta_col:.1f}%p</b><br>
                        <i>※ SHAP 분석상 7일 누적 강우·전일 기온 기여 뚜렷</i>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 하단 탭: 과거 지점 비교 & 모델 정보
        tab_compare, tab_info = st.tabs(["📊 지점 이력 비교", "🔎 입력 피처 · 모델 정보"])

        with tab_compare:
            if site_stats_df is not None and not site_stats_df.empty:
                avg_no3_all = float(site_stats_df["Site_Mean_NO3"].mean())
                avg_col_all = float(site_stats_df["Site_Coliform_Rate"].mean()) * 100.0

                c_left, c_right = st.columns(2)
                with c_left:
                    st.caption("NO₃-N 농도 비교 (mg/L)")
                    comp_no3 = pd.DataFrame(
                        {
                            "구분": ["대전 지점 평균", f"{selected_site} 기저 평균", "현재 예측치"],
                            "NO₃-N (mg/L)": [
                                round(avg_no3_all, 2),
                                round(site_mean_no3, 2),
                                round(no3_pred, 2),
                            ],
                        }
                    ).set_index("구분")
                    st.bar_chart(comp_no3, height=230, color="#34D399")

                with c_right:
                    st.caption("총대장균군 검출률 / 예측 확률 비교 (%)")
                    comp_col = pd.DataFrame(
                        {
                            "구분": ["대전 지점 평균", f"{selected_site} 과거 검출률", "현재 예측 확률"],
                            "비율 (%)": [
                                round(avg_col_all, 1),
                                round(site_coliform_rate * 100.0, 1),
                                round(col_pct, 1),
                            ],
                        }
                    ).set_index("구분")
                    st.bar_chart(comp_col, height=230, color="#60A5FA")

                with st.expander("전체 약수터 과거 통계 표 보기"):
                    view_df = site_stats_df.copy()
                    view_df["Site_Mean_NO3"] = view_df["Site_Mean_NO3"].round(2)
                    view_df["Site_Coliform_Rate (%)"] = (view_df["Site_Coliform_Rate"] * 100).round(1)
                    cols_show = ["Site", "Site_Mean_NO3", "Site_Coliform_Rate (%)"]
                    if "Total_Count" in view_df.columns and view_df["Total_Count"].notna().any():
                        cols_show.append("Total_Count")
                    if (
                        "Coliform_Detect_Count" in view_df.columns
                        and view_df["Coliform_Detect_Count"].notna().any()
                    ):
                        cols_show.append("Coliform_Detect_Count")
                    st.dataframe(view_df[cols_show], use_container_width=True, hide_index=True)
            else:
                st.info("site_stats.csv 파일을 연결하면 대전 전체 약수터 평균과 비교 그래프를 볼 수 있습니다.")

        with tab_info:
            st.markdown("**연결 상태:** " + " | ".join(file_messages))
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                st.markdown("**NO₃-N 모델 입력 순서**")
                st.json({k: feature_payload[k] for k in no3_feats})
            with col_f2:
                st.markdown("**총대장균군 모델 입력 순서**")
                st.json({k: feature_payload[k] for k in col_feats})

    except Exception as exc:
        st.error(f"예측 실행 중 오류가 발생했습니다: {exc}")
else:
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-label">준비 중</div>
            <p style="margin:0; line-height:1.6;">
                <code>XGB_NO3_N_model.json</code>과 <code>XGB_Coliform_model.json</code> 두 파일이 모두 연결되면
                여기에 <b>3단계 신호등 음용 판정 카드</b>와 <b>NO₃-N · 총대장균군 상세 예측 결과</b>가 바로 표시됩니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 12. 하단 유의사항 안내
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer-box">
        <b>안내 및 한계점:</b> 본 서비스는 대전광역시 과거 수질검사 이력과 기상·토양수분 시차(Lag) 변수를 학습한
        머신러닝 기반 <b>사전 모니터링·주의 안내 도구</b>이며, <b>공식 먹는물 수질검사를 대체하지 않습니다.</b>
        일반세균, 분원성대장균군 단독 부적합 사례나 등산객·야생동물·취수시설 정비·소독 여부 같은 현장 변수는 모델에 반영되지 않으므로,
        실제 음용 전 반드시 현장 수질검사 게시판을 확인하시기 바랍니다.
    </div>
    """,
    unsafe_allow_html=True,
)
