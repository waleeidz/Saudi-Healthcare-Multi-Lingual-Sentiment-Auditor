import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Premium Medical Dashboard",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)


DATA_FILE = "final_hospital_analysis.csv"
SENTIMENT_ORDER = ["إيجابي", "محايد", "سلبي"]
SENTIMENT_COLORS = {
    "إيجابي": "#3da5ff",
    "محايد": "#7cc6ff",
    "سلبي": "#0f4c81",
}
MEDICAL_TOPIC_PATTERNS = {
    "انتظار": ["انتظار", "انتظر", "تاخير", "تأخير", "ازدحام", "زحمه"],
    "مواعيد": ["مواعيد", "موعد", "حجز", "تاجيل", "تأجيل"],
    "مواقف": ["مواقف", "موقف", "باركنج", "مواقف السيارات"],
    "استقبال": ["استقبال", "الاستقبال", "ريسبشن", "موظفي الاستقبال"],
    "دكتور": ["دكتور", "طبيب", "دكاتره", "دكتورات", "استشاري"],
    "سعر": ["سعر", "اسعار", "أسعار", "تكلفه", "تكلفة", "رسوم"],
    "نظافة": ["نظافه", "نظافة", "نظيف", "تعقيم", "مرتب"],
    "تمريض": ["تمريض", "ممرض", "ممرضه", "ممرضات", "التمريض"],
    "خدمة": ["خدمه", "خدمة", "تعامل", "التعامل", "الخدمه", "الخدمة"],
    "سرعة": ["سرعه", "سرعة", "سريع", "بسرعه", "بسرعة"],
    "رعاية": ["رعايه", "رعاية", "عنايه", "عناية", "اهتمام"],
    "تشخيص": ["تشخيص", "التشخيص", "فحص", "تحاليل"],
}
TOPIC_TRANSLATIONS = {
    "انتظار": "Waiting",
    "مواعيد": "Appointments",
    "مواقف": "Parking",
    "استقبال": "Reception",
    "دكتور": "Doctors",
    "سعر": "Pricing",
    "نظافة": "Cleanliness",
    "تمريض": "Nursing",
    "خدمة": "Service",
    "سرعة": "Speed",
    "رعاية": "Care",
    "تشخيص": "Diagnosis",
}

INSURANCE_KEYWORDS = [
    "تأمين", "ببا", "التعاونية", "موافقة", "رفض", "تغطية",
    "insurance", "bupa", "approval", "claim", "covered",
]
METRIC_KEYWORDS = {
    "efficiency": ["سرعة", "انتظار", "موعد", "مواعيد", "سريع", "تأخير"],
    "staff": ["تمريض", "استقبال", "موظف", "دكتور", "طبيب", "تعامل"],
    "facility": ["نظافة", "مواقف", "تعقيم", "غرف", "مبنى", "facility"],
    "cost": ["سعر", "أسعار", "تكلفة", "رسوم", "تأمين", "insurance"],
}

TRANSLATIONS = {
    "en": {
        "language_selector": "Language",
        "theme_toggle": "Dark Mode",
        "sidebar_filters": "Dashboard Controls",
        "view_mode": "View Mode",
        "single_view": "Single Hospital",
        "compare_view": "Compare Hospitals",
        "select_hospital": "Select Hospital",
        "select_hospitals": "Select Hospitals to Compare",
        "all_hospitals": "All Hospitals",
        "date_order": "Date Order",
        "newest": "Newest",
        "oldest": "Oldest",
        "stars_filter": "Filter by Stars",
        "app_title": "Premium Medical Sentiment Dashboard",
        "app_subtitle": "3D-style analytics for Arabic hospital reviews in Saudi Arabia",
        "header_badge": "Medical Intelligence Suite",
        "logo_title": "Medical Hub",
        "logo_caption": "3D Logo Placeholder",
        "character_title": "Care Assistant",
        "character_caption": "3D Character Placeholder",
        "overview": "Overview",
        "comparison_view_title": "Comparison View",
        "fair_compare_caption": "Fair comparison mode is active: each selected hospital uses {count} reviews.",
        "kpi_total_reviews": "Total Reviews",
        "kpi_overall_sentiment": "Overall Sentiment",
        "kpi_top_score": "Top Score",
        "top_score_caption": "Highest confidence score",
        "complaints": "Top Complaint Topics",
        "highlights": "Positive Highlights",
        "distribution": "Sentiment Distribution",
        "distribution_compare": "Normalized Sentiment Comparison",
        "summary": "Pros and Cons Summary",
        "reviews": "Reviews Table",
        "review_text": "Review Text",
        "hospital": "Hospital",
        "sentiment": "Sentiment",
        "stars": "Stars",
        "date": "Date",
        "score": "Confidence Score",
        "positive_rate": "Positive Rate (%)",
        "top_pros": "Top Pros",
        "top_cons": "Top Cons",
        "no_topics": "No strong medical topics detected",
        "missing_file": "final_hospital_analysis.csv was not found. Run the analysis pipeline first.",
        "missing_columns": "Missing required columns in CSV: {columns}",
        "missing_text": "No review text column was detected in the CSV.",
        "no_hospital_column": "No hospital column was detected. Showing the full medical overview.",
        "pick_hospital": "Select at least one hospital to compare.",
        "positive": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
        "insurance_section_title": "🛡️ Insurance Analysis",
        "insurance_badge": "Special Insight",
        "insurance_reviews_count": "Insurance-Related Reviews",
        "insurance_sentiment_score": "Insurance Sentiment Score",
        "insurance_score_caption": "Scale: −1.0 (all negative) → +1.0 (all positive)",
        "insurance_compare_title": "Insurance Sentiment by Hospital",
        "insurance_feedback_title": "Insurance-Related Feedback",
        "insurance_no_reviews": "No insurance-related reviews found in the current selection.",
        "hero_title_pro": "AI Medical Auditor",
        "live_analysis": "Live Analysis",
        "top_insights": "Top Insights",
        "top_insights_caption": "Latest AI medical audit summary",
        "best_performer_caption": "Best performer in the latest positive-review cycle",
        "battle_mode_title": "Hospital Battle Mode",
        "battle_mode_caption": "A side-by-side cockpit for premium hospital comparison.",
        "strength_badge": "Best for",
        "recommended_by": "Recommended by {value}%",
        "quick_response": "Quick Response",
        "efficiency": "Efficiency",
        "staff": "Staff",
        "facility": "Facility",
        "cost": "Cost",
        "comparison_trends": "Comparison Trends",
        "comparison_trends_caption": "Positive momentum across the latest timeline",
        "timeline_unavailable": "Timeline chart needs dated reviews.",
        "satisfaction_level": "Satisfaction Level",
        "trend_signal": "Sentiment Trend",
        "trend_positive": "Upward confidence",
        "trend_neutral": "Stable perception",
        "trend_negative": "Needs attention",
        "best_for_insurance": "Insurance",
        "highly_recommended": "Highly Recommended",
        "great_care": "Care Quality",
    },
    "ar": {
        "language_selector": "اللغة",
        "theme_toggle": "الوضع الداكن",
        "sidebar_filters": "عناصر التحكم",
        "view_mode": "نمط العرض",
        "single_view": "مستشفى واحد",
        "compare_view": "مقارنة المستشفيات",
        "select_hospital": "اختر المستشفى",
        "select_hospitals": "اختر المستشفيات للمقارنة",
        "all_hospitals": "كل المستشفيات",
        "date_order": "ترتيب التاريخ",
        "newest": "الأحدث",
        "oldest": "الأقدم",
        "stars_filter": "التصفية حسب النجوم",
        "app_title": "لوحة المشاعر الطبية المتميزة",
        "app_subtitle": "لوحة ثلاثية الأبعاد لتحليل مراجعات المستشفيات العربية في السعودية",
        "header_badge": "منصة الذكاء الطبي",
        "logo_title": "الشعار الطبي",
        "logo_caption": "عنصر شعار ثلاثي الأبعاد",
        "character_title": "المساعد الطبي",
        "character_caption": "عنصر شخصية ثلاثية الأبعاد",
        "overview": "نظرة عامة",
        "comparison_view_title": "عرض المقارنة",
        "fair_compare_caption": "تم تفعيل المقارنة العادلة: كل مستشفى يستخدم {count} مراجعة.",
        "kpi_total_reviews": "إجمالي المراجعات",
        "kpi_overall_sentiment": "المشاعر العامة",
        "kpi_top_score": "أعلى درجة",
        "top_score_caption": "أعلى درجة ثقة",
        "complaints": "أكثر موضوعات الشكاوى",
        "highlights": "أبرز النقاط الإيجابية",
        "distribution": "توزيع المشاعر",
        "distribution_compare": "مقارنة المشاعر المعيارية",
        "summary": "ملخص الإيجابيات والسلبيات",
        "reviews": "جدول المراجعات",
        "review_text": "نص المراجعة",
        "hospital": "المستشفى",
        "sentiment": "المشاعر",
        "stars": "النجوم",
        "date": "التاريخ",
        "score": "درجة الثقة",
        "positive_rate": "نسبة الإيجابية (%)",
        "top_pros": "أبرز الإيجابيات",
        "top_cons": "أبرز السلبيات",
        "no_topics": "لا توجد موضوعات طبية واضحة",
        "missing_file": "ملف final_hospital_analysis.csv غير موجود. شغّل خط الأنابيب أولاً.",
        "missing_columns": "الأعمدة المطلوبة مفقودة في الملف: {columns}",
        "missing_text": "لم يتم العثور على عمود نص للمراجعات في الملف.",
        "no_hospital_column": "لم يتم العثور على عمود للمستشفى. سيتم عرض النظرة العامة الكاملة.",
        "pick_hospital": "اختر مستشفى واحداً على الأقل للمقارنة.",
        "positive": "إيجابي",
        "negative": "سلبي",
        "neutral": "محايد",
        "insurance_section_title": "🛡️ تحليل التأمين",
        "insurance_badge": "رؤية متخصصة",
        "insurance_reviews_count": "المراجعات المتعلقة بالتأمين",
        "insurance_sentiment_score": "درجة مشاعر التأمين",
        "insurance_score_caption": "المقياس: −1.0 (سلبي كلياً) ← +1.0 (إيجابي كلياً)",
        "insurance_compare_title": "مشاعر التأمين حسب المستشفى",
        "insurance_feedback_title": "ملاحظات التأمين",
        "insurance_no_reviews": "لا توجد مراجعات متعلقة بالتأمين في التحديد الحالي.",
        "hero_title_pro": "مدقق طبي ذكي",
        "live_analysis": "تحليل مباشر",
        "top_insights": "أهم الرؤى",
        "top_insights_caption": "ملخص فوري من المدقق الطبي الذكي",
        "best_performer_caption": "أفضل أداء ضمن أحدث دورة للمراجعات الإيجابية",
        "battle_mode_title": "وضع المواجهة بين المستشفيات",
        "battle_mode_caption": "واجهة مقارنة احترافية بين المستشفيات جنباً إلى جنب.",
        "strength_badge": "الأفضل في",
        "recommended_by": "موصى به بنسبة {value}%",
        "quick_response": "الاستجابة السريعة",
        "efficiency": "الكفاءة",
        "staff": "الطاقم",
        "facility": "المرافق",
        "cost": "التكلفة",
        "comparison_trends": "اتجاهات المقارنة",
        "comparison_trends_caption": "زخم المشاعر الإيجابية عبر آخر فترة زمنية",
        "timeline_unavailable": "يحتاج مخطط الاتجاهات إلى مراجعات تحتوي على تاريخ.",
        "satisfaction_level": "مستوى الرضا",
        "trend_signal": "اتجاه المشاعر",
        "trend_positive": "اتجاه صاعد",
        "trend_neutral": "انطباع مستقر",
        "trend_negative": "يحتاج إلى متابعة",
        "best_for_insurance": "التأمين",
        "highly_recommended": "موصى به جداً",
        "great_care": "جودة الرعاية",
    },
}


@st.cache_data
def load_data(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def detect_hospital_column(df: pd.DataFrame) -> str | None:
    for column in ["hospital", "hospital_name", "hospitalName", "title"]:
        if column in df.columns:
            return column
    return None


def detect_text_column(df: pd.DataFrame) -> str | None:
    for column in ["text", "cleaned_text", "review", "reviews", "comment", "content"]:
        if column in df.columns:
            return column
    return None


def detect_date_column(df: pd.DataFrame) -> str | None:
    for column in ["publishedAtDate", "date", "createdAt"]:
        if column in df.columns:
            return column
    return None


def normalize_sentiment_label(value: str) -> str:
    if pd.isna(value):
        return "محايد"

    text = str(value).strip().lower()
    if "ايجابي" in text or "إيجابي" in text or "positive" in text:
        return "إيجابي"
    if "سلبي" in text or "negative" in text:
        return "سلبي"
    if "محايد" in text or "neutral" in text:
        return "محايد"
    return "محايد"


def display_sentiment(label: str, language: str) -> str:
    canonical = normalize_sentiment_label(label)
    if language == "ar":
        return canonical
    if canonical == "إيجابي":
        return TRANSLATIONS[language]["positive"]
    if canonical == "سلبي":
        return TRANSLATIONS[language]["negative"]
    return TRANSLATIONS[language]["neutral"]


def normalize_topic_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]", "", text)
    text = re.sub(r"[إأآ]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[^\u0621-\u064Aa-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def apply_filters(df: pd.DataFrame, stars_filter: list[int], date_order: str, newest_label: str, date_col: str | None) -> pd.DataFrame:
    filtered = df.copy()
    if stars_filter and "stars" in filtered.columns:
        star_series = pd.to_numeric(filtered["stars"], errors="coerce")
        filtered = filtered[star_series.isin(stars_filter)]
    if date_col:
        filtered[date_col] = pd.to_datetime(filtered[date_col], errors="coerce")
        filtered = filtered.sort_values(date_col, ascending=(date_order != newest_label), na_position="last")
    return filtered


def balance_hospital_samples(df: pd.DataFrame, hospital_col: str) -> tuple[pd.DataFrame, int]:
    counts = df[hospital_col].astype(str).value_counts()
    if counts.empty:
        return df.copy(), 0

    target_count = int(counts.min())
    balanced = (
        df.groupby(hospital_col, group_keys=False)
        .apply(lambda group: group.sample(n=target_count, random_state=42).sort_index())
        .reset_index(drop=True)
    )
    return balanced, target_count


def compute_kpis(df: pd.DataFrame, language: str) -> tuple[int, str, float]:
    total_reviews = len(df)
    if total_reviews == 0:
        return 0, display_sentiment("محايد", language), 0.0

    normalized = df["sentiment_label"].apply(normalize_sentiment_label)
    dominant = normalized.value_counts().idxmax()
    top_score = float(pd.to_numeric(df.get("sentiment_score", pd.Series([0.0] * total_reviews)), errors="coerce").fillna(0).max())
    return total_reviews, display_sentiment(dominant, language), top_score


def sentiment_percentages(df: pd.DataFrame, language: str) -> pd.DataFrame:
    chart_df = df.copy()
    chart_df["sentiment_key"] = chart_df["sentiment_label"].apply(normalize_sentiment_label)
    dist = (
        chart_df["sentiment_key"]
        .value_counts()
        .reindex(SENTIMENT_ORDER, fill_value=0)
        .rename_axis("sentiment_key")
        .reset_index(name="count")
    )
    total = float(dist["count"].sum())
    dist["percentage"] = 0.0 if total == 0 else (dist["count"] / total) * 100
    dist["sentiment_label"] = dist["sentiment_key"].apply(lambda value: display_sentiment(value, language))
    return dist


def sentiment_percentages_by_hospital(df: pd.DataFrame, hospital_col: str, language: str) -> pd.DataFrame:
    chart_df = df.copy()
    chart_df["sentiment_key"] = chart_df["sentiment_label"].apply(normalize_sentiment_label)
    grouped = (
        chart_df.groupby([hospital_col, "sentiment_key"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    totals = grouped.groupby(hospital_col)["count"].transform("sum")
    grouped["percentage"] = (grouped["count"] / totals) * 100
    grouped["sentiment_label"] = grouped["sentiment_key"].apply(lambda value: display_sentiment(value, language))
    return grouped


def extract_medical_topics(df: pd.DataFrame, text_col: str, target_sentiment: str, language: str, top_n: int = 5) -> list[str]:
    subset = df[df["sentiment_label"].apply(normalize_sentiment_label) == target_sentiment]
    if subset.empty:
        return []

    normalized_patterns = {
        topic: [normalize_topic_text(variant) for variant in variants]
        for topic, variants in MEDICAL_TOPIC_PATTERNS.items()
    }
    counts = Counter()
    for text in subset[text_col].fillna("").astype(str):
        cleaned = normalize_topic_text(text)
        for topic, variants in normalized_patterns.items():
            if any(variant in cleaned for variant in variants):
                counts[topic] += 1

    top_topics = [topic for topic, count in counts.most_common(top_n) if count > 0]
    if language == "ar":
        return top_topics
    return [TOPIC_TRANSLATIONS.get(topic, topic) for topic in top_topics]


def build_comparison_summary(df: pd.DataFrame, hospital_col: str, text_col: str, language: str, labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for hospital_name, hospital_df in df.groupby(hospital_col):
        normalized = hospital_df["sentiment_label"].apply(normalize_sentiment_label)
        positive_rate = float((normalized == "إيجابي").mean() * 100) if len(hospital_df) else 0.0
        top_pros = extract_medical_topics(hospital_df, text_col, "إيجابي", language)
        top_cons = extract_medical_topics(hospital_df, text_col, "سلبي", language)
        joiner = "، " if language == "ar" else ", "
        rows.append(
            {
                labels["hospital"]: hospital_name,
                labels["kpi_total_reviews"]: len(hospital_df),
                labels["positive_rate"]: round(positive_rate, 1),
                labels["top_pros"]: joiner.join(top_pros) if top_pros else labels["no_topics"],
                labels["top_cons"]: joiner.join(top_cons) if top_cons else labels["no_topics"],
            }
        )
    return pd.DataFrame(rows)


def reviews_table(df: pd.DataFrame, text_col: str, hospital_col: str | None, date_col: str | None, language: str, labels: dict[str, str]) -> pd.DataFrame:
    table = df.copy()
    table[labels["sentiment"]] = table["sentiment_label"].apply(lambda value: display_sentiment(value, language))

    columns = []
    rename_map = {text_col: labels["review_text"]}
    if hospital_col:
        columns.append(hospital_col)
        rename_map[hospital_col] = labels["hospital"]
    columns.extend([text_col, labels["sentiment"]])
    if "stars" in table.columns:
        columns.append("stars")
        rename_map["stars"] = labels["stars"]
    if date_col and date_col in table.columns:
        columns.append(date_col)
        rename_map[date_col] = labels["date"]
    if "sentiment_score" in table.columns:
        columns.append("sentiment_score")
        rename_map["sentiment_score"] = labels["score"]
    return table[columns].rename(columns=rename_map)


def render_reviews_table(df: pd.DataFrame, review_col_label: str) -> None:
    """Render a full-text reviews table as styled HTML so review text is never truncated."""
    if df.empty:
        st.info("No reviews to display.")
        return
    headers_html = "".join(f"<th>{col}</th>" for col in df.columns)
    rows_html = ""
    for _, row in df.iterrows():
        cells = ""
        for col in df.columns:
            val = str(row[col]) if pd.notna(row[col]) else ""
            css_class = "rv-text" if col == review_col_label else "rv-meta"
            cells += f'<td class="{css_class}">{val}</td>'
        rows_html += f"<tr>{cells}</tr>"
    st.markdown(
        f"""
        <div class="reviews-table-wrapper">
            <table class="reviews-table">
                <thead><tr>{headers_html}</tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def theme_palette(mode: str) -> dict[str, str]:
    if mode == "dark":
        return {
            "bg": "#07111c",
            "bg_soft": "#0c1d30",
            "surface": "rgba(15, 31, 50, 0.88)",
            "surface_alt": "rgba(19, 40, 64, 0.92)",
            "border": "rgba(103, 168, 255, 0.25)",
            "text": "#f3f8ff",
            "muted": "#a9bfd9",
            "accent": "#58b6ff",
            "accent_soft": "#0f4c81",
            "shadow": "0 22px 45px rgba(0, 0, 0, 0.35)",
        }
    return {
        "bg": "#eef7ff",
        "bg_soft": "#d9ecff",
        "surface": "rgba(255, 255, 255, 0.92)",
        "surface_alt": "rgba(244, 250, 255, 0.98)",
        "border": "rgba(73, 140, 220, 0.22)",
        "text": "#0e3153",
        "muted": "#607b97",
        "accent": "#2186eb",
        "accent_soft": "#8dc4ff",
        "shadow": "0 22px 45px rgba(33, 90, 160, 0.16)",
    }


def render_theme(mode: str, language: str) -> None:
    palette = theme_palette(mode)
    direction = "rtl" if language == "ar" else "ltr"
    align = "right" if language == "ar" else "left"
    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {palette['bg']};
            --bg-soft: {palette['bg_soft']};
            --surface: {palette['surface']};
            --surface-alt: {palette['surface_alt']};
            --border: {palette['border']};
            --text: {palette['text']};
            --muted: {palette['muted']};
            --accent: {palette['accent']};
            --accent-soft: {palette['accent_soft']};
            --shadow: {palette['shadow']};
        }}
        .stApp {{
            background:
                radial-gradient(circle at top right, rgba(41, 199, 255, 0.20), transparent 28%),
                radial-gradient(circle at top left, rgba(14, 165, 233, 0.14), transparent 20%),
                linear-gradient(135deg, #040811 0%, #0b1730 55%, #081220 100%);
            color: var(--text);
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(9, 28, 46, 0.96), rgba(20, 53, 84, 0.94));
            color: #f4f8fc;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}
        .dashboard-root {{
            direction: {direction};
            text-align: {align};
        }}
        .hero-card, .panel-card, .metric-card, .topic-card {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border);
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
        }}
        .hero-card {{
            border-radius: 20px;
            padding: 1.4rem 1.5rem;
            position: relative;
            overflow: hidden;
            min-height: 180px;
        }}
        .hero-card::after {{
            content: "";
            position: absolute;
            inset: auto -40px -60px auto;
            width: 180px;
            height: 180px;
            background: radial-gradient(circle, rgba(88, 182, 255, 0.30), transparent 70%);
            border-radius: 50%;
        }}
        .hero-badge {{
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background: rgba(41, 199, 255, 0.14);
            color: #72e2ff;
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
        }}
        .live-dot {{
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #35ffb8;
            margin-inline: 0.4rem;
            box-shadow: 0 0 0 0 rgba(53, 255, 184, 0.72);
            animation: pulse-live 1.8s infinite;
        }}
        @keyframes pulse-live {{
            0% {{ box-shadow: 0 0 0 0 rgba(53, 255, 184, 0.7); }}
            70% {{ box-shadow: 0 0 0 12px rgba(53, 255, 184, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(53, 255, 184, 0); }}
        }}
        .hero-title {{
            font-size: 2.2rem;
            font-weight: 800;
            color: #6fdfff;
            margin-bottom: 0.35rem;
            text-shadow: 0 0 16px rgba(111, 223, 255, 0.22);
        }}
        .hero-subtitle {{
            color: var(--muted);
            line-height: 1.6;
            max-width: 720px;
        }}
        .logo-orb, .character-orb {{
            width: 92px;
            height: 92px;
            border-radius: 28px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.25rem;
            background: linear-gradient(145deg, rgba(88, 182, 255, 0.22), rgba(16, 73, 123, 0.35));
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18), var(--shadow);
            margin-bottom: 0.9rem;
        }}
        .panel-card {{
            border-radius: 20px;
            padding: 1.15rem 1.2rem;
            height: 100%;
        }}
        .panel-title {{
            color: var(--text);
            font-weight: 700;
            margin-bottom: 0.35rem;
        }}
        .panel-caption {{
            color: var(--muted);
            font-size: 0.92rem;
        }}
        .metric-card {{
            border-radius: 20px;
            padding: 1rem 1.05rem;
            min-height: 145px;
            position: relative;
            overflow: hidden;
        }}
        .metric-card::before {{
            content: "";
            position: absolute;
            top: -36px;
            right: -24px;
            width: 110px;
            height: 110px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(88, 182, 255, 0.28), transparent 72%);
        }}
        .metric-icon {{
            font-size: 1.35rem;
            margin-bottom: 0.65rem;
        }}
        .metric-label {{
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 0.3rem;
        }}
        .metric-value {{
            color: var(--text);
            font-size: 1.8rem;
            font-weight: 800;
            margin-bottom: 0.3rem;
        }}
        .metric-caption {{
            color: var(--muted);
            font-size: 0.85rem;
        }}
        .topic-card {{
            border-radius: 20px;
            padding: 1rem 1.1rem;
            min-height: 180px;
        }}
        .topic-chip {{
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            margin: 0.2rem 0.32rem 0 0;
            border: 1px solid var(--border);
            background: rgba(88, 182, 255, 0.12);
            color: var(--text);
            font-size: 0.9rem;
        }}
        .section-title {{
            color: var(--text);
            font-size: 1.18rem;
            font-weight: 800;
            margin: 0.3rem 0 0.85rem;
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 20px;
            overflow: hidden;
            border: 1px solid var(--border);
            box-shadow: var(--shadow);
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
        }}
        .insight-banner, .battle-card, .gauge-shell {{
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            box-shadow: 0 18px 35px rgba(31, 119, 180, 0.14);
        }}
        .insight-banner {{
            padding: 1rem 1.2rem;
            margin: 1rem 0 1.2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }}
        .insight-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: #7df9ff;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
        }}
        .trend-icon {{
            width: 60px;
            height: 60px;
            border-radius: 18px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: radial-gradient(circle, rgba(41, 199, 255, 0.22), rgba(41, 199, 255, 0.05));
        }}
        .battle-card {{
            padding: 1rem 1.05rem;
            min-height: 220px;
        }}
        .battle-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
            margin-bottom: 0.9rem;
        }}
        .hospital-avatar {{
            width: 54px;
            height: 54px;
            border-radius: 18px;
            background: linear-gradient(145deg, rgba(125,249,255,0.28), rgba(33,134,235,0.18));
            border: 1px solid rgba(255,255,255,0.18);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            color: var(--text);
        }}
        .battle-score {{
            font-size: 2rem;
            font-weight: 800;
            color: var(--text);
        }}
        .strength-pill {{
            display: inline-block;
            padding: 0.34rem 0.75rem;
            border-radius: 999px;
            background: rgba(125, 249, 255, 0.12);
            border: 1px solid rgba(125, 249, 255, 0.25);
            color: #7df9ff;
            font-size: 0.82rem;
            font-weight: 700;
            margin: 0.45rem 0 0.6rem;
        }}
        .trend-pill {{
            color: var(--muted);
            font-size: 0.82rem;
        }}
        .battle-footer {{
            color: #8ee6ff;
            font-size: 0.9rem;
            font-weight: 700;
            margin-top: 0.75rem;
        }}
        .gauge-shell {{
            padding: 0.8rem;
            margin-top: 0.75rem;
        }}
        .insurance-section-header {{
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.10), rgba(139, 92, 246, 0.05));
            border: 2px solid rgba(124, 58, 237, 0.38);
            border-radius: 20px;
            padding: 1.15rem 1.3rem 1rem;
            margin: 1.4rem 0 0.7rem;
        }}
        .insurance-badge {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: rgba(124, 58, 237, 0.18);
            color: #7C3AED;
            font-size: 0.83rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }}
        .insurance-title {{
            font-size: 1.25rem;
            font-weight: 800;
            color: var(--text);
        }}
        .insurance-metric-card {{
            background: rgba(124, 58, 237, 0.07);
            border: 1px solid rgba(124, 58, 237, 0.28);
            border-radius: 20px;
            padding: 0.9rem 1rem;
            min-height: 130px;
        }}
        .reviews-table-wrapper {{
            height: 500px;
            overflow-y: scroll;
            overflow-x: auto;
            border-radius: 20px;
            border: 1px solid var(--border);
            box-shadow: var(--shadow);
            margin-bottom: 1.2rem;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            scrollbar-width: thin;
            scrollbar-color: transparent transparent;
        }}
        .reviews-table-wrapper::-webkit-scrollbar {{
            width: 6px;
        }}
        .reviews-table-wrapper::-webkit-scrollbar-track {{
            background: transparent;
        }}
        .reviews-table-wrapper::-webkit-scrollbar-thumb {{
            background: transparent;
            border-radius: 999px;
        }}
        .reviews-table-wrapper:hover {{
            scrollbar-color: #16b8ff rgba(14, 49, 83, 0.08);
        }}
        .reviews-table-wrapper:hover::-webkit-scrollbar-track {{
            background: rgba(14, 49, 83, 0.08);
        }}
        .reviews-table-wrapper:hover::-webkit-scrollbar-thumb {{
            background: linear-gradient(180deg, #29c7ff, #007bff);
            box-shadow: 0 0 12px rgba(41, 199, 255, 0.55);
        }}
        .reviews-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
        }}
        .reviews-table thead tr {{
            background: rgba(88, 182, 255, 0.13);
        }}
        .reviews-table th {{
            padding: 0.75rem 1rem;
            font-weight: 700;
            color: var(--text);
            border-bottom: 2px solid var(--border);
            white-space: nowrap;
            text-align: {align};
        }}
        .reviews-table td {{
            padding: 0.7rem 1rem;
            border-bottom: 1px solid var(--border);
            vertical-align: top;
            color: var(--text);
            text-align: {align};
        }}
        .reviews-table tbody tr:nth-child(even) {{
            background: rgba(88, 182, 255, 0.04);
        }}
        .reviews-table tbody tr:hover {{
            background: rgba(88, 182, 255, 0.09);
        }}
        .rv-text {{
            min-width: 300px;
            max-width: 580px;
            white-space: pre-wrap;
            word-break: break-word;
            line-height: 1.65;
        }}
        .rv-meta {{
            white-space: nowrap;
            color: var(--muted);
            font-size: 0.87rem;
        }}
        </style>
        <div class="dashboard-root"></div>
        """,
        unsafe_allow_html=True,
    )


def render_header(labels: dict[str, str]) -> None:
    left, middle, right = st.columns([2.2, 1, 1])
    with left:
        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-badge">{labels['hero_title_pro']} <span class="live-dot"></span> {labels['live_analysis']}</div>
                <div class="hero-title">{labels['hero_title_pro']}</div>
                <div class="hero-subtitle">{labels['top_insights_caption']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with middle:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="logo-orb">🏥</div>
                <div class="panel-title">{labels['trend_signal']}</div>
                <div class="panel-caption">AI-assisted hospital monitoring</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="character-orb">🧠</div>
                <div class="panel-title">{labels['live_analysis']}</div>
                <div class="panel-caption">Continuous sentiment auditing</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_metric_card(title: str, value: str, caption: str, icon: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(total_reviews: int, overall_sentiment: str, top_score: float, labels: dict[str, str]) -> None:
    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card(labels["kpi_total_reviews"], f"{total_reviews:,}", labels["overview"], "🩺")
    with col2:
        render_metric_card(labels["kpi_overall_sentiment"], overall_sentiment, labels["distribution"], "💙")
    with col3:
        render_metric_card(labels["kpi_top_score"], f"{top_score:.3f}", labels["top_score_caption"], "📈")


def render_topic_card(title: str, topics: list[str], labels: dict[str, str], icon: str) -> None:
    chips = "".join(f'<span class="topic-chip">{topic}</span>' for topic in topics) if topics else labels["no_topics"]
    st.markdown(
        f"""
        <div class="topic-card">
            <div class="metric-icon">{icon}</div>
            <div class="section-title">{title}</div>
            <div>{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_donut_chart(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                labels=df["sentiment_label"],
                values=df["percentage"],
                hole=0.62,
                textinfo="label+percent",
                marker=dict(colors=[SENTIMENT_COLORS[key] for key in df["sentiment_key"]], line=dict(color="rgba(255,255,255,0.1)", width=2)),
            )
        ]
    )
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render_compare_chart(df: pd.DataFrame, hospital_col: str, title: str) -> go.Figure:
    fig = px.bar(
        df,
        x="sentiment_label",
        y="percentage",
        color=hospital_col,
        barmode="group",
        text=df["percentage"].map(lambda value: f"{value:.1f}%"),
        color_discrete_sequence=["#58b6ff", "#2186eb", "#7cc6ff", "#0f4c81"],
    )
    fig.update_layout(
        title=title,
        xaxis_title="",
        yaxis_title="%",
        yaxis=dict(range=[0, 100]),
        margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def latest_positive_winner(df: pd.DataFrame, hospital_col: str | None, date_col: str | None) -> tuple[str | None, int, float]:
    if not hospital_col or not date_col or hospital_col not in df.columns or date_col not in df.columns:
        return None, 0, 0.0
    recent = df.copy()
    recent[date_col] = pd.to_datetime(recent[date_col], errors="coerce")
    recent = recent.dropna(subset=[date_col])
    recent = recent[recent["sentiment_label"].apply(normalize_sentiment_label) == "إيجابي"]
    if recent.empty:
        return None, 0, 0.0
    latest_month = recent[date_col].max().to_period("M")
    monthly = recent[recent[date_col].dt.to_period("M") == latest_month]
    summary = monthly.groupby(hospital_col).size().sort_values(ascending=False)
    if summary.empty:
        return None, 0, 0.0
    winner = str(summary.index[0])
    count = int(summary.iloc[0])
    share = float(count / len(monthly) * 100) if len(monthly) else 0.0
    return winner, count, share


def satisfaction_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 50.0
    score_map = {"إيجابي": 100.0, "محايد": 55.0, "سلبي": 15.0}
    return round(float(df["sentiment_label"].apply(normalize_sentiment_label).map(score_map).fillna(50.0).mean()), 1)


def topic_metric_score(df: pd.DataFrame, text_col: str, keywords: list[str]) -> float:
    normalized = [normalize_topic_text(keyword) for keyword in keywords]
    scoped = df[df[text_col].fillna("").astype(str).apply(lambda text: any(keyword in normalize_topic_text(text) for keyword in normalized))]
    if scoped.empty:
        scoped = df
    return satisfaction_score(scoped)


def top_strength_label(df: pd.DataFrame, text_col: str, labels: dict[str, str]) -> str:
    if len(filter_insurance_reviews(df, text_col)) >= max(2, int(len(df) * 0.15)):
        return labels["best_for_insurance"]
    positives = extract_medical_topics(df, text_col, "إيجابي", "ar")
    if "سرعة" in positives:
        return labels["quick_response"]
    if "رعاية" in positives or "تمريض" in positives:
        return labels["great_care"]
    return labels["highly_recommended"]


def trend_descriptor(df: pd.DataFrame, labels: dict[str, str]) -> tuple[str, str]:
    positive_ratio = (df["sentiment_label"].apply(normalize_sentiment_label) == "إيجابي").mean() if len(df) else 0.0
    if positive_ratio >= 0.6:
        return labels["trend_positive"], "#22c55e"
    if positive_ratio >= 0.35:
        return labels["trend_neutral"], "#f59e0b"
    return labels["trend_negative"], "#ef4444"


def build_trend_data(df: pd.DataFrame, hospital_col: str, date_col: str) -> pd.DataFrame:
    timeline = df.copy()
    timeline[date_col] = pd.to_datetime(timeline[date_col], errors="coerce")
    timeline = timeline.dropna(subset=[date_col])
    if timeline.empty:
        return pd.DataFrame()
    timeline["period"] = timeline[date_col].dt.to_period("M").dt.to_timestamp()
    timeline["positive_rate"] = (timeline["sentiment_label"].apply(normalize_sentiment_label) == "إيجابي").astype(float)
    grouped = timeline.groupby(["period", hospital_col], dropna=False)["positive_rate"].mean().reset_index()
    grouped["positive_rate"] = grouped["positive_rate"] * 100
    return grouped


def render_best_performer_banner(df: pd.DataFrame, hospital_col: str | None, date_col: str | None, labels: dict[str, str]) -> None:
    winner, count, share = latest_positive_winner(df, hospital_col, date_col)
    if winner is None:
        return
    st.markdown(
        f"""
        <div class="insight-banner">
            <div>
                <div class="insight-badge">💡 {labels['top_insights']}</div>
                <div class="hero-title" style="font-size:1.35rem; margin-top:0.25rem;">{winner}</div>
                <div class="hero-subtitle">{labels['top_insights_caption']} · {labels['best_performer_caption']} · {count} reviews · {share:.1f}%</div>
            </div>
            <div class="trend-icon">
                <svg width="34" height="34" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M7 23L13 17L18 21L28 10" stroke="#7DF9FF" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M21 10H28V17" stroke="#7DF9FF" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_gauge_chart(score: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "font": {"size": 30}},
        title={"text": title},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#29c7ff", "thickness": 0.24},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "rgba(239,68,68,0.22)"},
                {"range": [35, 70], "color": "rgba(245,158,11,0.18)"},
                {"range": [70, 100], "color": "rgba(34,197,94,0.18)"},
            ],
        },
    ))
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e7f4ff"))
    return fig


def render_metric_gauge_grid(df: pd.DataFrame, text_col: str, labels: dict[str, str]) -> None:
    row1 = st.columns(2)
    row2 = st.columns(2)
    specs = [
        (labels["efficiency"], METRIC_KEYWORDS["efficiency"]),
        (labels["staff"], METRIC_KEYWORDS["staff"]),
        (labels["facility"], METRIC_KEYWORDS["facility"]),
        (labels["cost"], METRIC_KEYWORDS["cost"]),
    ]
    for col, (title, keywords) in zip(row1 + row2, specs):
        with col:
            st.markdown('<div class="gauge-shell">', unsafe_allow_html=True)
            st.plotly_chart(render_gauge_chart(topic_metric_score(df, text_col, keywords), title), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)


def render_trends_chart(df: pd.DataFrame, hospital_col: str, date_col: str, labels: dict[str, str]) -> None:
    trend_df = build_trend_data(df, hospital_col, date_col)
    if trend_df.empty:
        st.info(labels["timeline_unavailable"])
        return
    fig = px.area(
        trend_df,
        x="period",
        y="positive_rate",
        color=hospital_col,
        line_group=hospital_col,
        markers=True,
        color_discrete_sequence=["#29c7ff", "#7df9ff", "#4ea4ff", "#1d4ed8"],
    )
    fig.update_traces(line=dict(width=2.4), opacity=0.55)
    fig.update_layout(
        title=labels["comparison_trends"],
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="",
        yaxis=dict(range=[0, 100], title="%"),
        legend_title_text="",
        font=dict(color="#e7f4ff"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_battle_card(hospital_name: str, hospital_df: pd.DataFrame, text_col: str, labels: dict[str, str], language: str) -> None:
    dominant = display_sentiment(hospital_df["sentiment_label"].apply(normalize_sentiment_label).mode().iloc[0] if not hospital_df.empty else "محايد", language)
    score = satisfaction_score(hospital_df)
    strength = top_strength_label(hospital_df, text_col, labels)
    trend_text, trend_color = trend_descriptor(hospital_df, labels)
    recommendation = (hospital_df["sentiment_label"].apply(normalize_sentiment_label) == "إيجابي").mean() * 100 if len(hospital_df) else 0.0
    initials = "".join(part[0] for part in str(hospital_name).split()[:2]).upper() or "H"
    st.markdown(
        f"""
        <div class="battle-card">
            <div class="battle-top">
                <div style="display:flex; align-items:center; gap:0.8rem;">
                    <div class="hospital-avatar">{initials}</div>
                    <div>
                        <div class="panel-title" style="margin-bottom:0;">{hospital_name}</div>
                        <div class="panel-caption">{dominant}</div>
                    </div>
                </div>
                <div class="battle-score">{score:.1f}</div>
            </div>
            <div class="strength-pill">{labels['strength_badge']}: {strength}</div>
            <div class="trend-pill"><span style="color:{trend_color};">●</span> {labels['trend_signal']}: {trend_text}</div>
            <div class="battle-footer">{labels['recommended_by'].format(value=f'{recommendation:.1f}')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gauge-shell">', unsafe_allow_html=True)
    st.plotly_chart(render_gauge_chart(score, labels["satisfaction_level"]), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def filter_insurance_reviews(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    normalized_keywords = [normalize_topic_text(kw) for kw in INSURANCE_KEYWORDS]
    mask = df[text_col].fillna("").astype(str).apply(
        lambda text: any(kw in normalize_topic_text(text) for kw in normalized_keywords)
    )
    return df[mask].copy()


def insurance_sentiment_score(ins_df: pd.DataFrame) -> float:
    if ins_df.empty:
        return 0.0
    score_map = {"إيجابي": 1.0, "محايد": 0.0, "سلبي": -1.0}
    scores = ins_df["sentiment_label"].apply(normalize_sentiment_label).map(score_map).fillna(0.0)
    return round(float(scores.mean()), 3)


def insurance_by_hospital(ins_df: pd.DataFrame, hospital_col: str, language: str) -> pd.DataFrame:
    chart_df = ins_df.copy()
    chart_df["sentiment_key"] = chart_df["sentiment_label"].apply(normalize_sentiment_label)
    grouped = (
        chart_df.groupby([hospital_col, "sentiment_key"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    totals = grouped.groupby(hospital_col)["count"].transform("sum")
    grouped["percentage"] = (grouped["count"] / totals) * 100
    grouped["sentiment_label"] = grouped["sentiment_key"].apply(lambda v: display_sentiment(v, language))
    return grouped


def render_insurance_section(
    df: pd.DataFrame,
    text_col: str,
    hospital_col: str | None,
    date_col: str | None,
    language: str,
    labels: dict[str, str],
) -> None:
    st.markdown(
        f"""
        <div class="insurance-section-header">
            <span class="insurance-badge">✦ {labels['insurance_badge']}</span>
            <div class="insurance-title">{labels['insurance_section_title']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ins_df = filter_insurance_reviews(df, text_col)

    if ins_df.empty:
        st.info(labels["insurance_no_reviews"])
        return

    ins_count = len(ins_df)
    ins_score = insurance_sentiment_score(ins_df)
    score_color = "#10B981" if ins_score >= 0.1 else ("#EF4444" if ins_score <= -0.1 else "#94A3B8")

    km1, km2 = st.columns(2)
    with km1:
        st.markdown(
            f"""
            <div class="insurance-metric-card">
                <div class="metric-icon">📋</div>
                <div class="metric-label">{labels['insurance_reviews_count']}</div>
                <div class="metric-value">{ins_count:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with km2:
        st.markdown(
            f"""
            <div class="insurance-metric-card">
                <div class="metric-icon">📊</div>
                <div class="metric-label">{labels['insurance_sentiment_score']}</div>
                <div class="metric-value" style="color:{score_color};">{ins_score:+.3f}</div>
                <div class="metric-caption">{labels['insurance_score_caption']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if hospital_col and hospital_col in ins_df.columns and ins_df[hospital_col].nunique() > 1:
        st.markdown(f"#### {labels['insurance_compare_title']}")
        hosp_df = insurance_by_hospital(ins_df, hospital_col, language)
        fig = px.bar(
            hosp_df,
            x="sentiment_label",
            y="percentage",
            color=hospital_col,
            barmode="group",
            text=hosp_df["percentage"].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=["#7C3AED", "#A78BFA", "#4C1D95", "#C4B5FD"],
        )
        fig.update_layout(
            xaxis_title="",
            yaxis_title="%",
            yaxis=dict(range=[0, 100]),
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"#### {labels['insurance_feedback_title']}")
    render_reviews_table(reviews_table(ins_df, text_col, hospital_col, date_col, language, labels), labels["review_text"])


def main() -> None:
    with st.sidebar:
        language_choice = st.selectbox("Language | اللغة", ["English", "العربية"], index=0)
        language = "ar" if language_choice == "العربية" else "en"
        labels = TRANSLATIONS[language]
        dark_mode = st.toggle(labels["theme_toggle"], value=False)
        theme_mode = "dark" if dark_mode else "light"

    render_theme(theme_mode, language)
    render_header(labels)

    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / DATA_FILE
    if not data_path.exists():
        st.error(labels["missing_file"])
        st.stop()

    df = load_data(data_path)
    text_col = detect_text_column(df)
    hospital_col = detect_hospital_column(df)
    date_col = detect_date_column(df)

    missing = [column for column in ["sentiment_label"] if column not in df.columns]
    if missing:
        st.error(labels["missing_columns"].format(columns=missing))
        st.stop()
    if text_col is None:
        st.error(labels["missing_text"])
        st.stop()

    with st.sidebar:
        st.markdown(f"### {labels['sidebar_filters']}")
        date_order = st.radio(labels["date_order"], [labels["newest"], labels["oldest"]], index=0)
        star_values = []
        if "stars" in df.columns:
            star_values = sorted(pd.to_numeric(df["stars"], errors="coerce").dropna().astype(int).unique().tolist())
        selected_stars = st.multiselect(labels["stars_filter"], star_values, default=star_values) if star_values else []

    df = apply_filters(df, selected_stars, date_order, labels["newest"], date_col)

    render_best_performer_banner(df, hospital_col, date_col, labels)

    if hospital_col:
        hospitals = sorted(df[hospital_col].dropna().astype(str).unique().tolist())
        with st.sidebar:
            view_mode = st.radio(labels["view_mode"], [labels["single_view"], labels["compare_view"]], index=0)

        if view_mode == labels["single_view"]:
            with st.sidebar:
                selected_hospital = st.selectbox(labels["select_hospital"], [labels["all_hospitals"]] + hospitals)

            selected_df = df.copy() if selected_hospital == labels["all_hospitals"] else df[df[hospital_col].astype(str) == selected_hospital].copy()

            with st.container():
                st.markdown(f"### {selected_hospital if selected_hospital != labels['all_hospitals'] else labels['overview']}")
                total_reviews, overall_sentiment, top_score = compute_kpis(selected_df, language)
                render_kpi_row(total_reviews, overall_sentiment, top_score, labels)

            topic_left, topic_right = st.columns(2)
            with topic_left:
                render_topic_card(labels["complaints"], extract_medical_topics(selected_df, text_col, "سلبي", language), labels, "⚠️")
            with topic_right:
                render_topic_card(labels["highlights"], extract_medical_topics(selected_df, text_col, "إيجابي", language), labels, "✨")

            chart_col, summary_col = st.columns([1.6, 1])
            with chart_col:
                st.markdown(f"### {labels['distribution']}")
                st.plotly_chart(render_donut_chart(sentiment_percentages(selected_df, language), labels["distribution"]), use_container_width=True)
            with summary_col:
                st.markdown(f"### {labels['summary']}")
                summary_source = selected_df.copy()
                summary_hospital_col = hospital_col or labels["hospital"]
                if summary_hospital_col not in summary_source.columns:
                    summary_source[summary_hospital_col] = selected_hospital if selected_hospital != labels["all_hospitals"] else labels["overview"]
                st.dataframe(build_comparison_summary(summary_source, summary_hospital_col, text_col, language, labels), use_container_width=True, hide_index=True)

            gauge_left, gauge_right = st.columns([1.05, 1])
            with gauge_left:
                st.markdown(f"### {labels['top_insights']}")
                render_metric_gauge_grid(selected_df, text_col, labels)
            with gauge_right:
                st.markdown(f"### {labels['satisfaction_level']}")
                st.markdown('<div class="gauge-shell">', unsafe_allow_html=True)
                st.plotly_chart(render_gauge_chart(satisfaction_score(selected_df), labels["satisfaction_level"]), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown(f"### {labels['reviews']}")
            table_hospital_col = None if selected_hospital == labels["all_hospitals"] else hospital_col
            render_reviews_table(reviews_table(selected_df, text_col, table_hospital_col, date_col, language, labels), labels["review_text"])
            render_insurance_section(selected_df, text_col, hospital_col, date_col, language, labels)
        else:
            with st.sidebar:
                selected_hospitals = st.multiselect(labels["select_hospitals"], hospitals, default=hospitals[:2])

            if not selected_hospitals:
                st.warning(labels["pick_hospital"])
                st.stop()

            compare_df = df[df[hospital_col].astype(str).isin(selected_hospitals)].copy()
            compare_df, balanced_count = balance_hospital_samples(compare_df, hospital_col)
            battle_hospitals = selected_hospitals[:2]
            battle_df = compare_df[compare_df[hospital_col].astype(str).isin(battle_hospitals)].copy()

            st.markdown(f"### {labels['comparison_view_title']}")
            st.caption(labels["fair_compare_caption"].format(count=balanced_count))
            st.markdown(f"### {labels['battle_mode_title']}")
            st.caption(labels["battle_mode_caption"])

            panel_cols = st.columns(max(2, len(battle_hospitals)))
            for idx, hospital_name in enumerate(battle_hospitals):
                hospital_df = battle_df[battle_df[hospital_col].astype(str) == hospital_name]
                with panel_cols[idx]:
                    render_battle_card(hospital_name, hospital_df, text_col, labels, language)
                    render_topic_card(labels["complaints"], extract_medical_topics(hospital_df, text_col, "سلبي", language), labels, "⚠️")
                    render_topic_card(labels["highlights"], extract_medical_topics(hospital_df, text_col, "إيجابي", language), labels, "✨")

            lower_left, lower_right = st.columns([1, 1.35])
            with lower_left:
                st.markdown(f"### {labels['top_insights']}")
                render_metric_gauge_grid(battle_df, text_col, labels)
                st.markdown(f"### {labels['summary']}")
                st.dataframe(build_comparison_summary(compare_df, hospital_col, text_col, language, labels), use_container_width=True, hide_index=True)
            with lower_right:
                st.markdown(f"### {labels['comparison_trends']}")
                st.caption(labels["comparison_trends_caption"])
                if date_col:
                    render_trends_chart(compare_df, hospital_col, date_col, labels)
                else:
                    st.info(labels["timeline_unavailable"])
                st.markdown(f"### {labels['reviews']}")
                render_reviews_table(reviews_table(compare_df, text_col, hospital_col, date_col, language, labels), labels["review_text"])

            render_insurance_section(compare_df, text_col, hospital_col, date_col, language, labels)

    else:
        st.info(labels["no_hospital_column"])
        total_reviews, overall_sentiment, top_score = compute_kpis(df, language)
        render_kpi_row(total_reviews, overall_sentiment, top_score, labels)

        topic_left, topic_right = st.columns(2)
        with topic_left:
            render_topic_card(labels["complaints"], extract_medical_topics(df, text_col, "سلبي", language), labels, "⚠️")
        with topic_right:
            render_topic_card(labels["highlights"], extract_medical_topics(df, text_col, "إيجابي", language), labels, "✨")

        st.markdown(f"### {labels['distribution']}")
        st.plotly_chart(render_donut_chart(sentiment_percentages(df, language), labels["distribution"]), use_container_width=True)

        st.markdown(f"### {labels['reviews']}")
        render_reviews_table(reviews_table(df, text_col, None, date_col, language, labels), labels["review_text"])

        render_insurance_section(df, text_col, None, date_col, language, labels)


if __name__ == "__main__":
    main()
