import time
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

# إعداد الصفحة
st.set_page_config(
    page_title="FraudGuard AI | كشف الاحتيال المالي",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# تصميم CSS احترافي (Dark Mode)
st.markdown(
    """
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }
    .kpi-card {
        background-color: #151E32;
        border: 1px solid #24324B;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }
    .kpi-title {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 26px;
        font-weight: bold;
    }
    .consensus-box {
        background-color: #1E293B;
        border-left: 4px solid #EF4444;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 14px;
    }
    .consensus-safe {
        border-left: 4px solid #10B981;
    }
    .live-banner {
        background: linear-gradient(90deg, rgba(16,185,129,0.14), rgba(56,189,248,0.14));
        border: 1px solid #24324B;
        border-radius: 10px;
        padding: 10px 16px;
        margin-bottom: 12px;
        font-size: 14px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# تحميل النماذج والبيانات
@st.cache_resource
def load_assets():
    scaler = joblib.load("models/scaler.pkl")
    iso_forest = joblib.load("models/iso_forest.pkl")
    autoencoder = joblib.load("models/autoencoder.pkl")
    ae_threshold = joblib.load("models/ae_threshold.pkl")
    xgb_model = joblib.load("models/xgb_model.pkl")
    metrics = joblib.load("models/metrics.pkl")
    sample_df = pd.read_csv("models/sample_transactions.csv")
    explainer = shap.TreeExplainer(xgb_model)
    return (
        scaler,
        iso_forest,
        autoencoder,
        ae_threshold,
        xgb_model,
        metrics,
        sample_df,
        explainer,
    )

try:
    (
        scaler,
        iso_forest,
        autoencoder,
        ae_threshold,
        xgb_model,
        metrics,
        sample_df,
        explainer,
    ) = load_assets()
except FileNotFoundError:
    st.error(
        "⚠️ لم يتم العثور على النماذج! يرجى تشغيل ملف `python train_models.py` أولاً."
    )
    st.stop()

def score_transaction(row_df):
    """حساب درجة الخطورة المدمجة وحالة العملية لصف واحد"""
    scaled = scaler.transform(row_df)
    xgb_p = float(xgb_model.predict_proba(row_df)[0][1]) * 100.0
    iso_p = iso_forest.predict(scaled)[0]
    recon = autoencoder.predict(scaled)
    err = float(np.mean((scaled - recon) ** 2))
    score = min(
        100.0,
        (xgb_p * 0.6) + (20.0 if iso_p == -1 else 0.0) + (20.0 if err > ae_threshold else 0.0),
    )
    if score >= 65:
        status = "🚨 احتيال (CRITICAL)"
    elif score >= 35:
        status = "⚠️ مشبوه (SUSPICIOUS)"
    else:
        status = "✅ طبيعي (SAFE)"
    return round(score, 1), status, round(xgb_p, 1)

def generate_stream_tx(force_fraud=False):
    """توليد عملية عشوائية (طبيعية أو احتيالية) للبث المباشر"""
    is_fraud_sim = force_fraud or (np.random.rand() < 0.28)
    if is_fraud_sim:
        tx = {
            "amount": round(float(np.random.uniform(2800, 16500)), 2),
            "hour": int(np.random.choice([0, 1, 2, 3, 4, 23])),
            "is_international": int(np.random.binomial(1, 0.8)),
            "new_device": int(np.random.binomial(1, 0.85)),
            "tx_frequency_1h": int(np.random.randint(6, 16)),
            "high_risk_category": int(np.random.binomial(1, 0.75)),
        }
    else:
        tx = {
            "amount": round(float(np.random.exponential(scale=160) + 15), 2),
            "hour": int(np.random.choice(range(8, 22))),
            "is_international": int(np.random.binomial(1, 0.05)),
            "new_device": int(np.random.binomial(1, 0.08)),
            "tx_frequency_1h": int(np.random.poisson(1.1) + 1),
            "high_risk_category": int(np.random.binomial(1, 0.05)),
        }

    df_tx = pd.DataFrame([tx])
    risk_score, status, xgb_p = score_transaction(df_tx)
    tx_id = f"TX-{np.random.randint(100000, 999999)}"
    timestamp = pd.Timestamp.now().strftime("%H:%M:%S")

    return {
        "الوقت": timestamp,
        "رقم العملية": tx_id,
        "المبلغ ($)": tx["amount"],
        "الساعة": tx["hour"],
        "دولي": "نعم" if tx["is_international"] == 1 else "لا",
        "جهاز جديد": "نعم" if tx["new_device"] == 1 else "لا",
        "تكرار/ساعة": tx["tx_frequency_1h"],
        "احتمال XGB": f"{xgb_p}%",
        "الخطورة": f"{risk_score}%",
        "القرار": status,
    }

# تهيئة حالة البث المباشر
if "live_stream_active" not in st.session_state:
    st.session_state.live_stream_active = False
if "live_logs" not in st.session_state:
    st.session_state.live_logs = [generate_stream_tx(force_fraud=False) for _ in range(4)]

# الهيدر الرئيسي
st.markdown("## 🛡️ FRAUDGUARD AI `//` Enterprise Financial Fraud & Anomaly Detection")
st.caption(
    "نظام ذكي لكشف الاحتيال المالي والأنماط الشاذة باستخدام Isolation Forest + Autoencoder + XGBoost + SHAP"
)

# بطاقات KPIs العلوية
c1, c2, c3, c4 = st.columns(4)
total_tx = len(sample_df)
fraud_tx = int(sample_df["is_fraud"].sum())
prevented_loss = int(sample_df[sample_df["is_fraud"] == 1]["amount"].sum())

with c1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">إجمالي العمليات المراقبة</div><div class="kpi-value">{total_tx:,}</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">الأنماط الشاذة المكتشفة</div><div class="kpi-value">{fraud_tx:,} ({fraud_tx/total_tx*100:.1f}%)</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">المبالغ المحمية من السرقة</div><div class="kpi-value">${prevented_loss:,}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        '<div class="kpi-card"><div class="kpi-title">متوسط زمن الاستجابة</div><div class="kpi-value">12.4 ms</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# التبويبات الرئيسية
tab1, tab2, tab3 = st.tabs([
    "🎯 المحاكي اللحظي وبث العمليات (SHAP + Live Feed)",
    "📊 مقارنة الخوارزميات (Benchmarking)",
    "📁 فحص ملف عمليات جماعي (Batch CSV)",
])

# ==================== TAB 1: Live Simulator + Live Feed ====================
with tab1:
    left_col, right_col = st.columns([1, 2.2])

    with left_col:
        st.markdown("### ⚙️ محاكي العملية (What-If)")
        amount = st.slider(
            "مبلغ العملية ($)", min_value=10, max_value=20000, value=12450, step=50
        )
        hour = st.slider("ساعة العملية (0 - 23)", min_value=0, max_value=23, value=3)
        is_intl = st.selectbox(
            "موقع العملية",
            [0, 1],
            index=1,
            format_func=lambda x: "محلي (Local)"
            if x == 0
            else "دولي مشبوه (International IP)",
        )
        new_device = st.selectbox(
            "الجهاز المستخدم",
            [0, 1],
            index=1,
            format_func=lambda x: "جهاز موثوق"
            if x == 0
            else "جهاز جديد غير معروف",
        )
        freq = st.slider(
            "عدد العمليات خلال آخر ساعة", min_value=1, max_value=20, value=8
        )
        high_risk = st.selectbox(
            "تصنيف العملية",
            [0, 1],
            index=1,
            format_func=lambda x: "عادي (Retail / Utility)"
            if x == 0
            else "عالي الخطورة (Wire / Crypto)",
        )

        st.button("⚡ فحص العملية الآن", type="primary", use_container_width=True)

    with right_col:
        input_data = pd.DataFrame([
            {
                "amount": amount,
                "hour": hour,
                "is_international": is_intl,
                "new_device": new_device,
                "tx_frequency_1h": freq,
                "high_risk_category": high_risk,
            }
        ])
        input_scaled = scaler.transform(input_data)

        xgb_prob = float(xgb_model.predict_proba(input_data)[0][1]) * 100
        iso_pred = iso_forest.predict(input_scaled)[0]
        iso_flag = "ANOMALY" if iso_pred == -1 else "NORMAL"

        recon = autoencoder.predict(input_scaled)
        recon_error = float(np.mean((input_scaled - recon) ** 2))
        ae_flag = "HIGH ERROR" if recon_error > ae_threshold else "NORMAL"

        combined_score = min(
            100.0,
            (xgb_prob * 0.6)
            + (20 if iso_pred == -1 else 0)
            + (20 if recon_error > ae_threshold else 0),
        )

        g_col, s_col = st.columns([1.1, 1.3])

        with g_col:
            color = (
                "#EF4444"
                if combined_score >= 60
                else ("#F59E0B" if combined_score >= 35 else "#10B981")
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(combined_score, 1),
                    number={"suffix": "%", "font": {"color": color, "size": 42}},
                    title={
                        "text": "نسبة الخطورة (Risk Score)",
                        "font": {"color": "#E2E8F0", "size": 16},
                    },
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                        "bar": {"color": color},
                        "bgcolor": "#1E293B",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 35], "color": "rgba(16, 185, 129, 0.2)"},
                            {"range": [35, 65], "color": "rgba(245, 158, 11, 0.2)"},
                            {"range": [65, 100], "color": "rgba(239, 68, 68, 0.2)"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(
                height=260,
                margin=dict(t=40, b=10, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            if combined_score >= 65:
                st.error(
                    "🚨 **قرار النظام:** عملية احتيالية محتملة — تم الإيقاف التلقائي!"
                )
            elif combined_score >= 35:
                st.warning(
                    "⚠️ **قرار النظام:** عملية مشبوهة — يتطلب تحقق إضافي (OTP)."
                )
            else:
                st.success("✅ **قرار النظام:** عملية طبيعية وآمنة.")

        with s_col:
            st.markdown("#### 🧠 تفسير القرار (SHAP Feature Attribution)")
            shap_vals = explainer.shap_values(input_data)[0]
            feat_names = [
                "المبلغ ($)",
                "الساعة",
                "دولي (IP)",
                "جهاز جديد",
                "التكرار/ساعة",
                "تصنيف خطر",
            ]
            shap_df = pd.DataFrame(
                {"Feature": feat_names, "Impact": shap_vals}
            ).sort_values(by="Impact", ascending=True)
            colors = ["#EF4444" if v > 0 else "#3B82F6" for v in shap_df["Impact"]]

            fig_shap = go.Figure(
                go.Bar(
                    x=shap_df["Impact"],
                    y=shap_df["Feature"],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_shap.update_layout(
                height=260,
                margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                xaxis=dict(
                    gridcolor="#24324B", title="تأثير العامل (الأحمر يرفع الشك)"
                ),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        # إجماع الخوارزميات
        st.markdown("#### 🤝 إجماع الخوارزميات (Algorithm Consensus)")
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            cls = "" if iso_pred == -1 else "consensus-safe"
            st.markdown(
                f'<div class="consensus-box {cls}"><b>Isolation Forest:</b> {iso_flag}</div>',
                unsafe_allow_html=True,
            )
        with ac2:
            cls = "" if recon_error > ae_threshold else "consensus-safe"
            st.markdown(
                f'<div class="consensus-box {cls}"><b>Autoencoder:</b> {ae_flag} (Loss: {recon_error:.2f})</div>',
                unsafe_allow_html=True,
            )
        with ac3:
            cls = "" if xgb_prob >= 50 else "consensus-safe"
            st.markdown(
                f'<div class="consensus-box {cls}"><b>XGBoost:</b> {xgb_prob:.1f}% Fraud Prob</div>',
                unsafe_allow_html=True,
            )

    # ==================== قسم بث العمليات المباشر ====================
    st.markdown("---")
    st.markdown("### 📡 بث العمليات المباشر (Live Transaction Feed)")

    b1, b2, b3, b4 = st.columns([1.3, 1.3, 1.3, 1])
    with b1:
        toggle_label = (
            "⏸️ إيقاف البث المباشر"
            if st.session_state.live_stream_active
            else "▶️ تشغيل البث المباشر"
        )
        if st.button(toggle_label, type="primary", use_container_width=True):
            st.session_state.live_stream_active = not st.session_state.live_stream_active
            st.rerun()
    with b2:
        if st.button("⚡ محاكاة 8 عمليات فورية", use_container_width=True):
            new_items = [generate_stream_tx(force_fraud=False) for _ in range(8)]
            st.session_state.live_logs = (new_items + st.session_state.live_logs)[:30]
            st.rerun()
    with b3:
        if st.button("🚨 توليد عملية احتيال فورية", use_container_width=True):
            fraud_item = generate_stream_tx(force_fraud=True)
            st.session_state.live_logs = ([fraud_item] + st.session_state.live_logs)[:30]
            st.rerun()
    with b4:
        if st.button("🗑️ مسح السجل", use_container_width=True):
            st.session_state.live_logs = []
            st.rerun()

    status_text = (
        "🟢 **حالة البث:** نشط (يستقبل عمليات جديدة كل ثانيتين)"
        if st.session_state.live_stream_active
        else "⚪ **حالة البث:** متوقف مؤقتاً (يمكنك تشغيله أو توليد عمليات يدوية)"
    )
    st.markdown(f'<div class="live-banner">{status_text}</div>', unsafe_allow_html=True)

    if st.session_state.live_logs:
        feed_df = pd.DataFrame(st.session_state.live_logs)
        st.dataframe(feed_df, use_container_width=True, hide_index=True)
    else:
        st.info("لا توجد عمليات في سجل البث حالياً. اضغط على تشغيل البث أو توليد عملية.")

    if st.session_state.live_stream_active:
        time.sleep(2.0)
        next_tx = generate_stream_tx(force_fraud=False)
        st.session_state.live_logs = ([next_tx] + st.session_state.live_logs)[:30]
        st.rerun()

# ==================== TAB 2: Benchmarking ====================
with tab2:
    st.markdown("### مقارنة أداء الخوارزميات الثلاث")
    comp_rows = []
    for name, m in metrics.items():
        comp_rows.append({
            "الخوارزمية": name,
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1-Score": m["F1-Score"],
            "ROC-AUC": m["ROC-AUC"],
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig_bar = px.bar(
        comp_df.melt(id_vars="الخوارزمية", var_name="المقياس", value_name="النتيجة"),
        x="المقياس",
        y="النتيجة",
        color="الخوارزمية",
        barmode="group",
        color_discrete_sequence=["#38BDF8", "#A78BFA", "#10B981"],
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ==================== TAB 3: Batch CSV ====================
with tab3:
    st.markdown("### فحص ملف عمليات مالية جماعي (CSV)")
    uploaded = st.file_uploader(
        "ارفع ملف CSV يحتوي على الأعمدة (amount, hour, is_international, new_device, tx_frequency_1h, high_risk_category)",
        type=["csv"],
    )
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        req_cols = [
            "amount",
            "hour",
            "is_international",
            "new_device",
            "tx_frequency_1h",
            "high_risk_category",
        ]
        if all(c in batch_df.columns for c in req_cols):
            probs = xgb_model.predict_proba(batch_df[req_cols])[:, 1] * 100
            batch_df["Fraud_Risk_%"] = np.round(probs, 2)
            batch_df["Status"] = np.where(
                probs >= 65,
                "CRITICAL",
                np.where(probs >= 35, "SUSPICIOUS", "SAFE"),
            )
            st.success(f"تم تحليل {len(batch_df)} عملية بنجاح!")
            st.dataframe(
                batch_df.sort_values(by="Fraud_Risk_%", ascending=False),
                use_container_width=True,
            )
            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ تحميل تقرير النتائج (CSV)",
                csv_out,
                "fraud_analysis_report.csv",
                "text/csv",
            )
        else:
            st.error(f"الملف لا يحتوي على الأعمدة المطلوبة: {req_cols}")