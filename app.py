
import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

from simulator import load_or_generate_data, APPS
from ml_engine import train_model, predict_risk
from llm_nudge import generate_nudge


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScrollLess AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL DARK THEME
# ==========================================

st.markdown("""
<style>

/* Import fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');


/* MAIN BACKGROUND */

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #142b3c 0%, transparent 40%),
        linear-gradient(135deg, #080f1c, #0c1727 55%, #091321);

    color: #e7f1f5;
    font-family: 'Inter', sans-serif;
}


/* REMOVE DEFAULT HEADER BACKGROUND */

/* Keep Streamlit toolbar above the application */
[data-testid="stHeader"] {
    background: #080f1c !important;
    position: sticky;
    top: 0;
    z-index: 999999;
    height: 3.5rem;
    border-bottom: 1px solid #29475b;
}

/* Prevent app content from going underneath toolbar */
.block-container {
    padding-top: 3rem !important;
    padding-bottom: 3rem !important;
    max-width: 1450px;
    animation: fadeIn 0.8s ease-in-out;
}

[data-testid="stToolbar"] {
    right: 1rem;
}


/* MAIN CONTENT */

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
    animation: fadeIn 0.8s ease-in-out;
}


/* HEADINGS */

h1, h2, h3, h4 {
    color: #40d6c2 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
}

h1 {
    letter-spacing: -1.5px;
}

p, label, span {
    color: #d1e0e8;
}


/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101e31 0%,
        #0a1423 100%
    );

    border-right: 1px solid #234456;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #40d6c2 !important;
}

[data-testid="stSidebar"] p {
    color: #b6cbd5;
}


/* NAVIGATION RADIO BUTTONS */

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 12px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #14253a;
    border: 1px solid #29465a;
    border-radius: 12px;
    padding: 12px 15px;
    transition: all 0.25s ease;
    cursor: pointer;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #1b394b;
    border-color: #40d6c2;
    transform: translateX(5px);
}

/* Selected navigation item */

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(
        100deg,
        #174a4b,
        #17364b
    );

    border: 1px solid #40d6c2;
    box-shadow: 0 0 15px rgba(64, 214, 194, 0.13);
}


/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #15263b,
        #101c2e
    );

    border: 1px solid #29475b;
    border-radius: 15px;
    padding: 18px;
    transition: all 0.3s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #40d6c2;
    transform: translateY(-4px);
    box-shadow: 0 8px 25px rgba(64, 214, 194, 0.10);
}

[data-testid="stMetricLabel"] {
    color: #a8c3ce !important;
}

[data-testid="stMetricValue"] {
    color: #40d6c2 !important;
    font-weight: 800;
}


/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        100deg,
        #20aa9d,
        #40d6c2
    );

    color: #071620 !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 22px;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #40d6c2,
        #83eadb
    );

    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(64, 214, 194, 0.25);
}


/* INPUTS AND SELECT BOXES */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
.stTextInput input {
    background: #132238 !important;
    border: 1px solid #345267 !important;
    border-radius: 9px !important;
    color: #e7f1f5 !important;
}

div[data-baseweb="popover"] {
    background: #132238;
}


/* SLIDERS */

.stSlider [data-testid="stThumbValue"] {
    color: #40d6c2;
}

.stSlider [data-baseweb="slider"] div {
    color: #40d6c2;
}


/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid #29475b;
    border-radius: 12px;
    overflow: hidden;
}


/* INFO / SUCCESS MESSAGES */

[data-testid="stAlert"] {
    background: #14283a;
    border: 1px solid #345267;
    border-radius: 12px;
}


/* PROGRESS BAR */

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #20aa9d,
        #83eadb
    );
}


/* DIVIDERS */

hr {
    border-color: #29475b !important;
}


/* ANIMATIONS */

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes glow {
    0%, 100% {
        text-shadow: 0 0 8px rgba(64, 214, 194, 0.15);
    }

    50% {
        text-shadow: 0 0 20px rgba(64, 214, 194, 0.55);
    }
}

.animated-title {
    animation: glow 3s ease-in-out infinite;
    color: #40d6c2;
}

.hero-box {
    background: linear-gradient(
        120deg,
        rgba(22, 48, 66, 0.95),
        rgba(15, 29, 47, 0.95)
    );

    border: 1px solid #294f60;
    border-radius: 18px;
    padding: 25px 30px;
    margin-bottom: 25px;
    animation: fadeIn 0.9s ease;
    box-shadow: 0 12px 35px rgba(0,0,0,0.2);
}

.hero-box p {
    color: #bdd2dc;
    font-size: 16px;
}


/* RESPONSIVE DESIGN */

@media screen and (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }

    .hero-box {
        padding: 18px;
    }

    h1 {
        font-size: 28px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# APP HEADER
# ==========================================


# ==========================================
# APP HEADER
# ==========================================

st.markdown(
    """
<div class="hero-box">
<h1 class="animated-title">📱 ScrollLess AI</h1>
<p>Your AI-powered digital wellbeing companion.</p>
<p>Understand your scrolling habits, detect distraction patterns, and build healthier digital habits.</p>
</div>
""",
    unsafe_allow_html=True
)



# ==========================================
# TRAIN MODEL
# ==========================================

@st.cache_resource
def get_model():

    df = load_or_generate_data()

    result = train_model(df)

    if isinstance(result, tuple):

        model_object = next(
            (
                item for item in result
                if hasattr(item, "predict_proba")
            ),
            None
        )

        if model_object is None:
            raise ValueError(
                "No trained prediction model found."
            )

        return model_object

    return result


model = get_model()


# ==========================================
# SESSION STATE
# ==========================================

if "events" not in st.session_state:
    st.session_state.events = []


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================


st.sidebar.markdown(
    """
<h2 style="color:#40d6c2;">🌊 ScrollLess AI</h2>
<p style="color:#9fb9c6;font-size:13px;">DIGITAL WELLBEING PLATFORM</p>
<hr style="border-color:#29475b;">
""",
    unsafe_allow_html=True
)


page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Live Simulator",
        "Usage Analytics"
    ]
)


st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    background:#14283a;
    padding:14px;
    border-radius:12px;
    border:1px solid #29475b;
">
    <p style="color:#40d6c2;font-weight:700;">
        ✦ Build Better Digital Habits
    </p>
    <p style="font-size:12px;color:#9fb9c6;">
        Small changes today. Better focus tomorrow.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Your Digital Wellbeing Dashboard")

    history = load_or_generate_data()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sample Usage Events",
        len(history)
    )

    col2.metric(
        "Distraction Events",
        int(history["is_distracted"].sum())
    )

    col3.metric(
        "Distraction Rate",
        f"{history['is_distracted'].mean() * 100:.1f}%"
    )

    st.info(
        "These figures are based on simulated usage data, "
        "not actual phone monitoring."
    )

    st.subheader("Sample Usage Data")

    st.dataframe(
        history.tail(10),
        use_container_width=True
    )


# ==========================================
# LIVE SIMULATOR
# ==========================================

elif page == "Live Simulator":

    st.header("🎯 Live Distraction Simulator")

    st.write(
        "Simulate an app usage event and get an AI risk prediction."
    )

    app_name = st.selectbox(
        "Which app did you open?",
        list(APPS.keys())
    )

    category = APPS[app_name]

    duration = st.slider(
        "Session duration (minutes)",
        1, 60, 15
    )

    reopens = st.slider(
        "Number of times reopened in the last 30 minutes",
        1, 15, 5
    )

    goal = st.selectbox(
        "What is your current goal?",
        [
            "Studying",
            "Working",
            "Relaxing",
            "Learning Python"
        ]
    )

    hour = datetime.now().hour

    if st.button("Analyze My Usage", type="primary"):

        probability, risk_level = predict_risk(
            model=model,
            app_name=app_name,
            category=category,
            hour=hour,
            duration_sec=duration * 60,
            reopens=reopens,
            goal=goal
        )

        st.session_state.events.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "app": app_name,
            "duration": duration,
            "reopens": reopens,
            "risk": probability,
            "level": risk_level
        })

        st.divider()

        st.subheader("Your Distraction Risk")

        col1, col2 = st.columns(2)

        col1.metric(
            "Risk Score",
            f"{probability * 100:.1f}%"
        )

        col2.metric(
            "Risk Level",
            risk_level
        )

        st.progress(probability)

        nudge = generate_nudge(
            app_name,
            duration * 60,
            reopens,
            goal,
            risk_level
        )

        st.subheader("🤖 Your Personalized Intervention")

        st.success(nudge)


# ==========================================
# USAGE ANALYTICS
# ==========================================

elif page == "Usage Analytics":

    st.header("📊 Usage Analytics")

    if not st.session_state.events:

        st.info(
            "No simulated events yet. "
            "Visit Live Simulator first."
        )

    else:

        df = pd.DataFrame(st.session_state.events)

        st.subheader("Your Simulated Usage Events")

        st.dataframe(
            df,
            use_container_width=True
        )

        chart = px.bar(
            df,
            x="app",
            y="duration",
            color="level",
            title="Session Duration by App",
            labels={
                "app": "Application",
                "duration": "Duration (minutes)"
            },
            template="plotly_dark",
            color_discrete_sequence=[
                "#40d6c2",
                "#e6a34a",
                "#3688d8"
            ]
        )

        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#d1e0e8"
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

        risk_chart = px.line(
            df,
            x="time",
            y="risk",
            markers=True,
            title="Distraction Risk Over Time",
            template="plotly_dark"
        )

        risk_chart.update_traces(
            line_color="#40d6c2",
            marker_color="#83eadb"
        )

        risk_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#d1e0e8"
        )

        st.plotly_chart(
            risk_chart,
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download My Usage Report",
            data=csv,
            file_name="scrollless_usage_report.csv",
            mime="text/csv"
        )


# ==========================================
# FOOTER
# ==========================================


st.markdown("---")

st.markdown(
    """
<div style="text-align:center;padding:15px;color:#8ba9b8;font-size:13px;">
<span style="color:#40d6c2;font-weight:700;">ScrollLess AI</span>
&nbsp; | &nbsp; Build healthier digital habits
<br>
<span style="font-size:11px;">AI-Powered Digital Wellbeing Prototype</span>
</div>
""",
    unsafe_allow_html=True
)
