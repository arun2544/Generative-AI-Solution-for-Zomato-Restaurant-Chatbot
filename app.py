import streamlit as st

from src.data_loader import load_and_preprocess_data
from src.rag_pipeline import RAGSystem
from src.vector_db import RestaurantVectorDB
from src.config import CSV_PATH, SYSTEM_PROMPT, EMBEDDING_MODEL


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Kanpur Restaurant Assistant",
    page_icon="🍴",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* =====================================================
       PAGE
    ===================================================== */

    .stApp {
        background: #FFF9F4;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 45px;
        padding-bottom: 120px;
    }


    /* =====================================================
       HIDE STREAMLIT DEFAULT ELEMENTS
    ===================================================== */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        visibility: hidden;
    }


    /* =====================================================
       TITLE
    ===================================================== */

    .title-container {
        text-align: center;
        margin-bottom: 8px;
    }

    .title-container h1 {
        font-size: 42px;
        font-weight: 800;
        color: #171717;
        margin: 0;
        letter-spacing: -1px;
    }

    .subtitle {
        text-align: center;
        color: #666666;
        font-size: 16px;
        margin-top: 10px;
        margin-bottom: 30px;
    }


    /* =====================================================
       BADGES
    ===================================================== */

    .badge {
        background: #FFF1E6;
        border: 1px solid #F1CDB5;
        color: #7A3E18;
        border-radius: 30px;
        padding: 12px 10px;
        text-align: center;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 25px;
    }


    /* =====================================================
       WELCOME CARD
    ===================================================== */

    .welcome-card {
        background: #FFFFFF;
        border: 1px solid #E8D9CF;
        border-radius: 18px;
        padding: 28px 30px;
        margin-top: 5px;
        margin-bottom: 28px;
        box-shadow: 0 5px 18px rgba(0, 0, 0, 0.04);
    }

    .welcome-card h3 {
        color: #171717;
        margin: 0 0 8px 0;
        font-size: 22px;
    }

    .welcome-card p {
        color: #5F5F5F;
        font-size: 15px;
        margin: 0;
        line-height: 1.6;
    }


    /* =====================================================
       TRY ASKING CARD
    ===================================================== */

    .try-card {
        background: #FFFFFF;
        border: 1px solid #E5D6CC;
        border-radius: 18px;
        padding: 22px 22px 25px 22px;
        margin-top: 10px;
        margin-bottom: 35px;
        box-shadow: 0 5px 18px rgba(0, 0, 0, 0.035);
    }

    .try-title {
        text-align: center;
        color: #333333;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 18px;
    }


    /* =====================================================
       QUERY BUTTONS
    ===================================================== */

    .stButton > button {
        width: 100%;
        height: 52px;

        background: #FFFFFF !important;

        color: #222222 !important;

        border: 1px solid #E1D0C4 !important;

        border-radius: 12px !important;

        font-size: 14px !important;
        font-weight: 600 !important;

        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: #FFF1E7 !important;
        color: #9A4817 !important;
        border-color: #E7A77C !important;
        transform: translateY(-1px);
    }


    /* =====================================================
       CHAT
    ===================================================== */

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 12px 15px;
        margin-bottom: 10px;
    }

    [data-testid="stChatMessage"] p {
        color: #222222 !important;
        font-size: 15px;
        line-height: 1.65;
    }


    /* =====================================================
       TABLE
    ===================================================== */

    table {
        border-collapse: collapse !important;
        width: 100% !important;
    }

    th {
        background: #FFF0E5 !important;
        color: #222222 !important;
        border: 1px solid #E5D5CA !important;
    }

    td {
        color: #222222 !important;
        border: 1px solid #E5D5CA !important;
    }


    /* =====================================================
       FOOTER
    ===================================================== */

    .footer {
        text-align: center;
        color: #999999;
        font-size: 12px;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid #E6D9D0;
    }


    /* =====================================================
       MOBILE
    ===================================================== */

    @media (max-width: 700px) {

        .block-container {
            padding-left: 20px;
            padding-right: 20px;
            padding-top: 30px;
        }

        .title-container h1 {
            font-size: 30px;
        }

        .subtitle {
            font-size: 14px;
        }

        .welcome-card {
            padding: 22px;
        }

    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# INITIALIZE RAG
# =========================================================

@st.cache_resource
def initialize_rag():

    df = load_and_preprocess_data(CSV_PATH)

    vector_db = RestaurantVectorDB(
        EMBEDDING_MODEL
    )

    vector_db.build_from_dataframe(df)

    return RAGSystem(
        vector_db,
        SYSTEM_PROMPT
    )


rag_system = initialize_rag()


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="title-container">
        <h1>🍴 Kanpur Restaurant Assistant</h1>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Discover restaurants in Kanpur using AI-powered search
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# BADGES
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        '<div class="badge">📍 Kanpur</div>',
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        '<div class="badge">🍴 Restaurant Search</div>',
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        '<div class="badge">🤖 RAG Assistant</div>',
        unsafe_allow_html=True
    )


# =========================================================
# WELCOME CARD
# =========================================================

if not st.session_state.messages:

    st.markdown(
        """
        <div class="welcome-card">
            <h3>👋 Welcome!</h3>
            <p>
                Ask me about restaurants in Kanpur including
                ratings, prices, cuisines and locations.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# TRY ASKING
# =========================================================

if not st.session_state.messages:

    st.markdown(
        """
        <div class="try-card">
            <div class="try-title">
                Try asking
            </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    selected_question = None

    with col1:

        if st.button(
            "⭐  Highest rated restaurant",
            use_container_width=True
        ):
            selected_question = (
                "Which is the highest rated restaurant?"
            )

    with col2:

        if st.button(
            "💰  Cheapest restaurant",
            use_container_width=True
        ):
            selected_question = (
                "Which is the cheapest restaurant?"
            )

    with col3:

        if st.button(
            "🍴  Restaurants serving Biryani",
            use_container_width=True
        ):
            selected_question = (
                "Which restaurants serve Biryani?"
            )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


    # =====================================================
    # PROCESS QUICK QUERY
    # =====================================================

    if selected_question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": selected_question
            }
        )

        try:

            response = rag_system.generate_response(
                selected_question
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response
                }
            )

        except Exception as e:

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content":
                        f"Sorry, something went wrong.\n\n"
                        f"Error: `{str(e)}`"
                }
            )

        st.rerun()


# =========================================================
# CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message(
            "user",
            avatar="🧑"
        ):

            st.markdown(
                message["content"]
            )

    else:

        with st.chat_message(
            "assistant",
            avatar="🍴"
        ):

            st.markdown(
                message["content"]
            )


# =========================================================
# CHAT INPUT
# =========================================================

prompt = st.chat_input(
    "Ask about restaurants in Kanpur..."
)


if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message(
        "user",
        avatar="🧑"
    ):

        st.markdown(prompt)


    with st.chat_message(
        "assistant",
        avatar="🍴"
    ):

        try:

            response = rag_system.generate_response(
                prompt
            )

            st.markdown(response)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response
                }
            )

        except Exception as e:

            error_message = (
                "Sorry, I couldn't process your request.\n\n"
                f"Error: `{str(e)}`"
            )

            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message
                }
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        Built with Streamlit • SentenceTransformers • Groq • RAG
    </div>
    """,
    unsafe_allow_html=True
)