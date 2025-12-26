import streamlit as st
import pytz
from app import conversation
from datetime import datetime
from markdown import markdown

if "theme" not in st.session_state:
    st.session_state.theme = "light"

st.set_page_config(page_title="Conversational Chatbot", page_icon="🤖", layout="wide")

header_col1, header_col2 = st.columns([8, 1])

with header_col2:
    toggle = st.toggle(
        "🌙",
        value=(st.session_state.theme == "dark"),
        help="Toggle Dark / Light mode"
    )
    st.session_state.theme = "dark" if toggle else "light"
theme = st.session_state.theme

if theme == "dark":
    bg_color = "#706D6D"
    text_color = "#0f0e0e"
    user_bg = "#0d6efd"
    bot_bg = "#413c3c"
    border_color = "#333"
else:
    bg_color = "#ffffff"
    text_color = "#0F0E0E"
    user_bg = "#3a814f"
    bot_bg = "#F0F3F3"
    border_color = "#12757"





with header_col1:
    st.markdown(
        f"""
        <h3 style="
            margin-bottom: 0;
            color: {text_color};
            font-weight: 600;
        ">
            🤖 Conversational Chatbot
        </h3>
        <span style="font-size:0.85rem; color: #6c757d;">
            Intelligent Conversational Assistant
        </span>
        """,
        unsafe_allow_html=True
    )


st.markdown("<hr style='margin-top:0.75rem;'>", unsafe_allow_html=True)

st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
            <script>
    const chatWrapper = window.parent.document.querySelector('.chat-wrapper');
    if (chatWrapper) {
        chatWrapper.scrollTop = chatWrapper.scrollHeight;
    }
    </script>
""",
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <style>

    header {{
        position: sticky;
        top: 0;
        z-index: 1000;
        background-color: {bg_color};
    }}

    html, body {{
        font-family: "Inter", "Segoe UI", system-ui, sans-serif;
        background-color: {bg_color};
        color: {text_color};
    }}

    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}

    section.main > div {{
        background-color: {bg_color};
    }}

    .block-container {{
        background-color: {bg_color};
        color: {text_color};
        padding-bottom: 120px;
    }}

 
    .user-bubble {{
        background-color: {user_bg};
        color: white;
        border-radius: 20px 20px 0 20px;
        padding: 12px 15px;
        max-width: 70%;
    }}

    .bot-bubble pre {{
        background: #1e1e1e;
        color: #e0e0e0;
        padding: 10px;
        border-radius: 10px;
        overflow-x: auto;
    }}


    .timestamp {{
        font-size: 0.7rem;
        color: {"#aaa" if theme == "dark" else "#000"};
    }}

    .sticky-input {{
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        z-index: 999;
        padding: 0.75rem 1.25rem;
        background-color: {bg_color};
        border-top: 1px solid {border_color};
    }}

    .chat-wrapper > div {{
        animation: fadeIn 0.25s ease-in;
    }}

    @keyframes fadeIn {{
        from {{
            opacity: 0;
            transform: translateY(4px);
        }}
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}

    .avatar {{
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background-color: #6c757d;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        color: white;
        margin-right: 10px;
    }}

    input, textarea {{
        background-color: {bot_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


if "messages" not in st.session_state:
    st.session_state.messages = []

PK_TZ = pytz.timezone("Asia/Karachi")

def format_timestamp(ts: datetime) -> str:
   
    ts_pk = ts.astimezone(PK_TZ)
    return ts_pk.strftime("%I:%M %p").lstrip("0")

st.markdown('<div class="chat-wrapper">', unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown(
        f"""
        <div style="
            text-align: center;
            margin: 2rem 0 1.5rem 0;
            color: {text_color};
            opacity: 0.95;
        ">
            <h3 style="font-weight: bold; font-size: 2.8rem;">
                How can I help you today?
            </h3>
        </div>
        """,
        unsafe_allow_html=True
    )
for msg in st.session_state.messages:
    timestamp = format_timestamp(msg["timestamp"])
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class="d-flex justify-content-end mb-3">
                <div class="user-bubble">
                    {msg["content"]}
                    <div class="timestamp text-end">{timestamp}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="d-flex justify-content-start mb-3 align-items-start">
            <div class="avatar">🤖</div>
                <div class="bot-bubble">
                    {msg["content"]}
                    <div class="timestamp text-end">{timestamp}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)

def generate_response(user_input: str) -> str:
    return conversation(user_input)

st.markdown('<div class="sticky-input d-flex align-items-center gap-2">', unsafe_allow_html=True)
with st.form(key="chat_form", clear_on_submit=True):
    
    user_input = st.text_input("Type your message...", key="input_message", placeholder="Type here and press Enter...", label_visibility="collapsed")
    submitted = st.form_submit_button("Submit")

    if submitted and user_input:
        
        st.session_state.messages.append({  
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now(pytz.utc)
        })

        with st.spinner("Thinking....."):
            bot_reply = markdown(generate_response(user_input), extensions=["fenced_code"])
        st.session_state.messages.append({
            "role": "bot",
            "content": bot_reply,
            "timestamp": datetime.now(pytz.utc)
        })  
        st.rerun()
        
st.markdown('</div>', unsafe_allow_html=True)
