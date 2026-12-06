import streamlit as st
import sqlite3
import os
import json
import uuid

from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval.retriever import load_vector_database
from generation.generation import generate_answer


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NutriBot - Nutrition Assistant",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_DIR = os.path.join(BASE_DIR, "database")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")

VECTORSTORE_DIR = os.path.join(
    BASE_DIR, "vectorstore", "nutritionist_faiss"
)

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTORSTORE_DIR, exist_ok=True)

DB_PATH = os.path.join(DATABASE_DIR, "chat_history.db")


# =====================================================
# 2. SQLITE DATABASE
# =====================================================

def get_connection():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute("PRAGMA journal_mode=WAL")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT,
                created_at TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                sources TEXT,
                created_at TEXT,
                FOREIGN KEY(conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id)
        """)

        cursor.execute("""
            DELETE FROM conversations
            WHERE NOT EXISTS (
                SELECT 1
                FROM messages
                WHERE messages.conversation_id = conversations.id
            )
        """)

        conn.commit()

    except sqlite3.Error:

        conn.rollback()
        raise

    finally:

        conn.close()


# =====================================================
# CREATE CONVERSATION
# =====================================================

def create_conversation(title):

    chat_id = str(uuid.uuid4())

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO conversations (id, title, created_at)
            VALUES (?, ?, ?)
        """, (
            chat_id,
            title[:45],
            datetime.now().isoformat()
        ))

        conn.commit()

    except sqlite3.Error:

        conn.rollback()
        raise

    finally:

        conn.close()

    return chat_id


# =====================================================
# GET EXISTING CONVERSATIONS
# =====================================================

def get_conversations():

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT c.id, c.title
            FROM conversations c
            WHERE EXISTS (
                SELECT 1
                FROM messages m
                WHERE m.conversation_id = c.id
            )
            ORDER BY c.created_at DESC
        """)

        conversations = cursor.fetchall()

    finally:

        conn.close()

    return conversations


# =====================================================
# SAVE MESSAGE
# =====================================================

def save_message(chat_id, role, content, sources=None):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO messages
            (conversation_id, role, content, sources, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            chat_id,
            role,
            content,
            json.dumps(sources or []),
            datetime.now().isoformat()
        ))

        conn.commit()

    except sqlite3.Error:

        conn.rollback()
        raise

    finally:

        conn.close()


# =====================================================
# GET MESSAGES
# =====================================================

def get_messages(chat_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT role, content, sources
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (chat_id,))

        rows = cursor.fetchall()

    finally:

        conn.close()

    messages = []

    for role, content, sources in rows:

        try:
            parsed_sources = json.loads(sources or "[]")

        except (json.JSONDecodeError, TypeError):
            parsed_sources = []

        messages.append({
            "role": role,
            "content": content,
            "sources": parsed_sources
        })

    return messages


# =====================================================
# UPDATE CHAT TITLE
# =====================================================

def update_chat_title(chat_id, title):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
        """, (title[:45], chat_id))

        conn.commit()

    except sqlite3.Error:

        conn.rollback()
        raise

    finally:

        conn.close()


# =====================================================
# DELETE CONVERSATION
# =====================================================

def delete_conversation(chat_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("BEGIN")

        cursor.execute("""
            DELETE FROM messages
            WHERE conversation_id = ?
        """, (chat_id,))

        cursor.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (chat_id,))

        conn.commit()

    except sqlite3.Error:

        conn.rollback()
        raise

    finally:

        conn.close()


initialize_database()


# =====================================================
# 3. SESSION STATE
# =====================================================

if "chat_id" not in st.session_state:
    st.session_state.chat_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================================
# START NEW CHAT
# =====================================================

def start_new_chat():

    st.session_state.chat_id = None
    st.session_state.messages = []


# =====================================================
# SWITCH CHAT
# =====================================================

def switch_chat(chat_id):

    st.session_state.chat_id = chat_id
    st.session_state.messages = get_messages(chat_id)


# =====================================================
# REMOVE CHAT
# =====================================================

def remove_chat(chat_id):

    delete_conversation(chat_id)

    if st.session_state.chat_id == chat_id:

        st.session_state.chat_id = None
        st.session_state.messages = []


# =====================================================
# 4. LOAD FAISS DATABASE
# =====================================================

@st.cache_resource(show_spinner="Loading nutrition knowledge base...")
def get_vector_store():

    return load_vector_database()


try:

    vector_store = get_vector_store()

except Exception as e:

    st.error(f"Unable to load FAISS database: {e}")
    st.stop()


# =====================================================
# 5. PDF UPLOAD AND PROCESSING
# =====================================================

def process_uploaded_pdfs(uploaded_files, vector_store):

    processed_files = []
    errors = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    for uploaded_file in uploaded_files:

        try:

            unique_name = (
                str(uuid.uuid4()) + "_" +
                os.path.basename(uploaded_file.name)
            )

            file_path = os.path.join(
                UPLOAD_DIR,
                unique_name
            )

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(file_path)
            documents = loader.load()

            if not documents:

                errors.append(
                    f"{uploaded_file.name}: No readable pages found."
                )

                continue

            chunks = splitter.split_documents(documents)

            if not chunks:

                errors.append(
                    f"{uploaded_file.name}: No text found."
                )

                continue

            for chunk in chunks:
                chunk.metadata["source"] = uploaded_file.name

            vector_store.add_documents(chunks)

            vector_store.save_local(
                folder_path=VECTORSTORE_DIR
            )

            processed_files.append({
                "name": uploaded_file.name,
                "chunks": len(chunks)
            })

        except Exception as e:

            errors.append(
                f"{uploaded_file.name}: {str(e)}"
            )

    return processed_files, errors


# =====================================================
# 6. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* =========================================
   FULL SCREEN BACKGROUND
========================================= */

html,
body,
.stApp {
    min-height: 100vh !important;
    background: #D6E3CA !important;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 8% 15%,
            rgba(65, 105, 49, 0.43) 0%,
            transparent 38%
        ),
        radial-gradient(
            ellipse at 88% 25%,
            rgba(116, 151, 83, 0.35) 0%,
            transparent 36%
        ),
        radial-gradient(
            ellipse at 72% 90%,
            rgba(76, 119, 55, 0.40) 0%,
            transparent 40%
        ),
        radial-gradient(
            ellipse at 22% 85%,
            rgba(143, 169, 105, 0.32) 0%,
            transparent 38%
        ),
        linear-gradient(
            135deg,
            #C4D6B3 0%,
            #DDE7CF 35%,
            #D0DFC0 65%,
            #BBD0A8 100%
        ) !important;

    background-attachment: fixed !important;
    color: #26352d !important;
}

/* Make all main application layers transparent */

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main,
.main {
    background: transparent !important;
}

/* Main content */

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
    background: transparent !important;
    position: relative;
    z-index: 1;
}

/* Hide Streamlit elements */

#MainMenu,
footer,
[data-testid="stAppDeployButton"] {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}


/* =========================================
   BOTTOM CHAT INPUT AREA
========================================= */

[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"],
[data-testid="stBottomBlockContainer"] > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

[data-testid="stBottom"] {
    background: transparent !important;
    padding-top: 12px !important;
}

[data-testid="stBottomBlockContainer"] {
    max-width: 1150px !important;
}


/* =========================================
   SIDEBAR - SOFT SAGE GREEN
========================================= */

[data-testid="stSidebar"] {
    background: #DCE8D4 !important;
    border-right: 1px solid #BFD2B8 !important;
}

[data-testid="stSidebar"] > div {
    background: #DCE8D4 !important;
}

[data-testid="stSidebarUserContent"] {
    padding: 1.5rem 1rem 6rem 1rem;
    background: #DCE8D4 !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    background: transparent !important;
}


/* =========================================
   SIDEBAR EXPAND / COLLAPSE BUTTONS
   ICON ONLY - ALWAYS VISIBLE
========================================= */

/* =========================================
   SIDEBAR EXPAND / COLLAPSE BUTTONS
   DARK GREEN ICONS - BOTH STATES
========================================= */

[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    background: transparent !important;
    color: #123D28 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
}

[data-testid="stSidebarCollapseButton"] button *,
[data-testid="stSidebarCollapsedControl"] button * {
    color: #123D28 !important;
    fill: #123D28 !important;
    stroke: #123D28 !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
    background: transparent !important;
    color: #123D28 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

[data-testid="stSidebarCollapseButton"] button:hover *,
[data-testid="stSidebarCollapsedControl"] button:hover * {
    color: #123D28 !important;
    fill: #123D28 !important;
    stroke: #123D28 !important;
}

/* =========================================
   LOGO
========================================= */

.logo-text {
    font-size: 27px;
    font-weight: 800;
    color: #26352d;
    letter-spacing: -1px;
}

.logo-green {
    color: #16875e;
}


/* =========================================
   NEW CHAT BUTTON
========================================= */

[data-testid="stSidebar"] .st-key-new_chat_button {
    width: 100% !important;
}

[data-testid="stSidebar"] .st-key-new_chat_button button {
    width: 100% !important;
    background: #C5DCC3 !important;
    color: #176044 !important;
    border: 1px solid #B3CEB2 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 650 !important;
    justify-content: center !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] .st-key-new_chat_button button:hover {
    background: #B5D2B4 !important;
    color: #10583B !important;
}


/* =========================================
   CHAT HISTORY HEADING
========================================= */

.sidebar-label {
    color: #607A65;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.2px;
    margin-top: 30px;
    margin-bottom: 12px;
}


/* =========================================
   CHAT HISTORY ROW
========================================= */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] {
    width: 100% !important;
    background: transparent !important;
    border-radius: 9px !important;
    position: relative !important;
    transition: background 0.2s ease;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"]:hover {
    background: #C9DEC5 !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stHorizontalBlock"] {
    width: 100% !important;
    position: relative !important;
    display: flex !important;
    align-items: center !important;
    gap: 0 !important;
}


/* FIRST COLUMN */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stHorizontalBlock"] > div:first-child {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 0 !important;
}


/* SECOND COLUMN */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stHorizontalBlock"] > div:last-child {
    position: absolute !important;
    right: 3px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    width: 36px !important;
    min-width: 36px !important;
    z-index: 5 !important;
}


/* =========================================
   CHAT TITLE BUTTON
========================================= */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton {
    width: 100% !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button {
    width: 100% !important;
    min-height: 39px !important;
    background: transparent !important;
    color: #405047 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 5px 43px 5px 9px !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button > div {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
}


/* SELECTED CHAT */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button[kind="primary"] {
    background: #C5DCC3 !important;
    color: #176044 !important;
    font-weight: 650 !important;
}


/* CHAT HOVER */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button:hover {
    background: #C9DEC5 !important;
    color: #176b49 !important;
}


/* =========================================
   THREE DOT MENU
========================================= */

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stPopover"] > button {
    opacity: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
    width: 34px !important;
    min-width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    background: transparent !important;
    color: #405047 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    transition: opacity 0.15s ease;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"]:hover [data-testid="stPopover"] > button,
[data-testid="stSidebar"] [class*="st-key-chat_row_"]:focus-within [data-testid="stPopover"] > button {
    opacity: 1 !important;
    visibility: visible !important;
    pointer-events: auto !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stPopover"] > button:hover {
    background: #BBD6BA !important;
    color: #16875e !important;
}


/* =========================================
   DELETE CHAT POPUP
========================================= */

[data-testid="stPopoverBody"] {
    background: #E5F1E5 !important;
    color: #28583D !important;
    border: 1px solid #C7DFC9 !important;
    border-radius: 13px !important;
    padding: 7px !important;
    min-width: 175px !important;
    box-shadow: 0 8px 25px rgba(54, 91, 60, 0.16) !important;
}

[data-testid="stPopoverBody"] > div {
    background: #E5F1E5 !important;
}

[data-testid="stPopoverBody"] .stButton > button {
    width: 100% !important;
    min-height: 39px !important;
    background: transparent !important;
    color: #B64B4B !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    justify-content: flex-start !important;
    text-align: left !important;
}

[data-testid="stPopoverBody"] .stButton > button:hover {
    background: #F5DEDA !important;
    color: #A63838 !important;
}


/* =========================================
   PROFILE CARD
========================================= */

.profile-card {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 299px;
    box-sizing: border-box;
    padding: 15px 18px;
    background: #C5DCC3;
    border-top: 1px solid #B3CEB2;
    z-index: 999;
}

.profile-avatar {
    width: 40px;
    height: 40px;
    min-width: 40px;
    border-radius: 50%;
    background: #B2D1B5;
    color: #176044;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 750;
}

.profile-name {
    font-size: 13px;
    font-weight: 700;
    color: #34443a;
}

.profile-subtitle {
    font-size: 11px;
    color: #607A65;
}


/* =========================================
   MAIN HEADER
========================================= */

.main-heading {
    font-size: 24px;
    font-weight: 750;
    color: #26352d;
    margin-bottom: 5px;
}

.main-subheading {
    font-size: 14px;
    color: #718276;
}


/* =========================================
   WELCOME SCREEN
========================================= */

.welcome-container {
    text-align: center;
    padding-top: 40px;
    padding-bottom: 40px;
}

.welcome-container h2 {
    color: #294633;
    font-size: 30px;
    font-weight: 750;
    margin-bottom: 12px;
}

.welcome-container p {
    color: #718276;
    font-size: 15px;
}


/* =========================================
   USER MESSAGE
========================================= */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background: #eaf2ff !important;
    border: 1px solid #d7e5fa !important;
    border-radius: 14px !important;
    padding: 16px !important;
    margin-bottom: 14px !important;
}


/* =========================================
   BOT MESSAGE
========================================= */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background: #eaf5ed !important;
    border: 1px solid #d5e9da !important;
    border-radius: 14px !important;
    padding: 16px !important;
    margin-bottom: 14px !important;
}

[data-testid="stChatMessage"] p {
    color: #34443a !important;
    line-height: 1.8;
    font-size: 14px;
}


/* =========================================
   CHAT INPUT - DARK BACKGROUND
   PRESERVED
========================================= */

[data-testid="stChatInput"] {
    background: #292929 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 12px !important;
    padding: 0 !important;
}

[data-testid="stChatInput"]:focus-within {
    background: #292929 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] form,
[data-testid="stChatInput"] form > div {
    background: #292929 !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    font-size: 14px !important;
    caret-color: #ffffff !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #b7b7b7 !important;
    -webkit-text-fill-color: #b7b7b7 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] textarea:focus {
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputFileUploadButton"] {
    background: transparent !important;
    color: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputFileUploadButton"]:hover {
    background: #404040 !important;
}

[data-testid="stChatInput"] button {
    background: #16875e !important;
    color: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 9px !important;
}

[data-testid="stChatInput"] button:hover {
    background: #116f4c !important;
}


/* =========================================
   HIDE STUCK STREAMLIT TOOLTIP
   Avoids the upload tooltip remaining visible
   after the file dialog is closed.
========================================= */

[data-testid="stTooltipContent"],
[role="tooltip"] {
    display: none !important;
    visibility: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}


/* =========================================
   CHAT MESSAGE SCROLL POSITION
========================================= */

[data-testid="stChatMessage"] {
    scroll-margin-bottom: 100px;
}


/* =========================================
   RESPONSIVE
========================================= */

@media(max-width: 768px) {

    .block-container {
        padding: 1rem 0.8rem 2rem;
    }

    .welcome-container {
        padding-top: 30px;
        padding-bottom: 30px;
    }

    .welcome-container h2 {
        font-size: 24px;
    }

    .main-heading {
        font-size: 21px;
    }

    .profile-card {
        width: 100%;
    }

}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="logo-text">🌿 Nutri'
        '<span class="logo-green">Bot</span></div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "＋  New Chat",
        use_container_width=True,
        key="new_chat_button"
    ):

        start_new_chat()
        st.rerun()

    st.markdown(
        '<div class="sidebar-label">CHAT HISTORY</div>',
        unsafe_allow_html=True
    )

    conversations = get_conversations()

    for chat_id, title in conversations:

        with st.container(key=f"chat_row_{chat_id}"):

            col1, col2 = st.columns(
                [0.86, 0.14],
                vertical_alignment="center",
                gap="small"
            )

            with col1:

                if st.button(
                    "💬  " + title,
                    key="open_" + chat_id,
                    use_container_width=True,
                    type=(
                        "primary"
                        if chat_id == st.session_state.chat_id
                        else "secondary"
                    )
                ):

                    switch_chat(chat_id)
                    st.rerun()

            with col2:

                with st.popover(
                    " ",
                    icon=":material/more_horiz:",
                    help="More options",
                    type="tertiary"
                ):

                    if st.button(
                        "Delete Chat",
                        icon=":material/delete:",
                        key="delete_" + chat_id,
                        use_container_width=True
                    ):

                        remove_chat(chat_id)
                        st.rerun()

    st.markdown(
        '<div class="profile-card">'
        '<div style="display:flex;align-items:center;gap:12px;">'
        '<div class="profile-avatar">NB</div>'
        '<div>'
        '<div class="profile-name">NutriBot User</div>'
        '<div class="profile-subtitle">Personal account</div>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 8. MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-heading">AI Nutrition Assistant</div>'
    '<div class="main-subheading">'
    'Your personal nutrition knowledge companion.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# =====================================================
# 9. CHAT INPUT
# GET INPUT BEFORE DISPLAYING MESSAGES
# =====================================================

prompt = st.chat_input(
    "Ask your nutrition question...",
    accept_file="multiple",
    file_type=["pdf"],
    key="nutribot_chat_input"
)


# =====================================================
# 10. PROCESS QUESTION AND PDF FIRST
# =====================================================

question = ""
uploaded_files = []

if prompt:

    question = (prompt.text or "").strip()
    uploaded_files = prompt.files or []

    # ---------------------------------------------
    # A. PROCESS PDF FILES
    # ---------------------------------------------

    processed_files = []
    errors = []

    if uploaded_files:

        with st.spinner("Processing your PDF documents..."):

            processed_files, errors = process_uploaded_pdfs(
                uploaded_files,
                vector_store
            )

        for item in processed_files:

            st.success(
                f"{item['name']} processed successfully "
                f"({item['chunks']} chunks)."
            )

        for error in errors:

            st.error(error)

    # ---------------------------------------------
    # B. CREATE CONVERSATION
    # ---------------------------------------------

    current_chat_id = st.session_state.chat_id

    if question:

        if current_chat_id is None:

            current_chat_id = create_conversation(question)

            st.session_state.chat_id = current_chat_id
            st.session_state.messages = []

        else:

            if not st.session_state.messages:

                update_chat_title(
                    current_chat_id,
                    question
                )

    # ---------------------------------------------
    # C. SAVE USER QUESTION BEFORE ANSWER
    # ---------------------------------------------

    if question:

        save_message(
            current_chat_id,
            "user",
            question
        )

        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "sources": []
        })

    # ---------------------------------------------
    # D. PDF-ONLY UPLOAD
    # ---------------------------------------------

    if not question and uploaded_files:

        if processed_files:

            st.info(
                "Your PDF document has been successfully added "
                "to the nutrition knowledge base. "
                "You can now ask questions about your document."
            )

        else:

            st.info(
                "I couldn't process the uploaded PDF. "
                "Please check the document and try again."
            )


# =====================================================
# 11. WELCOME SCREEN
# =====================================================

if not st.session_state.messages:

    st.html("""
        <div class="welcome-container">
            <h2>How can I help you today?</h2>
            <p>
                Ask me anything about nutrition and healthy living.
            </p>
        </div>
    """)


# =====================================================
# 12. DISPLAY CHAT MESSAGES
# USER QUESTION WILL APPEAR FIRST
# =====================================================

for message in st.session_state.messages:

    avatar = (
        "👤" if message["role"] == "user" else "🥗"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])


# =====================================================
# 13. GENERATE RAG RESPONSE
# =====================================================

if prompt and question:

    with st.chat_message(
        "assistant",
        avatar="🥗"
    ):

        with st.spinner("NutriBot is thinking..."):

            try:

                answer, retrieved_docs = generate_answer(
                    question=question,
                    vector_store=vector_store
                )

                st.markdown(answer)

                sources = []

                for doc in retrieved_docs or []:

                    page = doc.metadata.get("page_label")

                    if page is None:

                        page = doc.metadata.get(
                            "page",
                            "Unknown"
                        )

                        if isinstance(page, int):
                            page += 1

                    sources.append({
                        "content": doc.page_content,
                        "page": page
                    })

                save_message(
                    st.session_state.chat_id,
                    "assistant",
                    answer,
                    sources
                )

            except Exception as e:

                error_message = f"Error: {str(e)}"

                st.error(error_message)

                save_message(
                    st.session_state.chat_id,
                    "assistant",
                    error_message
                )

    # ---------------------------------------------
    # RELOAD MESSAGES AND REFRESH
    # ---------------------------------------------

    st.session_state.messages = get_messages(
        st.session_state.chat_id
    )

    st.rerun()