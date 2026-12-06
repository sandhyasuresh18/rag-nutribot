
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

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    try:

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
   GLOBAL BACKGROUND
========================================= */

.stApp {
    background: #F3F5E9 !important;
    color: #26352d !important;
}

html, body {
    background: #F3F5E9 !important;
}

/* Main background gradient */

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(
            ellipse at 5% 12%,
            rgba(115, 155, 88, 0.32),
            transparent 34%
        ),
        radial-gradient(
            ellipse at 95% 85%,
            rgba(91, 133, 72, 0.27),
            transparent 38%
        ),
        radial-gradient(
            ellipse at 78% 8%,
            rgba(173, 195, 133, 0.20),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #DCE8CE 0%,
            #F3F5E9 48%,
            #D7E5C8 100%
        ) !important;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
    position: relative;
    z-index: 1;
}

#MainMenu,
footer,
[data-testid="stAppDeployButton"] {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}


/* =========================================
   SUBTLE BACKGROUND DECORATION
   No centre image or illustration
========================================= */

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: 100px;
    right: 0;
    width: 280px;
    height: 420px;
    pointer-events: none;
    background: radial-gradient(
        ellipse,
        rgba(91, 133, 72, 0.14),
        transparent 70%
    );
    z-index: 0;
}

[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    bottom: 70px;
    left: 250px;
    width: 250px;
    height: 280px;
    pointer-events: none;
    background: radial-gradient(
        ellipse,
        rgba(133, 164, 99, 0.13),
        transparent 70%
    );
    z-index: 0;
}


/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background: #f4f9f5 !important;
    border-right: 1px solid #dce9df !important;
}

[data-testid="stSidebar"] > div {
    background: #f4f9f5 !important;
}

[data-testid="stSidebarUserContent"] {
    padding: 1.5rem 1rem 6rem 1rem;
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
    background: #dcefe2 !important;
    color: #176b49 !important;
    border: 1px solid #c8e4d1 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 650 !important;
    justify-content: center !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] .st-key-new_chat_button button:hover {
    background: #cce8d5 !important;
}


/* =========================================
   CHAT HISTORY HEADING
========================================= */

.sidebar-label {
    color: #84958a;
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
    background: #e4f1e7 !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stHorizontalBlock"] {
    width: 100% !important;
    position: relative !important;
    display: flex !important;
    align-items: center !important;
    gap: 0 !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] [data-testid="stHorizontalBlock"] > div:first-child {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 0 !important;
}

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

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button[kind="primary"] {
    background: #dcefe2 !important;
    color: #176b49 !important;
    font-weight: 650 !important;
}

[data-testid="stSidebar"] [class*="st-key-chat_row_"] .stButton > button:hover {
    background: #e4f1e7 !important;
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
    background: #d2e6d8 !important;
    color: #16875e !important;
}


/* =========================================
   DELETE CHAT POPUP
   LIGHT MINT GREEN THEME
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

/* Delete button */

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

/* Delete button hover */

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
    background: #e3f1e7;
    border-top: 1px solid #cfe4d5;
    z-index: 999;
}

.profile-avatar {
    width: 40px;
    height: 40px;
    min-width: 40px;
    border-radius: 50%;
    background: #c8e8d3;
    color: #16875e;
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
    color: #718579;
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
   SAME POSITION AND SAME TEXT
========================================= */

.welcome-container {
    text-align: center;
    padding-top: 115px;
    padding-bottom: 115px;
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
   CHAT INPUT BOTTOM AREA
========================================= */

[data-testid="stBottom"] {
    background: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    padding-top: 8px !important;
}

[data-testid="stBottomBlockContainer"] {
    background: #ffffff !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    max-width: 1150px !important;
}


/* =========================================
   CHAT INPUT - DARK BACKGROUND
   PRESERVED AS REQUESTED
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
   RESPONSIVE
========================================= */

@media(max-width: 768px) {

    .block-container {
        padding: 1rem 0.8rem 2rem;
    }

    .welcome-container {
        padding-top: 70px;
        padding-bottom: 70px;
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
# 9. WELCOME SCREEN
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
# 10. DISPLAY CHAT MESSAGES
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
# 11. CHAT INPUT WITH PDF UPLOAD
# =====================================================

prompt = st.chat_input(
    "Ask your nutrition question...",
    accept_file="multiple",
    file_type=["pdf"],
    key="nutribot_chat_input"
)


# =====================================================
# 12. PROCESS QUESTION AND PDF
# =====================================================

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
    # B. CREATE CONVERSATION ONLY ON FIRST QUESTION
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
    # C. SAVE USER QUESTION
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

        with st.chat_message(
            "user",
            avatar="👤"
        ):

            st.markdown(question)

    # ---------------------------------------------
    # D. PDF-ONLY UPLOAD
    # ---------------------------------------------

    if not question and uploaded_files:

        if processed_files:

            confirmation = (
                "Your PDF document has been successfully added "
                "to the nutrition knowledge base. "
                "You can now ask questions about your document."
            )

        else:

            confirmation = (
                "I couldn't process the uploaded PDF. "
                "Please check the document and try again."
            )

        st.info(confirmation)

    # ---------------------------------------------
    # E. GENERATE RAG RESPONSE
    # ---------------------------------------------

    if question:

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
                        current_chat_id,
                        "assistant",
                        answer,
                        sources
                    )

                except Exception as e:

                    error_message = f"Error: {str(e)}"

                    st.error(error_message)

                    save_message(
                        current_chat_id,
                        "assistant",
                        error_message
                    )

    # ---------------------------------------------
    # F. RELOAD CURRENT CHAT
    # ---------------------------------------------

    if question:

        st.session_state.messages = get_messages(
            current_chat_id
        )

        st.rerun()
