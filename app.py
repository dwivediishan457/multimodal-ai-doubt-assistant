import os
import json
import uuid
import base64
import hashlib
import zipfile
from datetime import datetime
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from agent_graph import (
    CODER_MODEL,
    general_llm,
    coder_llm,
    route_and_prepare,
    build_llm_messages,
    stream_clean_tokens,
)

st.set_page_config(
    page_title="AI Doubt Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
MAX_CHAT_IMAGES = 5
MAX_FILE_CHARS = 55000

ROSTER_FILE = "allowed_students.json"
ACCESS_LOG_FILE = "student_access_logs.json"
THREADS_FILE = "chat_threads.json"

# --- High-Craft Dark Glassmorphism + Interactive Studio Styling ---
st.markdown(
    """
    <style>
    /* Global Deep Obsidian Canvas */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #171926 0%, #0f1015 55%, #0c0d11 100%);
        color: #f3f4f6;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b0c10 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    .block-container {
        max-width: 100% !important;
        padding-top: 1rem !important;
        padding-left: 1.6rem !important;
        padding-right: 1.3rem !important;
        padding-bottom: 7rem !important;
    }
    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(15, 16, 21, 0.75) !important;
        backdrop-filter: blur(10px);
    }

    /* Eliminate ALL White Boxes in Bottom Chat Bar & Select Dropdowns */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: linear-gradient(180deg, rgba(15,16,21,0) 0%, #0f1015 32%) !important;
    }
    [data-testid="stChatInput"] {
        background-color: #181a22 !important;
        border: 1px solid rgba(99, 102, 241, 0.42) !important;
        border-radius: 16px !important;
        box-shadow: 0 10px 32px rgba(0, 0, 0, 0.6), 0 0 0 1px rgba(99, 102, 241, 0.14) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #818cf8 !important;
        box-shadow: 0 10px 36px rgba(99, 102, 241, 0.28), 0 0 0 2px rgba(129, 140, 248, 0.25) !important;
    }
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #f4f4f5 !important;
        caret-color: #818cf8 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #71717a !important;
    }
    [data-testid="stChatInput"] button {
        color: #a5b4fc !important;
    }

    /* Dark BaseWeb Dropdowns */
    div[data-baseweb="select"] > div {
        background-color: #171922 !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 10px !important;
        color: #e4e4e7 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #e4e4e7 !important;
    }
    ul[data-baseweb="menu"] {
        background-color: #171922 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #252836 !important;
    }

    /* Top Studio Status Bar */
    .studio-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(24, 26, 34, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.45rem 0.9rem;
        margin-bottom: 0.9rem;
        backdrop-filter: blur(8px);
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        background: #34d399;
        border-radius: 50%;
        margin-right: 0.45rem;
        box-shadow: 0 0 8px #34d399;
    }
    .topbar-label {
        font-size: 0.82rem;
        color: #d4d4d8;
        font-weight: 500;
    }
    .topbar-pill {
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #a5b4fc;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
    }

    /* Login Gate Card */
    .auth-box {
        background: #161821;
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 18px;
        padding: 2rem 2.2rem;
        margin-top: 2rem;
        box-shadow: 0 24px 50px rgba(0, 0, 0, 0.6);
    }
    .auth-title {
        font-size: 1.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .auth-sub {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-bottom: 0.4rem;
    }

    /* Hero Empty State */
    .hero-wrap {
        text-align: center;
        padding: 1.8rem 1rem 1.2rem 1rem;
        max-width: 780px;
        margin: 0 auto;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #a5b4fc;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 700;
        background: linear-gradient(90deg, #f8fafc 0%, #c7d2fe 55%, #7dd3fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.025em;
        margin-bottom: 0.45rem;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #9ca3af;
        max-width: 600px;
        margin: 0 auto 1.1rem auto;
        line-height: 1.5;
    }

    /* Interactive Buttons & Starter Cards */
    div.stButton > button {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background: linear-gradient(180deg, #1b1d27 0%, #15171f 100%) !important;
        color: #e4e4e7 !important;
        font-size: 0.83rem !important;
        transition: all 0.18s ease !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }
    div.stButton > button:hover {
        border-color: rgba(129, 140, 248, 0.65) !important;
        background: linear-gradient(180deg, #222534 0%, #1a1c28 100%) !important;
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.2);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
        border: 1px solid rgba(165, 180, 252, 0.4) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.38) !important;
    }

    /* Attachment & Context Pills */
    .ctx-pill {
        display: inline-flex;
        align-items: center;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.32);
        color: #7dd3fc;
        font-size: 0.76rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        padding: 0.18rem 0.6rem;
        border-radius: 7px;
        margin: 0.12rem 0.28rem 0.12rem 0;
    }

    /* Focused VS Code Side Editor Panel */
    .side-editor-hdr {
        background: #161821;
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 10px;
        padding: 0.42rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #a5b4fc;
        margin-bottom: 0.45rem;
    }
    .side-tip {
        background: rgba(24, 26, 34, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 9px;
        padding: 0.5rem 0.65rem;
        font-size: 0.75rem;
        color: #9ca3af;
        margin-top: 0.45rem;
        line-height: 1.38;
    }
    textarea {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        font-size: 0.8rem !important;
        line-height: 1.45 !important;
        background-color: #13141b !important;
        color: #e4e4e7 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
    }

    /* Chat Message Containers */
    div[data-testid="stChatMessage"] {
        background: rgba(24, 26, 34, 0.42);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# AUTHENTICATION & INSTITUTE ROSTER (EMAIL + PASSWORD)
# ==============================================================================

def hash_password(password: str) -> str:
    return hashlib.sha256(password.strip().encode("utf-8")).hexdigest()


def load_roster() -> dict:
    default_roster = {
        "admin_pin": os.getenv("ADMIN_PIN", "change-me-admin-pin"),
        "students": [
            {
                "email": os.getenv("DEMO_STUDENT_EMAIL", "student@example.com"),
                "password_hash": hash_password(os.getenv("DEMO_STUDENT_PASSWORD", "change-me-password")),
                "name": os.getenv("DEMO_STUDENT_NAME", "Demo Student"),
                "batch": "GenAI & Agentic AI",
            }
        ],
    }
    if not os.path.exists(ROSTER_FILE):
        save_roster(default_roster)
        return default_roster

    try:
        with open(ROSTER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        valid_students = [
            s for s in data.get("students", []) if s.get("email") and s.get("password_hash")
        ]
        if not valid_students:
            save_roster(default_roster)
            return default_roster
        data["students"] = valid_students
        data.setdefault("admin_pin", os.getenv("ADMIN_PIN", "change-me-admin-pin"))
        return data
    except (json.JSONDecodeError, OSError):
        return default_roster


def save_roster(data: dict) -> None:
    with open(ROSTER_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def verify_student_credentials(email: str, password: str) -> dict | None:
    clean_email = email.strip().lower()
    if not clean_email or not password:
        return None
    pw_hash = hash_password(password)
    roster = load_roster()
    for stu in roster.get("students", []):
        if stu.get("email", "").strip().lower() == clean_email and stu.get("password_hash") == pw_hash:
            return stu
    return None


def log_student_access(student: dict) -> None:
    logs = []
    if os.path.exists(ACCESS_LOG_FILE):
        try:
            with open(ACCESS_LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except (json.JSONDecodeError, OSError):
            logs = []
    logs.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "email": student.get("email", ""),
            "name": student.get("name", ""),
            "batch": student.get("batch", ""),
        }
    )
    with open(ACCESS_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs[-250:], f, indent=2)


def render_admin_roster_panel(key_prefix: str) -> None:
    roster = load_roster()
    unlock_key = f"{key_prefix}_admin_ok"
    if unlock_key not in st.session_state:
        st.session_state[unlock_key] = False

    if not st.session_state[unlock_key]:
        pin_val = st.text_input(
            "Instructor Admin PIN",
            type="password",
            key=f"{key_prefix}_pin",
            placeholder="Default: <ADMIN_PIN>",
        )
        if st.button("Unlock Student Roster", key=f"{key_prefix}_unlock", use_container_width=True):
            if pin_val == roster.get("admin_pin", os.getenv("ADMIN_PIN", "change-me-admin-pin")):
                st.session_state[unlock_key] = True
                st.rerun()
            else:
                st.error("Incorrect Admin PIN.")
        return

    st.success(f"Unlocked • {len(roster['students'])} Authorized Email(s)")

    with st.form(f"{key_prefix}_add_student", clear_on_submit=True):
        st.markdown("**Add Authorized Student**")
        s_email = st.text_input("Student Email ID *", placeholder="student@example.com")
        s_pass = st.text_input("Assigned Password *", type="password", placeholder="Create password")
        c1, c2 = st.columns(2)
        s_name = c1.text_input("Full Name", placeholder="Aarav Sharma")
        s_batch = c2.text_input("Batch / Course", placeholder="Data Analytics")
        if st.form_submit_button("Add Student Access", use_container_width=True):
            clean_em = s_email.strip().lower()
            if "@" not in clean_em or not s_pass.strip():
                st.warning("Enter a valid Email ID and Password.")
            elif any(s["email"].lower() == clean_em for s in roster["students"]):
                st.info(f"{clean_em} is already registered.")
            else:
                roster["students"].append(
                    {
                        "email": clean_em,
                        "password_hash": hash_password(s_pass),
                        "name": s_name.strip() or clean_em.split("@")[0].title(),
                        "batch": s_batch.strip(),
                    }
                )
                save_roster(roster)
                st.success(f"Added {clean_em}.")
                st.rerun()

    with st.form(f"{key_prefix}_bulk_add", clear_on_submit=True):
        st.markdown("**Bulk Import (`email, password, name` per line)**")
        bulk_raw = st.text_area(
            "Bulk students",
            height=85,
            placeholder="rohan@example.com, pass123, Rohan Verma\npriya@example.com, pass456, Priya Nair",
            label_visibility="collapsed",
        )
        if st.form_submit_button("Import Bulk List", use_container_width=True):
            existing = {s["email"].lower() for s in roster["students"]}
            added = 0
            for line in bulk_raw.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and "@" in parts[0] and parts[1]:
                    em = parts[0].lower()
                    if em not in existing:
                        roster["students"].append(
                            {
                                "email": em,
                                "password_hash": hash_password(parts[1]),
                                "name": parts[2] if len(parts) >= 3 and parts[2] else em.split("@")[0].title(),
                                "batch": parts[3] if len(parts) >= 4 else "",
                            }
                        )
                        existing.add(em)
                        added += 1
            if added:
                save_roster(roster)
                st.success(f"Imported {added} student account(s).")
                st.rerun()
            else:
                st.warning("No valid new `email, password` rows found.")

    st.markdown("**Authorized Emails**")
    for i, stu in enumerate(roster["students"]):
        col1, col2 = st.columns([4.5, 1])
        col1.markdown(f"`{stu['email']}` — {stu.get('name', '')}")
        if col2.button("✕", key=f"{key_prefix}_del_{i}", help=f"Revoke {stu['email']}"):
            roster["students"].pop(i)
            save_roster(roster)
            st.rerun()

    if st.button("Lock Admin Panel", key=f"{key_prefix}_lock", use_container_width=True):
        st.session_state[unlock_key] = False
        st.rerun()


# --- Login Screen Gate ---
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if st.session_state.auth_user is None:
    _, mid_col, _ = st.columns([1, 1.3, 1])
    with mid_col:
        st.markdown(
            """
            <div class="auth-box">
                <div class="auth-title">✦ AI Doubt Studio</div>
                <div class="auth-sub">Sign in with your authorized institute Email ID and Password to launch the interactive solver.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("email_login_form"):
            email_in = st.text_input("Institute Email ID", placeholder="e.g. ishan@example.com")
            pass_in = st.text_input("Password", type="password", placeholder="Enter your password")
            submit_login = st.form_submit_button("Sign In to Studio", type="primary", use_container_width=True)

        if submit_login:
            matched = verify_student_credentials(email_in, pass_in)
            if matched:
                st.session_state.auth_user = matched
                log_student_access(matched)
                st.rerun()
            else:
                st.error("Access Denied: Invalid Email ID or Password, or your email is not registered.")

        with st.expander("🔐 Instructor / Admin: Manage Student Emails & Passwords"):
            render_admin_roster_panel("gate")

    st.stop()


# ==============================================================================
# THREAD PERSISTENCE & UNIVERSAL FILE / LIVE PREVIEW PARSER
# ==============================================================================

current_user = st.session_state.auth_user
user_email = current_user["email"]


def load_user_threads(email: str) -> dict:
    if os.path.exists(THREADS_FILE):
        try:
            with open(THREADS_FILE, "r", encoding="utf-8") as f:
                all_data = json.load(f)
            if email in all_data and all_data[email]:
                return all_data[email]
        except (json.JSONDecodeError, OSError):
            pass
    first_id = str(uuid.uuid4())[:8]
    return {
        first_id: {
            "title": "New Chat",
            "updated_at": datetime.now().isoformat(),
            "messages": [],
        }
    }


def save_user_threads(email: str, threads: dict) -> None:
    all_data = {}
    if os.path.exists(THREADS_FILE):
        try:
            with open(THREADS_FILE, "r", encoding="utf-8") as f:
                all_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            all_data = {}
    serializable = {}
    for tid, tdata in threads.items():
        clean_msgs = [
            {
                "role": m["role"],
                "content": m["content"],
                "traces": m.get("traces", []),
                "attachments": m.get("attachments", []),
            }
            for m in tdata.get("messages", [])
        ]
        serializable[tid] = {
            "title": tdata.get("title", "New Chat"),
            "updated_at": tdata.get("updated_at", datetime.now().isoformat()),
            "messages": clean_msgs,
        }
    all_data[email] = serializable
    with open(THREADS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)


if "threads" not in st.session_state:
    st.session_state.threads = load_user_threads(user_email)
if "current_thread_id" not in st.session_state or st.session_state.current_thread_id not in st.session_state.threads:
    st.session_state.current_thread_id = next(iter(st.session_state.threads))

if "attached_docs" not in st.session_state:
    # {filename: {"ai_text": str, "raw_text": str, "df": DataFrame | None, "is_html": bool}}
    st.session_state.attached_docs = {}
if "attached_imgs" not in st.session_state:
    st.session_state.attached_imgs = {}  # {filename: {"bytes": bytes, "mime": str}}
if "chat_mode" not in st.session_state:
    st.session_state.chat_mode = "Auto"
if "explain_style" not in st.session_state:
    st.session_state.explain_style = "Balanced"
if "model_choice" not in st.session_state:
    st.session_state.model_choice = "Auto (Smart Route)"
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None
if "right_sidebar_open" not in st.session_state:
    st.session_state.right_sidebar_open = True
if "side_scratchpad" not in st.session_state:
    st.session_state.side_scratchpad = ""


def is_image(filename: str) -> bool:
    return filename.lower().endswith(IMAGE_EXTS)


def parse_any_uploaded_file(uploaded_file) -> dict:
    """Universal reader supporting PDF, Excel, CSV, DOCX, HTML, PBIX, code, logs, and arbitrary files."""
    name = uploaded_file.name
    lower = name.lower()
    raw = uploaded_file.getvalue()

    try:
        if lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw))
            pages = []
            for idx, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                if txt.strip():
                    pages.append(f"--- Page {idx + 1} ---\n{txt}")
            merged = "\n\n".join(pages) or "[PDF contained no selectable text]"
            return {"ai_text": merged, "raw_text": merged, "df": None, "is_html": False}

        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw))
            schema = "\n".join(f"  - {c}: {t}" for c, t in df.dtypes.items())
            ai_txt = f"Column Types:\n{schema}\n\nRows ({len(df)} total):\n{df.head(250).to_string(index=False)}"
            return {"ai_text": ai_txt, "raw_text": raw.decode("utf-8", errors="replace"), "df": df, "is_html": False}

        if lower.endswith((".xlsx", ".xls")):
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
            first_df = next(iter(sheets.values())) if sheets else None
            out = []
            for sname, df in sheets.items():
                schema = "\n".join(f"  - {c}: {t}" for c, t in df.dtypes.items())
                out.append(f"--- Sheet: {sname} ({len(df)} rows) ---\nColumn Types:\n{schema}\n\n{df.head(200).to_string(index=False)}")
            merged = "\n\n".join(out)
            return {"ai_text": merged, "raw_text": merged, "df": first_df, "is_html": False}

        if lower.endswith(".docx"):
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            paras = []
            for el in root.iter():
                if el.tag.endswith("}p"):
                    runs = [t.text for t in el.iter() if t.tag.endswith("}t") and t.text]
                    if runs:
                        paras.append("".join(runs))
            merged = "\n".join(paras) or "[Empty Word Document]"
            return {"ai_text": merged, "raw_text": merged, "df": None, "is_html": False}

        if lower.endswith((".pbix", ".pbit")):
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = zf.namelist()
                parts = [f"Power BI Package Contents: {', '.join(names)}"]
                for entry in ("Metadata", "Settings", "Report/Layout"):
                    if entry in names:
                        txt = zf.read(entry).decode("utf-16-le", errors="ignore") or zf.read(entry).decode("utf-8", errors="ignore")
                        parts.append(f"--- {entry} ---\n{txt[:9000]}")
            merged = "\n\n".join(parts)
            return {"ai_text": merged, "raw_text": merged, "df": None, "is_html": False}

        decoded = raw.decode("utf-8", errors="replace")
        is_html_doc = lower.endswith((".html", ".htm"))
        if lower.endswith((".html", ".htm", ".py", ".js", ".ts", ".jsx", ".tsx", ".css", ".sql", ".json", ".xml", ".yaml", ".yml")):
            numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(decoded.splitlines()))
            return {"ai_text": numbered, "raw_text": decoded, "df": None, "is_html": is_html_doc}

        return {"ai_text": decoded, "raw_text": decoded, "df": None, "is_html": False}

    except Exception as exc:
        fallback = f"[Attached file '{name}' ({len(raw)} bytes) — raw decode fallback: {exc}]"
        return {"ai_text": fallback, "raw_text": fallback, "df": None, "is_html": False}


def ingest_chat_attachments(files) -> list[str]:
    names = []
    for f in files:
        if is_image(f.name):
            st.session_state.attached_imgs[f.name] = {
                "bytes": f.getvalue(),
                "mime": f.type or "image/png",
            }
        else:
            parsed = parse_any_uploaded_file(f)
            st.session_state.attached_docs[f.name] = parsed
            st.session_state.side_scratchpad = parsed["raw_text"][:14000]
        names.append(f.name)
    return names


def get_combined_file_context() -> str:
    blocks = [f"=== FILE: {fn} ===\n{meta['ai_text']}" for fn, meta in st.session_state.attached_docs.items()]
    if st.session_state.side_scratchpad.strip():
        blocks.append(f"=== VS CODE SIDE EDITOR BUFFER ===\n{st.session_state.side_scratchpad.strip()}")
    if not blocks:
        return ""
    merged = "\n\n".join(blocks)
    if len(merged) > MAX_FILE_CHARS:
        merged = merged[:MAX_FILE_CHARS] + "\n\n...[Truncated to fit context window]..."
    return merged


def get_smart_followup_chips(mode: str) -> list[tuple[str, str]]:
    """Return 3 context-aware interactive follow-up buttons below the latest AI answer."""
    if mode == "Power BI & Data":
        return [
            ("⚡ Give Power Query M Fix", "Write the exact Power Query M code to fix this data format or type issue."),
            ("🎯 Quiz Me on This Error", "Give me 1 tricky scenario-based question on this Power BI issue to test my understanding."),
            ("🛡️ Prevent Future Refreshes Breaking", "How do I make this Power BI query resilient against future schema or locale changes?"),
        ]
    if mode == "Code & HTML":
        return [
            ("✨ Refactor & Optimize Code", "Refactor this solution so it is cleaner, faster, and follows best practices."),
            ("🐞 Check Edge Cases", "What edge cases or browser/runtime issues could still break this code?"),
            ("📝 Explain Line by Line", "Explain the corrected code line by line in simple terms."),
        ]
    if mode == "Teams & IT":
        return [
            ("💻 Give Terminal Reset Commands", "Give me the exact macOS and Windows terminal commands to clear cache and reset sign-in state."),
            ("🔐 Check Admin / Tenant Causes", "What Azure AD / Entra ID or Conditional Access policies could be causing this login block?"),
            ("📋 Quick Checklist Summary", "Summarize the fix into a 4-step troubleshooting checklist."),
        ]
    return [
        ("💡 Explain Simply with Example", "Explain this concept in simpler words with a clear real-world example."),
        ("🎯 Practice PYQ on This Topic", "Give me a Previous Year style MCQ on this exact topic and wait for my answer before revealing it."),
        ("📌 Key Exam Takeaways", "Give me bullet-point revision notes and common traps for exams on this topic."),
    ]


# ==============================================================================
# LEFT SIDEBAR (CHATGPT / CLAUDE THREADS + ACCOUNT)
# ==============================================================================

with st.sidebar:
    if st.button("✦ New Chat", type="primary", use_container_width=True):
        new_id = str(uuid.uuid4())[:8]
        st.session_state.threads[new_id] = {
            "title": "New Chat",
            "updated_at": datetime.now().isoformat(),
            "messages": [],
        }
        st.session_state.current_thread_id = new_id
        st.session_state.attached_docs = {}
        st.session_state.attached_imgs = {}
        st.session_state.side_scratchpad = ""
        save_user_threads(user_email, st.session_state.threads)
        st.rerun()

    st.markdown("##### Recent Chats")
    for tid in list(reversed(list(st.session_state.threads.keys()))):
        tdata = st.session_state.threads[tid]
        is_active = tid == st.session_state.current_thread_id
        c_title, c_del = st.columns([5, 1])
        label = f"▸ {tdata['title']}" if is_active else tdata["title"]
        if c_title.button(label, key=f"th_{tid}", use_container_width=True):
            st.session_state.current_thread_id = tid
            st.rerun()
        if len(st.session_state.threads) > 1:
            if c_del.button("✕", key=f"del_th_{tid}", help="Delete chat"):
                del st.session_state.threads[tid]
                if st.session_state.current_thread_id == tid:
                    st.session_state.current_thread_id = next(iter(st.session_state.threads))
                save_user_threads(user_email, st.session_state.threads)
                st.rerun()

    st.divider()
    st.caption(f"Signed in as **{current_user.get('name', user_email)}**")
    st.caption(f"`{user_email}`")
    if st.button("Sign Out", use_container_width=True):
        st.session_state.auth_user = None
        st.session_state.attached_docs = {}
        st.session_state.attached_imgs = {}
        st.rerun()

    with st.expander("🔐 Instructor Admin"):
        render_admin_roster_panel("sidebar")


# ==============================================================================
# MAIN INTERACTIVE CANVAS + SLIM VS CODE SIDE EDITOR
# ==============================================================================

if st.session_state.right_sidebar_open:
    main_col, right_col = st.columns([3.55, 1.05], gap="medium")
else:
    main_col = st.container()
    right_col = None

active_thread = st.session_state.threads[st.session_state.current_thread_id]
messages = active_thread["messages"]

# ------------------------------------------------------------------------------
# CENTER STAGE: INTERACTIVE CHATGPT / CLAUDE EXPERIENCE
# ------------------------------------------------------------------------------
with main_col:
    # Top Studio Status Header
    top_l, top_r = st.columns([5.8, 1.3])
    with top_l:
        ctx_count = len(st.session_state.attached_docs) + len(st.session_state.attached_imgs)
        ctx_badge = f" • {ctx_count} file(s) active" if ctx_count else ""
        st.markdown(
            f"""
            <div class="studio-topbar">
                <span class="topbar-label"><span class="status-dot"></span>AI Doubt Studio{ctx_badge}</span>
                <span class="topbar-pill">{st.session_state.chat_mode} • {st.session_state.model_choice}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_r:
        toggle_lbl = "✕ Hide Editor" if st.session_state.right_sidebar_open else "</> Side Editor"
        if st.button(toggle_lbl, use_container_width=True):
            st.session_state.right_sidebar_open = not st.session_state.right_sidebar_open
            st.rerun()

    # Active File Chips + Interactive Live Preview Drawer
    if st.session_state.attached_docs or st.session_state.attached_imgs:
        chip_cols = st.columns(min(4, len(st.session_state.attached_docs) + len(st.session_state.attached_imgs) + 1))
        col_idx = 0
        for fn in list(st.session_state.attached_docs.keys()):
            if chip_cols[col_idx % len(chip_cols)].button(f"📄 {fn} ✕", key=f"rm_doc_{fn}"):
                del st.session_state.attached_docs[fn]
                st.rerun()
            col_idx += 1
        for im in list(st.session_state.attached_imgs.keys())[:MAX_CHAT_IMAGES]:
            if chip_cols[col_idx % len(chip_cols)].button(f"🖼️ {im} ✕", key=f"rm_img_{im}"):
                del st.session_state.attached_imgs[im]
                st.rerun()
            col_idx += 1

        with st.expander("👁️ Interactive File & Live Render Inspector", expanded=False):
            if st.session_state.attached_docs:
                selected_preview = st.selectbox(
                    "Inspect attached file",
                    list(st.session_state.attached_docs.keys()),
                    label_visibility="collapsed",
                )
                doc_meta = st.session_state.attached_docs[selected_preview]
                if doc_meta.get("is_html"):
                    components.html(doc_meta["raw_text"], height=320, scrolling=True)
                elif doc_meta.get("df") is not None:
                    st.dataframe(doc_meta["df"], use_container_width=True, height=280)
                else:
                    st.code(doc_meta["raw_text"][:6000], line_numbers=True)
            if st.session_state.attached_imgs:
                st.image(
                    [v["bytes"] for v in list(st.session_state.attached_imgs.values())[:MAX_CHAT_IMAGES]],
                    caption=list(st.session_state.attached_imgs.keys())[:MAX_CHAT_IMAGES],
                    width=240,
                )

    # Empty State Welcome Screen
    if not messages:
        first_name = current_user.get("name", "there").split()[0]
        st.markdown(
            f"""
            <div class="hero-wrap">
                <div class="hero-badge">✦ Multimodal Doubt, Code &amp; Error Resolution Studio</div>
                <div class="hero-title">What are we solving today, {first_name}?</div>
                <div class="hero-sub">
                    Drop any file (HTML, PDF, Excel, CSV, DOCX, PBIX, logs), paste up to 5 screenshots (<b>Cmd + V</b>), or launch an interactive workflow below.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns(2, gap="medium")
        with p1:
            if st.button("📊 Fix Power BI DataFormat.Error\n\nDiagnose mixed column types, date locales & Power Query M", use_container_width=True):
                st.session_state.chat_mode = "Power BI & Data"
                st.session_state.queued_prompt = "I am getting a DataFormat.Error in Power BI / Power Query. Explain all common causes and give me step-by-step UI and Power Query M fixes."
                st.rerun()
            if st.button("💬 Fix Microsoft Teams Login Loop\n\nClear auth cache, resolve AADSTS codes & credential conflicts", use_container_width=True):
                st.session_state.chat_mode = "Teams & IT"
                st.session_state.queued_prompt = "Microsoft Teams is stuck in a login loop / showing a sign-in error. Give me exact troubleshooting steps for clearing cache, credentials, and authentication issues."
                st.rerun()
        with p2:
            if st.button("🌐 Debug HTML, CSS or Code File\n\nInspect tags, scripts & syntax line-by-line with live preview", use_container_width=True):
                st.session_state.chat_mode = "Code & HTML"
                st.session_state.queued_prompt = "Inspect my attached HTML or code file line by line, identify any broken tags, layout bugs, or syntax issues, and give me the clean working version."
                st.rerun()
            if st.button("🎯 Interactive PYQ Practice & Solver\n\nStep-by-step exam solutions, shortcuts & instant self-quiz", use_container_width=True):
                st.session_state.chat_mode = "General & PYQs"
                st.session_state.queued_prompt = "I want to solve and practice Previous Year Questions (PYQs). Give me a high-yield conceptual PYQ to solve or wait for me to paste/upload my question."
                st.rerun()

    # Render Conversation Stream
    for idx, msg in enumerate(messages):
        avatar = "🧑‍🎓" if msg["role"] == "user" else "✦"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg.get("images_bytes"):
                st.image(msg["images_bytes"], width=220)
            if msg.get("attachments"):
                pills = "".join(f'<span class="ctx-pill">📎 {a}</span>' for a in msg["attachments"])
                st.markdown(pills, unsafe_allow_html=True)
            if msg["role"] == "assistant" and msg.get("traces"):
                with st.status("Completed analysis", state="complete", expanded=False):
                    for step in msg["traces"]:
                        st.markdown(f"✓ {step}")
            st.markdown(msg["content"])

            # Interactive Action Bar on the Latest Assistant Response
            if msg["role"] == "assistant" and idx == len(messages) - 1:
                chips = get_smart_followup_chips(st.session_state.chat_mode)
                fc1, fc2, fc3, fc4 = st.columns([1.3, 1.3, 1.3, 0.85])
                if fc1.button(chips[0][0], key=f"fu_0_{idx}", use_container_width=True):
                    st.session_state.queued_prompt = chips[0][1]
                    st.rerun()
                if fc2.button(chips[1][0], key=f"fu_1_{idx}", use_container_width=True):
                    st.session_state.queued_prompt = chips[1][1]
                    st.rerun()
                if fc3.button(chips[2][0], key=f"fu_2_{idx}", use_container_width=True):
                    st.session_state.queued_prompt = chips[2][1]
                    st.rerun()
                fc4.download_button(
                    "📥 Save",
                    data=msg["content"],
                    file_name="doubt_solution.md",
                    key=f"dl_{idx}",
                    use_container_width=True,
                )

    # Interactive Controls Strip Above Bottom Chat Composer
    c_mode, c_style, c_model, c_clear = st.columns([1.25, 1.25, 1.3, 0.8])
    with c_mode:
        st.session_state.chat_mode = st.selectbox(
            "Mode",
            ["Auto", "General & PYQs", "Code & HTML", "Power BI & Data", "Teams & IT"],
            index=["Auto", "General & PYQs", "Code & HTML", "Power BI & Data", "Teams & IT"].index(st.session_state.chat_mode),
            label_visibility="collapsed",
        )
    with c_style:
        st.session_state.explain_style = st.selectbox(
            "Style",
            ["Balanced", "Step-by-Step Tutor", "Exam / PYQ Shortcut", "Senior Engineer Fix"],
            index=["Balanced", "Step-by-Step Tutor", "Exam / PYQ Shortcut", "Senior Engineer Fix"].index(st.session_state.explain_style),
            label_visibility="collapsed",
        )
    with c_model:
        st.session_state.model_choice = st.selectbox(
            "Model",
            ["Auto (Smart Route)", "Nemotron 3.5 Bolt", "Qwen 2.5 Coder"],
            index=["Auto (Smart Route)", "Nemotron 3.5 Bolt", "Qwen 2.5 Coder"].index(st.session_state.model_choice),
            label_visibility="collapsed",
        )
    with c_clear:
        if st.session_state.attached_docs or st.session_state.attached_imgs or st.session_state.side_scratchpad.strip():
            if st.button("Clear Files", use_container_width=True):
                st.session_state.attached_docs = {}
                st.session_state.attached_imgs = {}
                st.session_state.side_scratchpad = ""
                st.rerun()


# ------------------------------------------------------------------------------
# SLIM RIGHT SIDEBAR: DEDICATED VS CODE SIDE CODE & SCRATCHPAD EDITOR
# ------------------------------------------------------------------------------
if right_col is not None:
    with right_col:
        st.markdown('<div class="side-editor-hdr">&lt;/&gt; SIDE CODE &amp; FILE EDITOR</div>', unsafe_allow_html=True)

        # Active Context Pills (+ filename style from VS Code)
        ctx_pills = []
        for fn in st.session_state.attached_docs.keys():
            ctx_pills.append(f'<span class="ctx-pill">+ {fn}</span>')
        for im in list(st.session_state.attached_imgs.keys())[:MAX_CHAT_IMAGES]:
            ctx_pills.append(f'<span class="ctx-pill">🖼️ {im}</span>')
        if ctx_pills:
            st.markdown("".join(ctx_pills), unsafe_allow_html=True)

        side_text = st.text_area(
            "Side Editor Buffer",
            value=st.session_state.side_scratchpad,
            height=300,
            key="vsc_side_editor_box",
            placeholder="Paste HTML, Python, DAX/M formulas, SQL, or error logs here to debug side-by-side...",
            label_visibility="collapsed",
        )
        if side_text != st.session_state.side_scratchpad:
            st.session_state.side_scratchpad = side_text

        s_btn1, s_btn2 = st.columns([1.65, 1])
        if s_btn1.button("⚡ Debug / Solve Editor", type="primary", use_container_width=True):
            if st.session_state.side_scratchpad.strip():
                st.session_state.queued_prompt = "Inspect and solve the code, HTML, formula, or error inside my Side Code Editor."
                st.rerun()
            else:
                st.warning("Paste code or text first.")
        if s_btn2.button("Clear", key="vsc_clear_pad", use_container_width=True):
            st.session_state.side_scratchpad = ""
            st.rerun()

        st.markdown(
            '<div class="side-tip">💡 <b>Live Context Sync:</b> Anything you paste or edit here is automatically read by the AI when you send a message in the chat bar.</div>',
            unsafe_allow_html=True,
        )


# ==============================================================================
# BOTTOM STICKY CHAT COMPOSER (DARK GLASSMORPHIC + ALL FILES + 5 IMAGES)
# ==============================================================================

submission = st.chat_input(
    "Ask anything, drop any file (HTML, PDF, Excel, Code), or paste up to 5 screenshots (Cmd + V)...",
    accept_file="multiple",
)

incoming_text = None
newly_attached_names = []

if st.session_state.queued_prompt:
    incoming_text = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
elif submission:
    raw_txt = (submission.text or "").strip()
    raw_files = submission.files or []
    if raw_files:
        newly_attached_names = ingest_chat_attachments(raw_files)
    if raw_txt or newly_attached_names:
        incoming_text = (
            raw_txt
            if raw_txt
            else f"Analyze {', '.join(newly_attached_names)} and solve all doubts or errors shown."
        )

if incoming_text:
    if not messages:
        clean_title = incoming_text.replace("\n", " ").strip()
        active_thread["title"] = (clean_title[:34] + "...") if len(clean_title) > 34 else clean_title
    active_thread["updated_at"] = datetime.now().isoformat()

    active_imgs = list(st.session_state.attached_imgs.items())[:MAX_CHAT_IMAGES]
    imgs_bytes = [item[1]["bytes"] for item in active_imgs]
    imgs_uris = [
        f"data:{item[1]['mime']};base64,{base64.b64encode(item[1]['bytes']).decode('utf-8')}"
        for item in active_imgs
    ]

    user_msg = {
        "role": "user",
        "content": incoming_text,
        "images_bytes": imgs_bytes,
        "attachments": newly_attached_names,
    }
    messages.append(user_msg)

    with main_col:
        with st.chat_message("user", avatar="🧑‍🎓"):
            if imgs_bytes:
                st.image(imgs_bytes, width=220)
            if newly_attached_names:
                pills = "".join(f'<span class="ctx-pill">📎 {a}</span>' for a in newly_attached_names)
                st.markdown(pills, unsafe_allow_html=True)
            st.markdown(incoming_text)

        recent_history = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in messages[-8:-1]
        )

        effective_mode = (
            f"{st.session_state.chat_mode} (Response Style: {st.session_state.explain_style})"
            if st.session_state.explain_style != "Balanced"
            else st.session_state.chat_mode
        )

        state_payload = {
            "question": incoming_text,
            "mode": effective_mode,
            "model_choice": st.session_state.model_choice,
            "file_context": get_combined_file_context(),
            "image_data": imgs_uris,
            "chat_history": recent_history,
            "route": "universal_solver",
            "selected_model": "",
            "trace_steps": [],
            "answer": "",
        }

        with st.chat_message("assistant", avatar="✦"):
            with st.status("Thinking & routing...", expanded=True) as status_box:
                prep = route_and_prepare(state_payload)
                state_payload.update(prep)
                for step in prep["trace_steps"]:
                    st.markdown(f"✓ {step}")
                status_box.update(label="Completed analysis", state="complete", expanded=False)

            llm_to_use = coder_llm if state_payload["selected_model"] == CODER_MODEL else general_llm
            llm_messages = build_llm_messages(state_payload)
            full_answer = st.write_stream(stream_clean_tokens(llm_to_use, llm_messages))

    messages.append(
        {
            "role": "assistant",
            "content": full_answer,
            "traces": state_payload["trace_steps"],
        }
    )
    save_user_threads(user_email, st.session_state.threads)
    st.rerun()