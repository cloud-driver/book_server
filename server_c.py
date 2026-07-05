import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# ──────────────────────────────────────────
#  環境變數
# ──────────────────────────────────────────
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", str(BASE_DIR / "data" / "yuejing_ai.db")))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
TTS_API_URL = os.environ.get("TTS_API_URL", "http://127.0.0.1:9880/")
REF_WAV_PATH = os.environ.get("REF_WAV_PATH", "")
PROMPT_TEXT = os.environ.get("TTS_PROMPT", "")
PROMPT_LANG = os.environ.get("TTS_PROMPT_LANG", "zh")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
SESSION_DAYS = max(1, int(os.environ.get("SESSION_DAYS", "30")))

# ──────────────────────────────────────────
#  In-memory Store（生成工作佇列；登入與使用者資料皆寫入 SQLite）
# ──────────────────────────────────────────
tasks_db: Dict[str, dict] = {}
pending_queue: List[str] = []
_books_cache: list = []

# ──────────────────────────────────────────
#  SQLite schema migration
#
#  未來要增加真正的資料欄位時，請新增 migration_xxx 函式與版本號，
#  不要直接在正式資料庫手動 ALTER TABLE。
#  但大部分個人化功能可先放在 users.profile_json、users.settings_json
#  或 user_feature_data，避免每次新功能都必須改表。
# ──────────────────────────────────────────
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def migration_001_initial_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            username_normalized TEXT NOT NULL UNIQUE,
            email TEXT,
            email_normalized TEXT UNIQUE,
            password_hash TEXT NOT NULL,
            display_name TEXT NOT NULL,
            profile_json TEXT NOT NULL DEFAULT '{}',
            settings_json TEXT NOT NULL DEFAULT '{}',
            role TEXT NOT NULL DEFAULT 'user',
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_login_at TEXT,
            CHECK (role IN ('user', 'admin')),
            CHECK (status IN ('active', 'disabled'))
        );

        CREATE TABLE IF NOT EXISTS auth_sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            revoked_at TEXT,
            user_agent TEXT,
            ip_address TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_auth_sessions_user_id
            ON auth_sessions(user_id);
        CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires_at
            ON auth_sessions(expires_at);

        -- 為尚未定型的個人化功能保留的通用資料表。
        -- 例如：namespace='reading', key='recommendation_preferences'
        CREATE TABLE IF NOT EXISTS user_feature_data (
            user_id TEXT NOT NULL,
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            value_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, namespace, key),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """
    )

def migration_002_reader_foundation(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS books (
            book_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            cover_url TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            emotion_tags_json TEXT NOT NULL DEFAULT '[]',
            content_access TEXT NOT NULL DEFAULT 'metadata_only',
            content_license_note TEXT NOT NULL DEFAULT '',
            is_active INTEGER NOT NULL DEFAULT 1,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            CHECK (content_access IN ('metadata_only', 'excerpt', 'full')),
            CHECK (is_active IN (0, 1))
        );

        CREATE TABLE IF NOT EXISTS book_tags (
            book_id TEXT NOT NULL,
            tag TEXT NOT NULL,
            tag_type TEXT NOT NULL DEFAULT 'emotion',
            PRIMARY KEY (book_id, tag, tag_type),
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS book_excerpts (
            id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            chapter_id TEXT NOT NULL,
            chapter_title TEXT NOT NULL,
            content TEXT NOT NULL,
            sort_order INTEGER NOT NULL DEFAULT 0,
            usable_for_ai INTEGER NOT NULL DEFAULT 0,
            license_note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (book_id, chapter_id),
            CHECK (usable_for_ai IN (0, 1)),
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS book_assets (
            id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            source_url TEXT,
            local_path TEXT,
            license_note TEXT NOT NULL DEFAULT '',
            sort_order INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_library (
            user_id TEXT NOT NULL,
            book_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'saved',
            is_favorite INTEGER NOT NULL DEFAULT 0,
            added_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, book_id),
            CHECK (status IN ('saved', 'reading', 'completed', 'hidden')),
            CHECK (is_favorite IN (0, 1)),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS reading_progress (
            user_id TEXT NOT NULL,
            book_id TEXT NOT NULL,
            chapter_id TEXT,
            position_key TEXT,
            position_offset INTEGER NOT NULL DEFAULT 0,
            progress_percent REAL NOT NULL DEFAULT 0,
            effective_read_seconds INTEGER NOT NULL DEFAULT 0,
            last_read_at TEXT,
            completed_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, book_id),
            CHECK (progress_percent >= 0 AND progress_percent <= 100),
            CHECK (effective_read_seconds >= 0),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_events (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            book_id TEXT,
            event_type TEXT NOT NULL,
            context_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_book_excerpts_book_sort
            ON book_excerpts(book_id, sort_order);

        CREATE INDEX IF NOT EXISTS idx_book_tags_tag
            ON book_tags(tag);

        CREATE INDEX IF NOT EXISTS idx_reading_progress_last_read
            ON reading_progress(user_id, last_read_at DESC);

        CREATE INDEX IF NOT EXISTS idx_user_events_user_created
            ON user_events(user_id, created_at DESC);

        CREATE INDEX IF NOT EXISTS idx_user_events_book_type_created
            ON user_events(book_id, event_type, created_at DESC);
        """
    )

MIGRATIONS = [
    (1, "initial_auth_and_personalization_schema", migration_001_initial_schema),
    (2, "reader_catalog_library_progress", migration_002_reader_foundation),
]


def get_db() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def run_migrations() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        applied = {
            row["version"]
            for row in conn.execute("SELECT version FROM schema_migrations")
        }
        for version, name, migration in MIGRATIONS:
            if version in applied:
                continue
            migration(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, utc_now()),
            )
        conn.commit()

def sync_catalog_from_mock_database() -> int:
    source = BASE_DIR / "mock_database.json"

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[Catalog] 無法讀取 mock_database.json：{exc}")
        return 0

    raw_books = payload.get("books", [])
    if not isinstance(raw_books, list):
        return 0

    now = utc_now()
    count = 0

    with get_db() as conn:
        for raw in raw_books:
            if not isinstance(raw, dict):
                continue

            book_id = str(raw.get("book_id") or "").strip()
            if not book_id:
                continue

            raw_tags = raw.get("emotion_tags", [])
            tags = [
                str(tag).strip()
                for tag in raw_tags
                if str(tag).strip()
            ] if isinstance(raw_tags, list) else []

            conn.execute(
                """
                INSERT INTO books (
                    book_id, title, author, summary, cover_url, category,
                    emotion_tags_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(book_id) DO UPDATE SET
                    title = excluded.title,
                    author = excluded.author,
                    summary = excluded.summary,
                    cover_url = excluded.cover_url,
                    category = excluded.category,
                    emotion_tags_json = excluded.emotion_tags_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    book_id,
                    str(raw.get("title") or "未命名書籍"),
                    str(raw.get("author") or ""),
                    str(raw.get("summary") or ""),
                    str(raw.get("cover_url") or ""),
                    str(raw.get("category") or ""),
                    json.dumps(tags, ensure_ascii=False),
                    json.dumps({"catalog_source": "mock_database.json"}, ensure_ascii=False),
                    now,
                    now,
                ),
            )

            conn.execute(
                "DELETE FROM book_tags WHERE book_id = ? AND tag_type = 'emotion'",
                (book_id,),
            )

            conn.executemany(
                """
                INSERT INTO book_tags (book_id, tag, tag_type)
                VALUES (?, ?, 'emotion')
                """,
                [(book_id, tag) for tag in tags],
            )

            count += 1

        conn.commit()

    print(f"[Catalog] 已同步 {count} 本書籍 metadata")
    return count


def seed_original_reader_content() -> None:
    now = utc_now()

    book = {
        "book_id": "yuejing_original_001",
        "title": "在留白裡重新開始",
        "author": "閱境 AI 團隊",
        "summary": "供閱讀器、AI 速答、Ask AI 與筆記功能展示使用的原創內容。",
        "cover_url": "",
        "category": "原創示範內容",
        "tags": ["原創內容", "閱讀理解", "自我整理"],
    }

    chapters = [
        {
            "id": "chapter_01",
            "title": "第一章：先讓自己停一下",
            "sort_order": 1,
            "content": (
                "有些時候，人不是不知道下一步該做什麼，而是太急著要求自己立刻做對。"
                "當腦中同時塞滿選擇、期待與比較時，最需要的未必是一個更快的答案，"
                "而是一段允許自己暫停的空白。留白不是逃避，它讓我們重新看見真正重要的事情。"
            ),
        },
        {
            "id": "chapter_02",
            "title": "第二章：把困難拆小",
            "sort_order": 2,
            "content": (
                "改變通常不是從巨大決心開始，而是從一個小到不必鼓起勇氣的行動開始。"
                "當目標太龐大，人會先看見距離；當行動被拆成今天能完成的一步，"
                "注意力才有機會回到自己能掌握的地方。"
            ),
        },
    ]

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO books (
                book_id, title, author, summary, cover_url, category,
                emotion_tags_json, content_access, content_license_note,
                is_active, metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'excerpt', ?, 1, ?, ?, ?)
            ON CONFLICT(book_id) DO UPDATE SET
                title = excluded.title,
                author = excluded.author,
                summary = excluded.summary,
                category = excluded.category,
                emotion_tags_json = excluded.emotion_tags_json,
                content_access = excluded.content_access,
                content_license_note = excluded.content_license_note,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                book["book_id"],
                book["title"],
                book["author"],
                book["summary"],
                book["cover_url"],
                book["category"],
                json.dumps(book["tags"], ensure_ascii=False),
                "閱境 AI 團隊原創展示內容；可用於 AI 速答與 Ask AI。",
                json.dumps({"catalog_source": "original_demo"}, ensure_ascii=False),
                now,
                now,
            ),
        )

        conn.execute(
            "DELETE FROM book_tags WHERE book_id = ?",
            (book["book_id"],),
        )

        conn.executemany(
            """
            INSERT INTO book_tags (book_id, tag, tag_type)
            VALUES (?, ?, 'topic')
            """,
            [(book["book_id"], tag) for tag in book["tags"]],
        )

        for chapter in chapters:
            conn.execute(
                """
                INSERT INTO book_excerpts (
                    id, book_id, chapter_id, chapter_title, content, sort_order,
                    usable_for_ai, license_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(book_id, chapter_id) DO UPDATE SET
                    chapter_title = excluded.chapter_title,
                    content = excluded.content,
                    sort_order = excluded.sort_order,
                    usable_for_ai = excluded.usable_for_ai,
                    license_note = excluded.license_note,
                    updated_at = excluded.updated_at
                """,
                (
                    f"{book['book_id']}__{chapter['id']}",
                    book["book_id"],
                    chapter["id"],
                    chapter["title"],
                    chapter["content"],
                    chapter["sort_order"],
                    "閱境 AI 團隊原創展示內容。",
                    now,
                    now,
                ),
            )

        conn.commit()

# ──────────────────────────────────────────
#  Password and token helpers
#
#  使用 stdlib 的 scrypt：不需額外 bcrypt 套件，且密碼不會以明碼存放。
#  Token 只會回傳給瀏覽器一次；資料庫僅保存 SHA-256 雜湊。
# ──────────────────────────────────────────
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
PASSWORD_HASH_BYTES = 64
TOKEN_BYTES = 48
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
FEATURE_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=PASSWORD_HASH_BYTES,
    )
    return "scrypt${}${}${}${}${}".format(
        SCRYPT_N,
        SCRYPT_R,
        SCRYPT_P,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, n, r, p, salt_b64, digest_b64 = encoded.split("$")
        if algorithm != "scrypt":
            return False
        expected = base64.urlsafe_b64decode(digest_b64.encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.urlsafe_b64decode(salt_b64.encode("ascii")),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
        return secrets.compare_digest(actual, expected)
    except (ValueError, TypeError, UnicodeError):
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def validate_registration(username: str, password: str, display_name: str, email: Optional[str]) -> tuple[str, str, str, Optional[str]]:
    username = username.strip()
    username_normalized = username.casefold()
    display_name = display_name.strip()
    email_normalized = email.strip().casefold() if email and email.strip() else None

    if not USERNAME_PATTERN.fullmatch(username):
        raise HTTPException(
            status_code=422,
            detail="帳號限 3–32 字元，可使用英文字母、數字、底線、連字號與句點。",
        )
    if not 8 <= len(password) <= 128:
        raise HTTPException(status_code=422, detail="密碼長度需介於 8 到 128 字元。")
    if not 1 <= len(display_name) <= 40:
        raise HTTPException(status_code=422, detail="顯示名稱長度需介於 1 到 40 字元。")
    if email_normalized and ("@" not in email_normalized or len(email_normalized) > 254):
        raise HTTPException(status_code=422, detail="Email 格式不正確。")
    return username, username_normalized, display_name, email_normalized


def parse_json_object(value: Optional[str]) -> dict:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def ensure_json_size(value: Any, label: str = "資料") -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail=f"{label}必須可轉換為 JSON。")
    if len(encoded.encode("utf-8")) > 64 * 1024:
        raise HTTPException(status_code=413, detail=f"{label}不可超過 64 KB。")
    return encoded


def deep_merge(existing: dict, update: dict) -> dict:
    merged = dict(existing)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def serialize_user(row: Union[sqlite3.Row, dict]) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "display_name": row["display_name"],
        "profile": parse_json_object(row["profile_json"]),
        "settings": parse_json_object(row["settings_json"]),
        "role": row["role"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def create_session(conn: sqlite3.Connection, user_id: str, request: Request) -> tuple[str, str]:
    token = secrets.token_urlsafe(TOKEN_BYTES)
    expires_at = (datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)).isoformat()
    now = utc_now()
    user_agent = (request.headers.get("user-agent") or "")[:512]
    ip_address = (request.client.host if request.client else "")[:128]
    conn.execute(
        """
        INSERT INTO auth_sessions
            (id, user_id, token_hash, created_at, expires_at, last_seen_at, user_agent, ip_address)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (str(uuid.uuid4()), user_id, hash_token(token), now, expires_at, now, user_agent, ip_address),
    )
    return token, expires_at


def extract_bearer_token(authorization: str = Header(default="")) -> str:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="請先登入。")
    return token.strip()


def require_current_user(token: str = Depends(extract_bearer_token)) -> dict:
    now = utc_now()
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT u.*, s.id AS session_id
            FROM auth_sessions AS s
            JOIN users AS u ON u.id = s.user_id
            WHERE s.token_hash = ?
              AND s.revoked_at IS NULL
              AND s.expires_at > ?
              AND u.status = 'active'
            """,
            (hash_token(token), now),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="登入狀態已失效，請重新登入。")
        conn.execute("UPDATE auth_sessions SET last_seen_at = ? WHERE id = ?", (now, row["session_id"]))
        conn.commit()
        return {**serialize_user(row), "_session_id": row["session_id"]}


def public_user(current_user: dict) -> dict:
    return {key: value for key, value in current_user.items() if not key.startswith("_")}


def build_personalization_context(user: dict) -> str:
    profile = user.get("profile") or {}
    settings = user.get("settings") or {}
    if not profile and not settings:
        return "使用者尚未設定額外個人化偏好。"
    profile_text = json.dumps(profile, ensure_ascii=False, separators=(",", ":"))
    settings_text = json.dumps(settings, ensure_ascii=False, separators=(",", ":"))
    return f"使用者顯示名稱：{user['display_name']}\n個人檔案：{profile_text}\n偏好設定：{settings_text}"


# ──────────────────────────────────────────
#  Lifespan（啟動時執行 migration、快取書單）
# ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _books_cache
    run_migrations()
    sync_catalog_from_mock_database()
    seed_original_reader_content()

    print(f"[Startup] SQLite ready: {DATABASE_PATH}")
    try:
        with open(BASE_DIR / "mock_database.json", "r", encoding="utf-8") as f:
            _books_cache = json.load(f).get("books", [])
        print(f"[Startup] 書單載入完成，共 {len(_books_cache)} 本書")
    except FileNotFoundError:
        print("[Startup] ⚠️  找不到 mock_database.json，書單為空")
    yield
    print("[Shutdown] 伺服器關閉")


# ──────────────────────────────────────────
#  Rate Limiter / App
# ──────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="閱境 AI Backend", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    # 前端使用 Authorization: Bearer，不需要跨站 Cookie。
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────
#  Pydantic Models
# ──────────────────────────────────────────
class RegisterRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=128)
    display_name: Optional[str] = Field(default=None, max_length=40)
    email: Optional[str] = Field(default=None, max_length=254)


class LoginRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=128)


class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=40)
    profile: Optional[dict] = None
    settings: Optional[dict] = None


class FeatureDataRequest(BaseModel):
    value: Any


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list = Field(default_factory=list)


class BookCommentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    mood: str = Field(default="", max_length=50)


class StoryRequest(BaseModel):
    summary: str = Field(max_length=10000)
    style: str = Field(default="watercolor style", max_length=1000)
    negative_prompt: str = Field(default="", max_length=1000)


class WorkerResult(BaseModel):
    task_id: str
    manifest: dict
    audio_base64: str


# ──────────────────────────────────────────
#  Core Helpers
# ──────────────────────────────────────────
def load_books() -> list:
    """回傳快取的書單，若快取為空則嘗試重新讀檔。"""
    if _books_cache:
        return _books_cache
    try:
        with open(BASE_DIR / "mock_database.json", "r", encoding="utf-8") as f:
            return json.load(f).get("books", [])
    except Exception:
        return []


def parse_llm_json(raw: str) -> dict:
    """清理 LLM 回傳的字串並解析為 dict。"""
    raw = raw.strip()
    for marker in ("```json", "```"):
        if raw.startswith(marker):
            raw = raw[len(marker):]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM 回傳無法解析為 JSON，原始內容（前200字）：{raw[:200]}")


async def call_llm(prompt: str, use_json: bool = False) -> str:
    payload: dict = {"model": MODEL_NAME, "prompt": prompt, "stream": False}
    if use_json:
        payload["format"] = "json"
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


async def call_tts(text: str) -> str:
    """TTS 失敗時靜默回傳空字串，不影響主要流程。"""
    if not text or not REF_WAV_PATH:
        return ""
    try:
        params = {
            "refer_wav_path": REF_WAV_PATH,
            "prompt_text": PROMPT_TEXT,
            "prompt_language": PROMPT_LANG,
            "text": text,
            "text_language": "zh",
        }
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(TTS_API_URL, params=params)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode("utf-8")
    except Exception as exc:
        print(f"[TTS Error] {exc}")
        return ""


def build_books_context(books: list) -> str:
    return "\n".join(
        f"ID:{b.get('book_id', '')}, 書名:{b.get('title', '')}, "
        f"標籤:{', '.join(b.get('emotion_tags', []))}, 簡介:{b.get('summary', '')}"
        for b in books
    )


MAX_HISTORY = 10


# ──────────────────────────────────────────
#  Health / Auth
# ──────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "books_loaded": len(_books_cache),
        "pending_tasks": len(pending_queue),
        "total_tasks": len(tasks_db),
        "database": str(DATABASE_PATH),
    }


@app.post("/api/auth/register", status_code=201)
@limiter.limit("5/minute")
async def register(request: Request, req: RegisterRequest):
    display_name = req.display_name or req.username
    username, username_normalized, display_name, email_normalized = validate_registration(
        req.username, req.password, display_name, req.email
    )
    now = utc_now()
    user_id = str(uuid.uuid4())

    with get_db() as conn:
        try:
            conn.execute(
                """
                INSERT INTO users (
                    id, username, username_normalized, email, email_normalized,
                    password_hash, display_name, created_at, updated_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    username,
                    username_normalized,
                    req.email.strip() if req.email and req.email.strip() else None,
                    email_normalized,
                    hash_password(req.password),
                    display_name,
                    now,
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="此帳號或 Email 已被使用。")

        token, expires_at = create_session(conn, user_id, request)
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        conn.commit()

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": serialize_user(row),
    }


@app.post("/api/auth/login")
@limiter.limit("10/minute")
async def login(request: Request, req: LoginRequest):
    username_normalized = req.username.strip().casefold()
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username_normalized = ?", (username_normalized,)
        ).fetchone()
        if not row or row["status"] != "active" or not verify_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="帳號或密碼錯誤。")

        now = utc_now()
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ? OR revoked_at IS NOT NULL", (now,))
        conn.execute(
            "UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?",
            (now, now, row["id"]),
        )
        token, expires_at = create_session(conn, row["id"], request)
        updated_row = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
        conn.commit()

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": serialize_user(updated_row),
    }


@app.get("/api/auth/me")
async def get_me(current_user: dict = Depends(require_current_user)):
    return {"user": public_user(current_user)}


@app.post("/api/auth/logout", status_code=204)
async def logout(current_user: dict = Depends(require_current_user)):
    with get_db() as conn:
        conn.execute(
            "UPDATE auth_sessions SET revoked_at = ? WHERE id = ?",
            (utc_now(), current_user["_session_id"]),
        )
        conn.commit()


@app.patch("/api/auth/me")
async def update_me(req: ProfileUpdateRequest, current_user: dict = Depends(require_current_user)):
    display_name = current_user["display_name"]
    if req.display_name is not None:
        display_name = req.display_name.strip()
        if not 1 <= len(display_name) <= 40:
            raise HTTPException(status_code=422, detail="顯示名稱長度需介於 1 到 40 字元。")

    profile = current_user["profile"]
    settings = current_user["settings"]
    if req.profile is not None:
        profile = deep_merge(profile, req.profile)
    if req.settings is not None:
        settings = deep_merge(settings, req.settings)

    profile_json = ensure_json_size(profile, "個人資料")
    settings_json = ensure_json_size(settings, "偏好設定")
    now = utc_now()

    with get_db() as conn:
        conn.execute(
            """
            UPDATE users
            SET display_name = ?, profile_json = ?, settings_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (display_name, profile_json, settings_json, now, current_user["id"]),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (current_user["id"],)).fetchone()
        conn.commit()

    return {"user": serialize_user(row)}


@app.put("/api/me/data/{namespace}/{key}")
async def put_feature_data(
    namespace: str,
    key: str,
    req: FeatureDataRequest,
    current_user: dict = Depends(require_current_user),
):
    if not FEATURE_KEY_PATTERN.fullmatch(namespace) or not FEATURE_KEY_PATTERN.fullmatch(key):
        raise HTTPException(status_code=422, detail="namespace 與 key 僅可使用英數、底線、連字號與句點，最多 64 字元。")
    value_json = ensure_json_size(req.value, "功能資料")
    now = utc_now()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO user_feature_data (user_id, namespace, key, value_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, namespace, key)
            DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (current_user["id"], namespace, key, value_json, now, now),
        )
        conn.commit()
    return {"namespace": namespace, "key": key, "value": req.value, "updated_at": now}


@app.get("/api/me/data/{namespace}/{key}")
async def get_feature_data(
    namespace: str,
    key: str,
    current_user: dict = Depends(require_current_user),
):
    if not FEATURE_KEY_PATTERN.fullmatch(namespace) or not FEATURE_KEY_PATTERN.fullmatch(key):
        raise HTTPException(status_code=422, detail="namespace 與 key 僅可使用英數、底線、連字號與句點，最多 64 字元。")
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT value_json, updated_at FROM user_feature_data
            WHERE user_id = ? AND namespace = ? AND key = ?
            """,
            (current_user["id"], namespace, key),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="找不到功能資料。")
    try:
        value = json.loads(row["value_json"])
    except json.JSONDecodeError:
        value = None
    return {"namespace": namespace, "key": key, "value": value, "updated_at": row["updated_at"]}


# ──────────────────────────────────────────
#  Books
# ──────────────────────────────────────────
@app.get("/api/books")
async def get_books():
    return load_books()


# ──────────────────────────────────────────
#  Chat
# ──────────────────────────────────────────
@app.post("/api/chat")
@limiter.limit("15/minute")
async def chat(request: Request, req: ChatRequest, current_user: dict = Depends(require_current_user)):
    books = load_books()
    books_context = build_books_context(books)
    personalization_context = build_personalization_context(current_user)

    system_prompt = f"""你是一個親切、溫暖且充滿同理心的 Live2D 虛擬選書助手。
你的任務是透過自然的對話，了解使用者的當下心情與閱讀偏好，並推薦一本最適合的書。
1. 保持溫柔與好奇：不要像機器人般生硬地提問，也不要連珠炮似地追問。
2. 軟性引導：當使用者不知道看什麼時，可以給予 2 到 3 個模糊的方向讓他們挑選。
3. 一次只問一個問題：讓對話保持輕鬆無壓力的節奏。
4. 傾聽與共情：在提問或推薦前，先簡短且真誠地同理使用者的狀態。
5. 可以參考個人化資料，但不可主動揭露或臆測使用者未提到的私人資訊。
如果你覺得已經掌握了足夠的資訊，請從以下書單挑選最適合的一本進行推薦。
使用者個人化資料：
{personalization_context}
書單：
{books_context}
請務必只回傳 JSON 格式，格式如下：
{{
    "action": "ask" 或 "recommend",
    "dialogue": "你要對使用者說的話。如果是 ask，請溫和地引導；如果是 recommend，請說明推薦這本書的原因。",
    "book_id": "如果 action 是 recommend，填入書本 ID；如果 action 是 ask，填入空字串",
    "mood": "根據對話，用 2 到 4 個中文字描述使用者目前的心情狀態，例如：焦慮、低落、想放鬆、充滿幹勁。如果尚未判斷出心情則填入空字串"
}}
"""

    trimmed_history = req.history[-(MAX_HISTORY * 2):]
    prompt_text = f"System: {system_prompt}\n"
    for msg in trimmed_history:
        sender = msg.get("sender", "") if isinstance(msg, dict) else ""
        text = msg.get("text", "") if isinstance(msg, dict) else ""
        role = "User" if sender == "user" else "Assistant"
        prompt_text += f"{role}: {text}\n"
    prompt_text += f"User: {req.message}\nAssistant: "

    try:
        raw = await call_llm(prompt_text, use_json=True)
        llm_resp = parse_llm_json(raw)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"LLM 回傳格式錯誤：{exc}")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM 服務無法連線：{exc}")

    action = llm_resp.get("action", "ask")
    dialogue = llm_resp.get("dialogue", "抱歉，我現在無法回答。")
    book_id = llm_resp.get("book_id", "")
    mood = llm_resp.get("mood", "")

    cover_url = ""
    if action == "recommend" and book_id:
        for book in books:
            if book.get("book_id") == book_id:
                cover_url = book.get("cover_url", "")
                break

    audio_base64 = await call_tts(dialogue)
    return {
        "action": action,
        "dialogue": dialogue,
        "book_id": book_id,
        "cover_url": cover_url,
        "mood": mood,
        "audio_base64": audio_base64,
    }


# ──────────────────────────────────────────
#  Book Comment
# ──────────────────────────────────────────
@app.post("/api/book_comment")
@limiter.limit("20/minute")
async def book_comment(
    request: Request,
    req: BookCommentRequest,
    current_user: dict = Depends(require_current_user),
):
    mood_hint = f"使用者目前的心情是「{req.mood}」，" if req.mood else ""
    prompt = (
        f"你是一個溫柔的選書助手。{mood_hint}"
        f"使用者剛剛點擊了《{req.title}》這本書。"
        "請用一句話（20字以內），以溫暖親切的語氣，鼓勵他去看這本書的詳細介紹。"
        "只回傳那一句話，不要加任何標點符號以外的內容。"
    )
    try:
        dialogue = (await call_llm(prompt)).strip('"').strip("'")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM 服務無法連線：{exc}")

    audio_base64 = await call_tts(dialogue)
    return {"dialogue": dialogue, "audio_base64": audio_base64}


# ──────────────────────────────────────────
#  Storybook Generation
# ──────────────────────────────────────────
@app.post("/api/generate")
@limiter.limit("5/minute")
async def create_task(
    request: Request,
    req: StoryRequest,
    current_user: dict = Depends(require_current_user),
):
    task_id = str(uuid.uuid4())
    tasks_db[task_id] = {
        "task_id": task_id,
        "owner_user_id": current_user["id"],
        "status": "pending",
        "params": {
            "summary": req.summary,
            "style": req.style,
            "negative_prompt": req.negative_prompt,
        },
        "result": None,
    }
    pending_queue.append(task_id)
    return {"task_id": task_id, "status": "pending"}


@app.get("/api/status/{task_id}")
async def get_status(task_id: str, current_user: dict = Depends(require_current_user)):
    task = tasks_db.get(task_id)
    if not task or task.get("owner_user_id") != current_user["id"]:
        # 不洩漏任務是否存在與其擁有者。
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "completed":
        return {"task_id": task_id, "status": task["status"]}
    return {
        "task_id": task_id,
        "status": task["status"],
        "result": task["result"],
    }


# ──────────────────────────────────────────
#  Worker API
# ──────────────────────────────────────────
@app.get("/api/worker/get_task")
async def worker_get_task(x_worker_secret: str = Header(default="")):
    if WORKER_SECRET and x_worker_secret != WORKER_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not pending_queue:
        return {"task_id": None}
    task_id = pending_queue.pop(0)
    tasks_db[task_id]["status"] = "processing"
    return tasks_db[task_id]


@app.post("/api/worker/submit_result")
async def worker_submit_result(result: WorkerResult, x_worker_secret: str = Header(default="")):
    if WORKER_SECRET and x_worker_secret != WORKER_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if result.task_id not in tasks_db:
        raise HTTPException(status_code=404, detail="Task not found")
    tasks_db[result.task_id]["status"] = "completed"
    tasks_db[result.task_id]["result"] = {
        "manifest": result.manifest,
        "audio_base64": result.audio_base64,
    }
    return {"success": True}


# ──────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    # 此檔案名稱是 server_c.py；若你自行改名，請同步修改這個 import string。
    uvicorn.run("server_c:app", host="0.0.0.0", port=8000, reload=True)
