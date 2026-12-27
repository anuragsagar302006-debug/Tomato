"""SQLite persistence for Tomato.

SQLite remains the platform's local backend. API key verifiers are SHA-256
digests; the legacy ``key`` column is retained as nullable compatibility
metadata, but new credentials are never stored there.
"""

import hashlib
import math
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tomato.db"
DB_PATH = Path(os.environ.get("DB_PATH", _DEFAULT_DB_PATH))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
lock = threading.RLock()
_SQLITE_SYNCHRONOUS = os.getenv("TOMATO_SQLITE_SYNCHRONOUS", "NORMAL").upper()
if _SQLITE_SYNCHRONOUS not in {"FULL", "NORMAL", "EXTRA"}:
    raise RuntimeError("TOMATO_SQLITE_SYNCHRONOUS must be FULL, NORMAL, or EXTRA")


def hash_api_key(api_key: str) -> str:
    """Return the canonical SHA-256 verifier for an API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class _TomatoConnection(sqlite3.Connection):
    """Preserve legacy main.py SQL while ensuring it cannot persist plaintext."""

    _legacy_insert = re.compile(
        r"^(\s*INSERT\s+INTO\s+api_keys\s*)"
        r"\(\s*key\s*,\s*team_id\s*\)"
        r"(\s*VALUES\s*\(\s*\?\s*,\s*\?\s*\))",
        re.IGNORECASE,
    )
    _legacy_lookup = re.compile(r"\bk\.key\s*=\s*\?", re.IGNORECASE)

    def execute(self, sql, parameters=(), /):
        match = self._legacy_insert.search(sql)
        if match and isinstance(parameters, (tuple, list)) and len(parameters) == 2:
            raw_key = str(parameters[0])
            sql = (
                sql[:match.start()]
                + match.group(1)
                + "(key_hash, team_id, key_id, key_prefix) "
                + "VALUES(?,?,?,?)"
                + sql[match.end():]
            )
            parameters = (
                hash_api_key(raw_key), parameters[1], uuid.uuid4().hex, raw_key[:12]
            )
        else:
            matches = list(self._legacy_lookup.finditer(sql))
            if matches and isinstance(parameters, (tuple, list)):
                # The current legacy lookup has one parameter. This also
                # handles additional bound values before the key comparison.
                for found in reversed(matches):
                    index = sql[:found.start()].count("?")
                    if index < len(parameters):
                        sql = (
                            sql[:found.start()]
                            + "k.key_hash=?"
                            + sql[found.end():]
                        )
                        values = list(parameters)
                        values[index] = hash_api_key(str(values[index]))
                        parameters = tuple(values)
        return super().execute(sql, parameters)


def connect():
    """Open a configured SQLite connection; ``DB_PATH`` may be overridden."""
    path = Path(os.environ.get("DB_PATH", DB_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(
        str(path), timeout=30, factory=_TomatoConnection,
        isolation_level="DEFERRED",
    )
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute(f"PRAGMA synchronous = {_SQLITE_SYNCHRONOUS}")
    return con


def _columns(con, table: str) -> set[str]:
    return {row["name"] for row in con.execute(f"PRAGMA table_info({table})")}


def _ensure_column(con, table: str, name: str, declaration: str):
    if name not in _columns(con, table):
        con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _create_api_keys_table(con, name="api_keys"):
    con.execute(f"""
        CREATE TABLE {name} (
            key_hash TEXT PRIMARY KEY,
            key TEXT UNIQUE,
            key_id TEXT NOT NULL UNIQUE,
            key_prefix TEXT NOT NULL DEFAULT '',
            team_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            revoked_at TEXT,
            FOREIGN KEY(team_id) REFERENCES teams(id)
        )
    """)


def _migrate_api_keys(con):
    """Hash legacy plaintext keys and add key lifecycle metadata atomically."""
    if not con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='api_keys'"
    ).fetchone():
        _create_api_keys_table(con)
        return

    columns = _columns(con, "api_keys")
    required = {"key_hash", "key", "key_id", "key_prefix", "team_id", "created_at", "revoked_at"}
    if required.issubset(columns):
        # Also scrub databases produced by an interrupted/partial migration:
        # never assume the compatibility column is already empty.
        plaintext_rows = con.execute(
            "SELECT key,key_hash FROM api_keys WHERE key IS NOT NULL"
        ).fetchall()
        for row in plaintext_rows:
            con.execute(
                "UPDATE api_keys SET key_hash=?,key=NULL WHERE key=?",
                (hash_api_key(row["key"]), row["key"]),
            )
        return

    if "team_id" not in columns or not ({"key", "key_hash"} & columns):
        raise RuntimeError("Cannot safely migrate api_keys table: key/team_id columns missing")

    old_rows = con.execute("SELECT * FROM api_keys").fetchall()
    con.execute("DROP TABLE IF EXISTS api_keys_migration")
    _create_api_keys_table(con, "api_keys_migration")
    for row in old_rows:
        old = dict(row)
        raw_key = old.get("key")
        verifier = old.get("key_hash")
        if not verifier:
            if not raw_key:
                # A row with no credential cannot authenticate; retaining its
                # association as revoked preserves audit context safely.
                verifier = hash_api_key(f"revoked-missing-key-{uuid.uuid4().hex}")
                revoked_at = old.get("revoked_at") or "migrated"
            else:
                verifier = hash_api_key(str(raw_key))
                revoked_at = old.get("revoked_at")
        else:
            revoked_at = old.get("revoked_at")
        con.execute("""
            INSERT INTO api_keys_migration
                (key_hash,key,key_id,key_prefix,team_id,created_at,revoked_at)
            VALUES(?,NULL,?,?,?,?,?)
        """, (
            verifier,
            old.get("key_id") or uuid.uuid4().hex,
            old.get("key_prefix") or "",
            old["team_id"],
            old.get("created_at") or datetime.now(timezone.utc).isoformat(),
            revoked_at,
        ))

    # Confirm all old key/team associations were copied before replacing the
    # plaintext table. The encompassing transaction makes this rollback-safe.
    copied = con.execute("SELECT COUNT(*) FROM api_keys_migration").fetchone()[0]
    if copied != len(old_rows):
        raise RuntimeError("api_keys migration did not copy all rows")
    con.execute("DROP TABLE api_keys")
    con.execute("ALTER TABLE api_keys_migration RENAME TO api_keys")


def init_db():
    """Create current schema and apply additive, data-preserving migrations."""
    with lock, connect() as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("BEGIN IMMEDIATE")
        con.execute("""
            CREATE TABLE IF NOT EXISTS teams (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                rpm INTEGER NOT NULL DEFAULT 60,
                budget_inr REAL NOT NULL DEFAULT 1000,
                blocked_topics TEXT NOT NULL DEFAULT '[]',
                policy TEXT NOT NULL DEFAULT 'cheapest',
                token_budget INTEGER NOT NULL DEFAULT 1000000
            )
        """)
        _ensure_column(con, "teams", "name", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(con, "teams", "rpm", "INTEGER NOT NULL DEFAULT 60")
        _ensure_column(con, "teams", "budget_inr", "REAL NOT NULL DEFAULT 1000")
        _ensure_column(con, "teams", "blocked_topics", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(con, "teams", "policy", "TEXT NOT NULL DEFAULT 'cheapest'")
        _ensure_column(con, "teams", "token_budget", "INTEGER NOT NULL DEFAULT 1000000")
        con.execute("UPDATE teams SET name=id WHERE name IS NULL OR name=''")

        _migrate_api_keys(con)
        con.execute("CREATE INDEX IF NOT EXISTS ix_api_keys_team ON api_keys(team_id)")

        con.execute("""
            CREATE TABLE IF NOT EXISTS prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, version INTEGER NOT NULL, template TEXT NOT NULL,
                variables TEXT NOT NULL, promoted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(name, version)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT, route TEXT,
                provider TEXT, model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
                cost_inr REAL, latency_ms INTEGER, provider_latency_ms INTEGER,
                gateway_overhead_ms INTEGER, pre_provider_ms INTEGER,
                post_provider_ms INTEGER, cache_hit INTEGER, fallback INTEGER,
                status INTEGER, error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        _ensure_column(con, "traces", "provider_latency_ms", "INTEGER")
        _ensure_column(con, "traces", "gateway_overhead_ms", "INTEGER")
        _ensure_column(con, "traces", "pre_provider_ms", "INTEGER")
        _ensure_column(con, "traces", "post_provider_ms", "INTEGER")
        con.execute("""
            CREATE TABLE IF NOT EXISTS shadow_comparisons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id TEXT NOT NULL,
                primary_provider TEXT NOT NULL,
                candidate_provider TEXT NOT NULL,
                status TEXT NOT NULL,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                cost_inr REAL NOT NULL DEFAULT 0,
                similarity REAL,
                primary_hash TEXT,
                candidate_hash TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(team_id) REFERENCES teams(id)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT NOT NULL,
                request_key TEXT NOT NULL, request_text TEXT NOT NULL DEFAULT '',
                response TEXT NOT NULL, expires_at REAL NOT NULL,
                UNIQUE(team_id, request_key)
            )
        """)
        con.execute("""
            UPDATE cache SET request_text=''
            WHERE request_text!=''
              AND request_text NOT LIKE 'tomato-embedding-v1:%'
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS usage_windows (
                team_id TEXT NOT NULL, minute TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0, tokens INTEGER NOT NULL DEFAULT 0,
                cost_inr REAL NOT NULL DEFAULT 0,
                PRIMARY KEY(team_id, minute)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS api_key_usage (
                key_id TEXT NOT NULL,
                team_id TEXT NOT NULL,
                minute TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(key_id, minute),
                FOREIGN KEY(team_id) REFERENCES teams(id)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS usage_reservations (
                id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL,
                key_id TEXT,
                minute TEXT NOT NULL,
                requests INTEGER NOT NULL,
                reserved_tokens INTEGER NOT NULL,
                reserved_cost_inr REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'reserved',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(team_id, minute) REFERENCES usage_windows(team_id, minute)
            )
        """)
        _ensure_column(con, "usage_reservations", "key_id", "TEXT")
        con.execute("""
            CREATE TABLE IF NOT EXISTS eval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                status TEXT NOT NULL, config TEXT NOT NULL, result TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        con.execute("""
            INSERT OR IGNORE INTO prompts(id,name,version,template,variables,promoted)
            VALUES(1,'refund_resolution',1,
            'Resolve refund for {customer_name}. Order {order_id}.',
            '{"customer_name":"string","order_id":"string"}',1)
        """)
        con.execute("""
            INSERT OR IGNORE INTO prompts(id,name,version,template,variables,promoted)
            VALUES(2,'refund_resolution',2,
            'Act as a Tomato refund specialist. Confirm policy for order {order_id}; answer concisely.',
            '{"order_id":"string"}',0)
        """)
        con.execute("PRAGMA user_version = 2")


def lookup_team_by_key(api_key: str) -> Optional[dict]:
    """Resolve a non-revoked API key without querying or returning raw key data."""
    if not isinstance(api_key, str) or not api_key:
        return None
    with connect() as con:
        row = con.execute("""
            SELECT t.*,k.key_id AS api_key_id FROM teams t
            JOIN api_keys k ON k.team_id=t.id
            WHERE k.key_hash=? AND k.revoked_at IS NULL
        """, (hash_api_key(api_key),)).fetchone()
    return dict(row) if row else None


def _new_api_key() -> tuple[str, str, str]:
    raw = f"tomato_sk_{uuid.uuid4().hex}{uuid.uuid4().hex[:8]}"
    return raw, hash_api_key(raw), uuid.uuid4().hex


def create_api_key(team_id: str) -> dict:
    """Create a credential; its raw value is returned only from this call."""
    raw, verifier, key_id = _new_api_key()
    with connect() as con:
        con.execute(
            "INSERT INTO api_keys(key_hash,key_id,key_prefix,team_id) VALUES(?,?,?,?)",
            (verifier, key_id, raw[:12], team_id),
        )
    return {"key_id": key_id, "api_key": raw}


def rotate_api_key(team_id: str) -> dict:
    """Revoke all current keys and issue one replacement atomically."""
    raw, verifier, key_id = _new_api_key()
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        exists = con.execute("SELECT 1 FROM teams WHERE id=?", (team_id,)).fetchone()
        if not exists:
            return {}
        con.execute(
            "UPDATE api_keys SET revoked_at=CURRENT_TIMESTAMP "
            "WHERE team_id=? AND revoked_at IS NULL",
            (team_id,),
        )
        con.execute(
            "INSERT INTO api_keys(key_hash,key_id,key_prefix,team_id) VALUES(?,?,?,?)",
            (verifier, key_id, raw[:12], team_id),
        )
    return {"key_id": key_id, "api_key": raw}


def revoke_api_key(team_id: str, key_id: str) -> bool:
    with connect() as con:
        updated = con.execute("""
            UPDATE api_keys SET revoked_at=CURRENT_TIMESTAMP
            WHERE team_id=? AND key_id=? AND revoked_at IS NULL
        """, (team_id, key_id)).rowcount
    return bool(updated)


def reserve_usage_window(
    team_id: str,
    minute: str,
    *,
    key_id: Optional[str] = None,
    requests: int = 1,
    tokens: int = 0,
    cost_inr: float = 0,
) -> Optional[str]:
    """Atomically reserve RPM, token, and INR capacity; return reservation ID.

    A ``None`` result means the team is missing or the requested capacity
    would exceed a configured limit.
    """
    try:
        valid_cost = (
            not isinstance(cost_inr, bool)
            and isinstance(cost_inr, (int, float))
            and math.isfinite(float(cost_inr))
            and cost_inr >= 0
        )
    except (TypeError, ValueError, OverflowError):
        valid_cost = False
    if (isinstance(requests, bool) or not isinstance(requests, int) or requests <= 0
            or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
            or not valid_cost):
        raise ValueError("usage reservation values must be nonnegative (requests positive)")
    reservation_id = uuid.uuid4().hex
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        team = con.execute("SELECT rpm,budget_inr,token_budget FROM teams WHERE id=?",
                           (team_id,)).fetchone()
        if not team:
            return None
        if key_id:
            active_key = con.execute("""
                SELECT 1 FROM api_keys
                WHERE key_id=? AND team_id=? AND revoked_at IS NULL
            """, (key_id, team_id)).fetchone()
            if not active_key:
                return None
        rate_key = key_id or f"team:{team_id}"
        con.execute(
            "INSERT OR IGNORE INTO usage_windows(team_id,minute) VALUES(?,?)",
            (team_id, minute),
        )
        con.execute(
            "INSERT OR IGNORE INTO api_key_usage(key_id,team_id,minute) VALUES(?,?,?)",
            (rate_key, team_id, minute),
        )
        key_usage = con.execute(
            "SELECT requests FROM api_key_usage WHERE key_id=? AND minute=?",
            (rate_key, minute),
        ).fetchone()
        usage = con.execute(
            "SELECT tokens,cost_inr FROM usage_windows WHERE team_id=? AND minute=?",
            (team_id, minute),
        ).fetchone()
        period = minute[:7]
        monthly = con.execute("""
            SELECT COALESCE(SUM(tokens),0) AS tokens,
                   COALESCE(SUM(cost_inr),0) AS cost_inr
            FROM usage_windows
            WHERE team_id=? AND substr(minute,1,7)=?
        """, (team_id, period)).fetchone()
        if (key_usage["requests"] + requests > team["rpm"]
                or monthly["tokens"] + tokens > team["token_budget"]
                or monthly["cost_inr"] + cost_inr > team["budget_inr"]):
            return None
        con.execute(
            "UPDATE api_key_usage SET requests=requests+? WHERE key_id=? AND minute=?",
            (requests, rate_key, minute),
        )
        con.execute("""
            UPDATE usage_windows SET requests=requests+?,tokens=tokens+?,cost_inr=cost_inr+?
            WHERE team_id=? AND minute=?
        """, (requests, tokens, cost_inr, team_id, minute))
        con.execute("""
            INSERT INTO usage_reservations
                (id,team_id,key_id,minute,requests,reserved_tokens,reserved_cost_inr)
            VALUES(?,?,?,?,?,?,?)
        """, (reservation_id, team_id, key_id, minute, requests, tokens, cost_inr))
    return reservation_id


def increase_usage_reservation(
    reservation_id: str, *, additional_tokens: int, additional_cost_inr: float
) -> bool:
    """Atomically add estimated provider capacity to an existing RPM reservation."""
    try:
        valid_cost = (
            not isinstance(additional_cost_inr, bool)
            and isinstance(additional_cost_inr, (int, float))
            and math.isfinite(float(additional_cost_inr))
            and additional_cost_inr >= 0
        )
    except (TypeError, ValueError, OverflowError):
        valid_cost = False
    if (isinstance(additional_tokens, bool) or not isinstance(additional_tokens, int)
            or additional_tokens < 0 or not valid_cost):
        raise ValueError("usage reservation values must be nonnegative")

    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        reservation = con.execute("""
            SELECT r.*,t.budget_inr,t.token_budget
            FROM usage_reservations r
            JOIN teams t ON t.id=r.team_id
            WHERE r.id=? AND r.status='reserved'
        """, (reservation_id,)).fetchone()
        if not reservation:
            return False
        period = reservation["minute"][:7]
        monthly = con.execute("""
            SELECT COALESCE(SUM(tokens),0) AS tokens,
                   COALESCE(SUM(cost_inr),0) AS cost_inr
            FROM usage_windows
            WHERE team_id=? AND substr(minute,1,7)=?
        """, (reservation["team_id"], period)).fetchone()
        if (monthly["tokens"] + additional_tokens > reservation["token_budget"]
                or monthly["cost_inr"] + additional_cost_inr > reservation["budget_inr"]):
            return False
        con.execute("""
            UPDATE usage_windows SET tokens=tokens+?,cost_inr=cost_inr+?
            WHERE team_id=? AND minute=?
        """, (additional_tokens, additional_cost_inr,
              reservation["team_id"], reservation["minute"]))
        con.execute("""
            UPDATE usage_reservations
            SET reserved_tokens=reserved_tokens+?,
                reserved_cost_inr=reserved_cost_inr+?
            WHERE id=?
        """, (additional_tokens, additional_cost_inr, reservation_id))
    return True


def settle_usage_reservation(
    reservation_id: str, *, actual_tokens: int, actual_cost_inr: float
) -> bool:
    """Replace reserved estimates with actuals exactly once."""
    try:
        valid_cost = (
            not isinstance(actual_cost_inr, bool)
            and isinstance(actual_cost_inr, (int, float))
            and math.isfinite(float(actual_cost_inr))
            and actual_cost_inr >= 0
        )
    except (TypeError, ValueError, OverflowError):
        valid_cost = False
    if (isinstance(actual_tokens, bool) or not isinstance(actual_tokens, int)
            or actual_tokens < 0 or not valid_cost):
        raise ValueError("actual usage must be nonnegative")
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        reservation = con.execute("""
            SELECT * FROM usage_reservations WHERE id=? AND status='reserved'
        """, (reservation_id,)).fetchone()
        if not reservation:
            return False
        team = con.execute(
            "SELECT budget_inr,token_budget FROM teams WHERE id=?",
            (reservation["team_id"],),
        ).fetchone()
        monthly = con.execute("""
            SELECT COALESCE(SUM(tokens),0) AS tokens,
                   COALESCE(SUM(cost_inr),0) AS cost_inr
            FROM usage_windows
            WHERE team_id=? AND substr(minute,1,7)=?
        """, (reservation["team_id"], reservation["minute"][:7])).fetchone()
        within_budget = not (
            monthly["tokens"] - reservation["reserved_tokens"] + actual_tokens
            > team["token_budget"]
            or monthly["cost_inr"] - reservation["reserved_cost_inr"] + actual_cost_inr
            > team["budget_inr"]
        )
        con.execute("""
            UPDATE usage_windows
            SET tokens=tokens-?+?,cost_inr=cost_inr-?+?
            WHERE team_id=? AND minute=?
        """, (reservation["reserved_tokens"], actual_tokens,
              reservation["reserved_cost_inr"], actual_cost_inr,
              reservation["team_id"], reservation["minute"]))
        con.execute(
            "UPDATE usage_reservations SET status='settled' WHERE id=?",
            (reservation_id,),
        )
    return within_budget


def cancel_usage_reservation(reservation_id: str) -> bool:
    """Release reserved capacity exactly once if work was not performed."""
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        reservation = con.execute("""
            SELECT * FROM usage_reservations WHERE id=? AND status='reserved'
        """, (reservation_id,)).fetchone()
        if not reservation:
            return False
        con.execute("""
            UPDATE usage_windows
            SET requests=requests-?,tokens=tokens-?,cost_inr=cost_inr-?
            WHERE team_id=? AND minute=?
        """, (reservation["requests"], reservation["reserved_tokens"],
              reservation["reserved_cost_inr"], reservation["team_id"],
              reservation["minute"]))
        rate_key = reservation["key_id"] or f"team:{reservation['team_id']}"
        con.execute(
            "UPDATE api_key_usage SET requests=requests-? WHERE key_id=? AND minute=?",
            (reservation["requests"], rate_key, reservation["minute"]),
        )
        con.execute(
            "UPDATE usage_reservations SET status='cancelled' WHERE id=?",
            (reservation_id,),
        )
    return True


def recover_usage_reservations() -> int:
    """Release unfinished estimates left behind by a prior single-instance process."""
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        reservations = con.execute(
            "SELECT * FROM usage_reservations WHERE status='reserved'"
        ).fetchall()
        for reservation in reservations:
            con.execute("""
                UPDATE usage_windows
                SET tokens=tokens-?,cost_inr=cost_inr-?
                WHERE team_id=? AND minute=?
            """, (
                reservation["reserved_tokens"],
                reservation["reserved_cost_inr"],
                reservation["team_id"],
                reservation["minute"],
            ))
            con.execute(
                "UPDATE usage_reservations SET status='abandoned' WHERE id=?",
                (reservation["id"],),
            )
    return len(reservations)
