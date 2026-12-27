import sqlite3
import threading
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tomato.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


def connect():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    return con


def init_db():
    with lock, connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS teams (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, rpm INTEGER NOT NULL,
            budget_inr REAL NOT NULL, blocked_topics TEXT NOT NULL,
            policy TEXT NOT NULL DEFAULT 'cheapest', token_budget INTEGER NOT NULL DEFAULT 1000000
        );
        CREATE TABLE IF NOT EXISTS api_keys (
            key TEXT PRIMARY KEY, team_id TEXT NOT NULL,
            FOREIGN KEY(team_id) REFERENCES teams(id)
        );
        CREATE TABLE IF NOT EXISTS prompts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            version INTEGER NOT NULL, template TEXT NOT NULL,
            variables TEXT NOT NULL, promoted INTEGER NOT NULL DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(name, version)
        );
        CREATE TABLE IF NOT EXISTS traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT, route TEXT,
            provider TEXT, model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
            cost_inr REAL, latency_ms INTEGER, cache_hit INTEGER, fallback INTEGER,
            status INTEGER, error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT NOT NULL,
            request_key TEXT NOT NULL, request_text TEXT NOT NULL DEFAULT '',
            response TEXT NOT NULL, expires_at REAL NOT NULL,
            UNIQUE(team_id, request_key)
        );
        CREATE TABLE IF NOT EXISTS usage_windows (
            team_id TEXT NOT NULL, minute TEXT NOT NULL,
            requests INTEGER NOT NULL DEFAULT 0, tokens INTEGER NOT NULL DEFAULT 0,
            cost_inr REAL NOT NULL DEFAULT 0,
            PRIMARY KEY(team_id, minute)
        );
        CREATE TABLE IF NOT EXISTS eval_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            status TEXT NOT NULL, config TEXT NOT NULL, result TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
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
