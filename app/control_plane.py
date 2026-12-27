import json
import uuid
import secrets

from fastapi import APIRouter, HTTPException

from app.database import (
    connect,
    create_api_key,
    hash_api_key,
    revoke_api_key,
    rotate_api_key,
)
from app.models import PromptCreate, TeamCreate, TeamUpdate


router = APIRouter(prefix="/api", tags=["control-plane"])
POLICIES = {"cheapest", "fastest", "best_quality"}


@router.post("/teams")
def create_team(body: TeamCreate):
    team_id = f"team-{uuid.uuid4().hex[:10]}"
    name = body.name or team_id
    api_key = f"tomato_sk_{secrets.token_urlsafe(24)}"
    key_id = uuid.uuid4().hex
    with connect() as con:
        con.execute(
            """INSERT INTO teams
               (id,name,rpm,budget_inr,blocked_topics,policy,token_budget)
               VALUES(?,?,?,?,?,?,?)""",
            (team_id, name, body.rpm, body.budget_inr,
             json.dumps(body.blocked_topics), body.policy, body.token_budget),
        )
        con.execute("""
            INSERT INTO api_keys(key_hash,key_id,key_prefix,team_id)
            VALUES(?,?,?,?)
        """, (hash_api_key(api_key), key_id, api_key[:12], team_id))
    # Raw API key is returned exactly once, on creation.
    return {"team_id": team_id, "api_key": api_key}


@router.get("/teams")
def list_teams():
    """List team configuration and non-secret key metadata only."""
    with connect() as con:
        teams = con.execute("""
            SELECT id,name,rpm,budget_inr,blocked_topics,policy,token_budget
            FROM teams ORDER BY id
        """).fetchall()
        keys = con.execute("""
            SELECT key_id,key_prefix,team_id,created_at,revoked_at
            FROM api_keys ORDER BY created_at,key_id
        """).fetchall()
    keys_by_team = {}
    for row in keys:
        keys_by_team.setdefault(row["team_id"], []).append({
            "key_id": row["key_id"],
            "key_prefix": row["key_prefix"],
            "created_at": row["created_at"],
            "revoked_at": row["revoked_at"],
            "active": row["revoked_at"] is None,
        })
    result = []
    for row in teams:
        team = dict(row)
        try:
            team["blocked_topics"] = json.loads(team["blocked_topics"])
        except (TypeError, json.JSONDecodeError):
            team["blocked_topics"] = []
        # Retain the historical field without ever returning a credential.
        team["key"] = None
        team["api_keys"] = keys_by_team.get(team["id"], [])
        result.append(team)
    return {"teams": result}


@router.patch("/teams/{team_id}")
def update_team(team_id: str, body: TeamUpdate):
    changes = body.model_dump(exclude_unset=True)
    if "blocked_topics" in changes:
        changes["blocked_topics"] = json.dumps(changes["blocked_topics"])
    if not changes:
        raise HTTPException(status_code=400, detail="No team fields to update")
    with connect() as con:
        exists = con.execute("SELECT 1 FROM teams WHERE id=?", (team_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Team not found")
        columns = ", ".join(f"{column}=?" for column in changes)
        con.execute(
            f"UPDATE teams SET {columns} WHERE id=?",
            (*changes.values(), team_id),
        )
        row = con.execute("""
            SELECT id,name,rpm,budget_inr,blocked_topics,policy,token_budget
            FROM teams WHERE id=?
        """, (team_id,)).fetchone()
    result = dict(row)
    result["blocked_topics"] = json.loads(result["blocked_topics"])
    return result


@router.post("/teams/{team_id}/policy")
def set_policy(team_id: str, policy: dict):
    name = policy.get("policy")
    if not isinstance(name, str) or name not in POLICIES:
        raise HTTPException(status_code=400, detail="Invalid policy")
    with connect() as con:
        updated = con.execute(
            "UPDATE teams SET policy=? WHERE id=?", (name, team_id)
        ).rowcount
    if not updated:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, "policy": name}


@router.post("/teams/{team_id}/keys/rotate")
def rotate_team_key(team_id: str):
    key = rotate_api_key(team_id)
    if not key:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, **key}


@router.post("/teams/{team_id}/keys")
def add_team_key(team_id: str):
    with connect() as con:
        exists = con.execute("SELECT 1 FROM teams WHERE id=?", (team_id,)).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, **create_api_key(team_id)}


@router.post("/teams/{team_id}/keys/{key_id}/revoke")
@router.delete("/teams/{team_id}/keys/{key_id}")
def revoke_team_key(team_id: str, key_id: str):
    if not revoke_api_key(team_id, key_id):
        raise HTTPException(status_code=404, detail="Active API key not found")
    return {"team_id": team_id, "key_id": key_id, "revoked": True}


@router.post("/prompts")
def create_prompt(body: PromptCreate):
    with connect() as con:
        row = con.execute(
            "SELECT COALESCE(MAX(version),0)+1 AS next FROM prompts WHERE name=?",
            (body.name,),
        ).fetchone()
        version = row["next"]
        con.execute(
            "INSERT INTO prompts(name,version,template,variables,promoted) VALUES(?,?,?,?,0)",
            (body.name, version, body.template, json.dumps(body.variables)),
        )
    return {"name": body.name, "version": version}


@router.post("/prompts/{name}/{version}/promote")
def promote_prompt(name: str, version: int):
    with connect() as con:
        con.execute("UPDATE prompts SET promoted=0 WHERE name=?", (name,))
        changed = con.execute(
            "UPDATE prompts SET promoted=1 WHERE name=? AND version=?",
            (name, version),
        ).rowcount
    if not changed:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return {"name": name, "promoted_version": version}


@router.get("/prompts")
def list_prompts():
    with connect() as con:
        rows = con.execute(
            "SELECT id,name,version,template,variables,promoted,created_at "
            "FROM prompts ORDER BY name,version"
        ).fetchall()
    return {"prompts": [dict(row) for row in rows]}


@router.get("/prompts/{name}")
def get_prompts(name: str):
    with connect() as con:
        rows = con.execute(
            "SELECT id,name,version,template,variables,promoted,created_at "
            "FROM prompts WHERE name=? ORDER BY version", (name,)
        ).fetchall()
    return {"prompts": [dict(row) for row in rows]}
