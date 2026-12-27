import json
import uuid

from fastapi import APIRouter, HTTPException

from app.database import connect
from app.models import TeamCreate

router = APIRouter(prefix="/api", tags=["control-plane"])


@router.post("/teams")
def create_team(body: TeamCreate):
    team_id = f"team-{uuid.uuid4().hex[:10]}"
    key = f"tomato_sk_{uuid.uuid4().hex}"
    with connect() as con:
        con.execute(
            "INSERT INTO teams(id,name,rpm,budget_inr,blocked_topics,policy) VALUES(?,?,?,?,?,?)",
            (team_id, team_id, body.rpm, body.budget_inr,
             json.dumps(body.blocked_topics), "cheapest"),
        )
        con.execute("INSERT INTO api_keys(key,team_id) VALUES(?,?)", (key, team_id))
    return {"team_id": team_id, "api_key": key}


@router.post("/teams/{team_id}/policy")
def set_policy(team_id: str, policy: dict):
    name = policy.get("policy")
    if name not in ("cheapest", "fastest", "best_quality"):
        raise HTTPException(status_code=400, detail="Invalid policy")
    with connect() as con:
        con.execute("UPDATE teams SET policy=? WHERE id=?", (name, team_id))
    return {"team_id": team_id, "policy": name}


@router.post("/prompts")
def create_prompt(body: dict):
    name = body["name"]
    template = body["template"]
    variables = body.get("variables", {})
    with connect() as con:
        row = con.execute(
            "SELECT COALESCE(MAX(version),0)+1 AS next FROM prompts WHERE name=?", (name,)
        ).fetchone()
        version = row["next"]
        con.execute(
            "INSERT INTO prompts(name,version,template,variables,promoted) VALUES(?,?,?,?,0)",
            (name, version, template, json.dumps(variables)),
        )
    return {"name": name, "version": version}


@router.post("/prompts/{name}/{version}/promote")
def promote_prompt(name: str, version: int):
    with connect() as con:
        con.execute("UPDATE prompts SET promoted=0 WHERE name=?", (name,))
        updated = con.execute(
            "UPDATE prompts SET promoted=1 WHERE name=? AND version=?", (name, version)
        ).rowcount
    if not updated:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return {"name": name, "promoted_version": version}


@router.get("/prompts")
def list_prompts():
    with connect() as con:
        rows = con.execute(
            "SELECT id,name,version,template,variables,promoted,created_at FROM prompts "
            "ORDER BY name,version"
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
