import os

from fastapi import FastAPI

from app.agent import router as agent_router


_production = os.getenv("TOMATO_ENV", "development").lower() in {"production", "prod"}
app = FastAPI(
    title="Tomato Refund Agent",
    version="1.0",
    docs_url=None if _production else "/docs",
    redoc_url=None if _production else "/redoc",
)
app.include_router(agent_router)


@app.get("/health/live")
def liveness():
    return {"status": "ok"}


@app.get("/health/ready")
def readiness():
    return {"status": "ready"}
