"""Vercel entry point (FastAPI). Streams each agent's steps as NDJSON."""
import json
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from webapp import agents  # noqa: E402
from webapp.llm import LLMError  # noqa: E402
from webapp.ui import PAGE  # noqa: E402

app = FastAPI(title="Predictive Agent Negotiation")


class Ask(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/run")
def run(body: Ask):
    def gen():
        try:
            for ev in agents.run(body.question):
                yield json.dumps(ev) + "\n"
        except LLMError as e:
            yield json.dumps({"agent": "System", "kind": "error", "title": str(e)}) + "\n"
        except Exception as e:  # keep the app up; report the failure to the UI
            traceback.print_exc()
            yield json.dumps({"agent": "System", "kind": "error",
                              "title": f"Unexpected error: {type(e).__name__}: {e}"}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
