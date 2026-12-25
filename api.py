"""FastAPI backend with asynchronous job queuing for fos-drug-ranker."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ranker.pipeline import run_pipeline

app = FastAPI(
    title="fos-drug-ranker API",
    description="Async API for ranking LINCS drugs against neuronal activation signatures.",
    version="1.0.0",
)

# Allow local index.html or any frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (lightweight and zero-setup for local/demo hosting)
JOBS: dict[str, dict[str, Any]] = {}

# Lazy-loaded reference datasets
DATA_CACHE: dict[str, pd.DataFrame] = {}


def load_reference_data() -> dict[str, pd.DataFrame]:
    if not DATA_CACHE:
        DATA_CACHE["drugs"] = pd.read_parquet("data/lincs_subset.parquet")
        DATA_CACHE["meta"] = pd.read_csv("data/drug_meta.csv")
        DATA_CACHE["orth"] = pd.read_csv("data/orthologs.csv")
        if Path("data/fos_signature.csv").exists():
            DATA_CACHE["default_sig"] = pd.read_csv("data/fos_signature.csv")
    return DATA_CACHE


class GeneScore(BaseModel):
    gene: str
    score: float


class RankJobRequest(BaseModel):
    signature: list[GeneScore] | None = Field(
        default=None,
        description="Optional list of {gene, score}. Defaults to data/fos_signature.csv.",
    )
    defining_genes: list[str] = Field(default_factory=lambda: ["Fos"])
    remove_ieg: bool = True
    keep_many: bool = False
    n_perm: int = Field(default=200, ge=50, le=5000)


def execute_ranking_job(job_id: str, req: RankJobRequest) -> None:
    JOBS[job_id]["status"] = "running"
    JOBS[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
    try:
        ref = load_reference_data()
        if req.signature:
            sig_df = pd.DataFrame([g.model_dump() for g in req.signature])
        elif "default_sig" in ref:
            sig_df = ref["default_sig"]
        else:
            raise ValueError("No signature provided and data/fos_signature.csv is missing.")

        result = run_pipeline(
            sig=sig_df,
            drugs=ref["drugs"],
            meta=ref["meta"],
            orth=ref["orth"],
            defining=req.defining_genes,
            module=req.remove_ieg,
            n_perm=req.n_perm,
            keep_many=req.keep_many,
        )

        ranking_records = result["ranking"].to_dict(orient="records")
        JOBS[job_id].update(
            {
                "status": "completed",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "result": {
                    "metadata": {
                        "project": "fos-drug-ranker",
                        "job_id": job_id,
                        "defining_genes": req.defining_genes,
                        "remove_ieg": req.remove_ieg,
                        "keep_many": req.keep_many,
                        "n_perm": req.n_perm,
                        "removed_genes": result["removed_genes"],
                        "loss_counts": result["loss_counts"],
                        "lost_genes": result["lost_genes"],
                    },
                    "enrichment": result["enrichment"],
                    "ranking": ranking_records,
                },
            }
        )
    except Exception as exc:
        JOBS[job_id].update(
            {
                "status": "failed",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
            }
        )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/jobs/rank", status_code=202)
def submit_rank_job(req: RankJobRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
        "error": None,
    }
    background_tasks.add_task(execute_ranking_job, job_id, req)
    return {"job_id": job_id, "status": "queued", "poll_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return [
        {
            "job_id": j["job_id"],
            "status": j["status"],
            "created_at": j["created_at"],
        }
        for j in JOBS.values()
    ]