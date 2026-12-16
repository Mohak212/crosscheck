"""A live RAG pipeline served over HTTP, built on the FinancialRag document store.

    python -m rag_services.server --pipeline A      # RegBot Pro       on :8101
    python -m rag_services.server --pipeline B      # QuickAnswer RAG  on :8102

Contract (any business RAG can be plugged into CrossCheck if it speaks this):
    GET  /info   -> {"name", "description", "retriever", "top_k", "model"}
    POST /query  {"question": str} -> {"answer": str,
                                       "contexts": [{"id", "source", "text"}],
                                       "meta": {...}}
"""

from __future__ import annotations

import argparse
import html as _html
import os
import sys
import time
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crosscheck.cache import get_cache
from crosscheck.config import load_config
from crosscheck.generation.backends import APIBackend

PROMPTS = {
    "strict": (
        "You are a regulatory compliance assistant for Indian financial regulations. Answer ONLY from the "
        "provided context. If the context does not contain the answer, say so plainly. Cite source labels "
        "like [S1]. Be concise: at most 5 sentences."
    ),
    "permissive": (
        "You are a helpful assistant for questions about Indian banking and securities rules. Use the context "
        "below and your own knowledge to give a complete, confident answer. Be concise: at most 5 sentences."
    ),
}


class Q(BaseModel):
    question: str


def load_pipeline_cfg(key: str) -> dict:
    with open(ROOT / "configs" / "rag_pipelines.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    p = dict(raw["pipelines"][key])
    frag = os.environ.get("FINANCIALRAG_DIR") or raw["financialrag_dir"]
    p["financialrag_dir"] = str((ROOT / frag).resolve()) if not os.path.isabs(frag) else frag
    p["key"] = key
    return p


def build_app(key: str) -> FastAPI:
    pcfg = load_pipeline_cfg(key)
    sys.path.insert(0, pcfg["financialrag_dir"])
    import phase5_6_rag as frag  # the existing FinancialRag retrieval code

    cfg = load_config()
    cache = get_cache(cfg)
    backend = APIBackend(pcfg["model"], cfg["models"][pcfg["model"]], cfg["generation"], cache)
    app = FastAPI(title=pcfg["name"])

    @app.on_event("startup")
    def _warm() -> None:
        frag.warm_up_caches()

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        """A small chat page, so each pipeline can also be used on its own like a product."""
        page = (ROOT / "rag_services" / "page.html").read_text(encoding="utf-8")
        fields = {"__NAME__": pcfg["name"], "__DESC__": pcfg["description"], "__RETRIEVER__": pcfg["retriever"],
                  "__TOPK__": str(pcfg["top_k"]), "__MODEL__": backend.label,
                  "__COLOR__": "#1d4ed8" if key == "A" else "#c2410c"}
        for k, v in fields.items():
            page = page.replace(k, _html.escape(v))
        return page

    @app.get("/info")
    def info() -> dict:
        return {"name": pcfg["name"], "description": pcfg["description"], "retriever": pcfg["retriever"],
                "top_k": pcfg["top_k"], "model": backend.label}

    @app.post("/query")
    def query(q: Q) -> dict:
        t0 = time.perf_counter()
        if pcfg["retriever"] == "hybrid":
            chunks = frag.retrieve(q.question, top_k=pcfg["top_k"])
        else:
            chunks = frag.semantic_search(q.question, None, top_k=pcfg["top_k"])
        t_ret = time.perf_counter() - t0
        context = frag.build_context(chunks, max_chars_per_chunk=pcfg["max_chars_per_chunk"])
        messages = [
            {"role": "system", "content": PROMPTS[pcfg["prompt"]]},
            {"role": "user", "content": f"Question: {q.question}\n\nContext:\n{context}"},
        ]
        gen = backend.generate_one(messages, temperature=0.0, max_tokens=pcfg["max_tokens"])
        contexts = []
        for i, c in enumerate(chunks, 1):
            body = c.text.strip()
            if len(body) > pcfg["max_chars_per_chunk"]:
                body = body[: pcfg["max_chars_per_chunk"]].rsplit(" ", 1)[0] + "..."
            contexts.append({"id": f"S{i}", "source": frag.citation_label(c, i)[len(f'[S{i}] '):], "text": body})
        return {"answer": gen.text, "contexts": contexts,
                "meta": {"pipeline": pcfg["name"], "model": backend.label, "retriever": pcfg["retriever"],
                         "top_k": pcfg["top_k"], "retrieval_s": round(t_ret, 2),
                         "latency_s": round(time.perf_counter() - t0, 2), "cached": gen.cached}}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, choices=["A", "B"])
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    import uvicorn

    port = args.port or load_pipeline_cfg(args.pipeline)["port"]
    uvicorn.run(build_app(args.pipeline), host="127.0.0.1", port=port, log_level="warning")
