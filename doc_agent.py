"""
Single-file agentic document workflow.
- Reads a text document from disk
- Classifies into one of four fixed decisions
- Produces summary and recommended next step
- Persists result to SQLite (and optional JSON export)
- Prefers local AI via Ollama; falls back to deterministic heuristic
"""

import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.request
import urllib.error
from typing import Dict, Optional, Tuple

DECISIONS = [
    "INFO_ONLY",
    "AUTO_RESPONSE_POSSIBLE",
    "ACTION_REQUIRED",
    "ESCALATE",
]


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def ensure_db(db_path: str):
    os.makedirs(os.path.dirname(db_path), exist_ok=True) if os.path.dirname(db_path) else None
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS doc_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_path TEXT,
                decision TEXT,
                summary TEXT,
                next_step TEXT,
                used_model TEXT,
                created_at INTEGER
            )
            """
        )
        conn.commit()


def save_result(db_path: str, doc_path: str, decision: str, summary: str, next_step: str, used_model: str):
    ensure_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO doc_runs (doc_path, decision, summary, next_step, used_model, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (doc_path, decision, summary, next_step, used_model, int(time.time())),
        )
        conn.commit()


def classify_with_ollama(text: str, model: str, timeout: int = 10) -> Optional[Tuple[str, str, str]]:
    """Call local Ollama if available; return (decision, summary, next_step) or None."""
    prompt = (
        "You are a deterministic classifier. Decide the document type and next step. "
        "Only respond with JSON using keys: decision (one of INFO_ONLY, AUTO_RESPONSE_POSSIBLE, ACTION_REQUIRED, ESCALATE), "
        "summary (1-2 sentences), next_step (one actionable recommendation). "
        "Be concise."
        f"\nDocument:\n{text[:2000]}"
    )
    body = json.dumps({"model": model, "prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(
        url="http://localhost:11434/api/generate",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            # Ollama streams line-delimited JSON; use last line
            last = raw.strip().split("\n")[-1]
            try:
                obj = json.loads(last)
                content = obj.get("response", "")
            except Exception:
                content = raw
            parsed = extract_json(content)
            if not parsed:
                return None
            decision = normalize_decision(parsed.get("decision", ""))
            if not decision:
                return None
            return (
                decision,
                parsed.get("summary", ""),
                parsed.get("next_step", ""),
            )
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None
    except Exception:
        return None


def extract_json(text: str) -> Optional[Dict[str, str]]:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return None
    return None


def normalize_decision(raw: str) -> Optional[str]:
    cleaned = (raw or "").strip().upper().replace(" ", "_")
    return cleaned if cleaned in DECISIONS else None


def heuristic_classify(text: str) -> Tuple[str, str, str]:
    """Deterministic heuristic fallback (keyword-based)."""
    lower = text.lower()
    if any(k in lower for k in ["urgent", "immediately", "breach", "legal", "security"]):
        decision = "ESCALATE"
        next_step = "Alert on-call and review within 30 minutes."
    elif any(k in lower for k in ["reset", "deploy", "error", "failed", "credentials", "admin"]):
        decision = "ACTION_REQUIRED"
        next_step = "Create a task for an admin to handle the request."
    elif any(k in lower for k in ["price", "pricing", "info", "documentation", "how", "what", "when", "where"]):
        decision = "AUTO_RESPONSE_POSSIBLE"
        next_step = "Send a templated informational response."
    else:
        decision = "INFO_ONLY"
        next_step = "Log for reference; no action needed."
    summary = (text.strip().split("\n", 1)[0] or "Document processed.")[:200]
    return decision, summary, next_step


def decide(text: str, use_ollama: bool, model: str) -> Tuple[str, str, str, str]:
    """Return decision, summary, next_step, used_model label."""
    if use_ollama:
        res = classify_with_ollama(text, model)
        if res:
            decision, summary, next_step = res
            return decision, summary, next_step, f"ollama:{model}"
    decision, summary, next_step = heuristic_classify(text)
    return decision, summary, next_step, "heuristic"


def export_json(path: str, payload: Dict[str, str]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Single-file agentic document workflow")
    parser.add_argument("--input", required=True, help="Path to text document")
    parser.add_argument("--db", default="data/doc_results.db", help="SQLite path for results")
    parser.add_argument("--ollama", action="store_true", help="Use Ollama if available")
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--json-out", help="Optional path to also write JSON result")
    args = parser.parse_args()

    text = read_text(args.input)
    decision, summary, next_step, used_model = decide(text, args.ollama, args.model)

    save_result(args.db, args.input, decision, summary, next_step, used_model)

    payload = {
        "doc_path": args.input,
        "decision": decision,
        "summary": summary,
        "next_step": next_step,
        "used_model": used_model,
    }
    if args.json_out:
        export_json(args.json_out, payload)

    # Print concise output for CLI use
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
