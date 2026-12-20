"""Automated RAGAS evaluation comparing Naive RAG vs. Advanced CRAG.

Run locally from the `backend/` directory (requires `requirements-ingest.txt`):
    python -m eval.evaluate_rag
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from datasets import Dataset
from google import genai
from google.genai import types
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_precision, context_recall, faithfulness

from app.config import get_settings
from app.rag.crag_router import run_crag_sync
from app.rag.prompts import format_context_chunks, get_generation_system_prompt
from app.rag.qdrant_client import dense_only_search
from app.schemas import InteractionMode, QueryRequest, Subject, WorkspaceMode

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_rag")


def _p95(values: List[float]) -> float:
    """Compute the 95th percentile of a list of latency values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(0.95 * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[idx]


def _estimate_tokens(text: str) -> int:
    """Rough 4-chars-per-token estimate for cost/throughput benchmarking."""
    return max(1, len(text) // 4)


def run_naive_rag(question: str, subject: Subject) -> Tuple[str, List[str], float]:
    """Run Naive RAG: dense-only top-5 retrieval with no reranker and no CRAG grader."""
    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key)

    t0 = time.perf_counter()
    chunks = dense_only_search(query=question, subject=subject, limit=5)
    contexts = [c.metadata.text for c in chunks]
    context_block = format_context_chunks(chunks)

    system_prompt = get_generation_system_prompt(InteractionMode.DOUBT_SOLVER, grounded=True)
    response = client.models.generate_content(
        model=settings.generator_model,
        contents=f"Context:\n{context_block}\n\nStudent Request:\n{question}",
        config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.2),
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return response.text or "", contexts, latency_ms


def run_advanced_rag(question: str, subject: Subject) -> Tuple[str, List[str], str, float]:
    """Run Advanced CRAG: Hybrid Search + FlashRank + CRAG Grader."""
    t0 = time.perf_counter()
    req = QueryRequest(
        query=question,
        mode=InteractionMode.DOUBT_SOLVER,
        workspace_mode=WorkspaceMode.DEMO,
        subject=subject,
    )
    answer, chunks, source = run_crag_sync(req)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    contexts = [c.metadata.text for c in chunks]
    return answer, contexts, source.value, latency_ms


def evaluate_pipeline(
    records: List[Dict[str, Any]],
    evaluator_llm: LangchainLLMWrapper,
    evaluator_embeddings: LangchainEmbeddingsWrapper,
) -> Dict[str, float]:
    """Compute RAGAS Context Precision, Context Recall, and Faithfulness."""
    ds = Dataset.from_list(records)
    result = evaluate(
        dataset=ds,
        metrics=[context_precision, context_recall, faithfulness],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    df = result.to_pandas()
    return {
        "context_precision": float(df["context_precision"].mean()),
        "context_recall": float(df["context_recall"].mean()),
        "faithfulness": float(df["faithfulness"].mean()),
    }


def main() -> None:
    """Run Naive vs. Advanced CRAG benchmark and output a Markdown summary table."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Benchmark Naive RAG vs. Advanced CRAG with RAGAS.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "golden_dataset.json",
        help="Path to golden_dataset.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of dataset items (useful for quick smoke tests).",
    )
    args = parser.parse_args()

    items = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    naive_records: List[Dict[str, Any]] = []
    adv_records: List[Dict[str, Any]] = []
    naive_latencies: List[float] = []
    adv_latencies: List[float] = []
    naive_tokens = 0
    adv_tokens = 0
    routing_hits = 0

    for item in items:
        q = item["question"]
        gt = item["ground_truth"]
        subj = Subject(item["subject"])
        expected_src = item["expected_source"]

        logger.info("Evaluating [%s] %s", item["id"], q[:60])

        n_ans, n_ctx, n_ms = run_naive_rag(q, subj)
        naive_latencies.append(n_ms)
        naive_tokens += _estimate_tokens(" ".join(n_ctx) + q + n_ans)

        a_ans, a_ctx, a_src, a_ms = run_advanced_rag(q, subj)
        adv_latencies.append(a_ms)
        adv_tokens += _estimate_tokens(" ".join(a_ctx) + q + a_ans)

        if a_src == expected_src:
            routing_hits += 1

        # Score RAGAS retrieval/faithfulness on in-syllabus questions
        if expected_src == "syllabus_grounded":
            naive_records.append(
                {"question": q, "answer": n_ans, "contexts": n_ctx or [""], "ground_truth": gt}
            )
            adv_records.append(
                {"question": q, "answer": a_ans, "contexts": a_ctx or [""], "ground_truth": gt}
            )

    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=settings.generator_model, google_api_key=settings.gemini_api_key)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        FastEmbedEmbeddings(model_name=settings.dense_embedding_model)
    )

    naive_scores = evaluate_pipeline(naive_records, evaluator_llm, evaluator_embeddings)
    adv_scores = evaluate_pipeline(adv_records, evaluator_llm, evaluator_embeddings)

    n_count = max(1, len(items))
    naive_tok_per_1k = int((naive_tokens / n_count) * 1000)
    adv_tok_per_1k = int((adv_tokens / n_count) * 1000)
    routing_acc = (routing_hits / n_count) * 100.0

    table = (
        "\n## RAGAS Evaluation: Naive RAG vs. Advanced CRAG\n\n"
        "| Metric | Naive RAG (Dense Only) | Advanced CRAG (Hybrid + FlashRank + CRAG) |\n"
        "|---|---:|---:|\n"
        f"| **Context Precision** | {naive_scores['context_precision']:.3f} | {adv_scores['context_precision']:.3f} |\n"
        f"| **Context Recall** | {naive_scores['context_recall']:.3f} | {adv_scores['context_recall']:.3f} |\n"
        f"| **Faithfulness** | {naive_scores['faithfulness']:.3f} | {adv_scores['faithfulness']:.3f} |\n"
        f"| **CRAG Routing Accuracy** | N/A | {routing_acc:.1f}% ({routing_hits}/{n_count}) |\n"
        f"| **p95 Latency (ms)** | {_p95(naive_latencies):.0f} ms | {_p95(adv_latencies):.0f} ms |\n"
        f"| **Est. Tokens / 1k Queries** | ~{naive_tok_per_1k:,} (₹0 Free Tier) | ~{adv_tok_per_1k:,} (₹0 Free Tier) |\n"
    )
    print(table)

    out_path = Path(__file__).resolve().parent / "benchmark_results.md"
    out_path.write_text(table.strip() + "\n", encoding="utf-8")
    logger.info("Saved Markdown benchmark table to %s", out_path)


if __name__ == "__main__":
    main()
