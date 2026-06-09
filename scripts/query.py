from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


from src.common.utils import project_root
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_artifact_rag
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_dual


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a retrieval query against the RAG storage.")
    parser.add_argument(
        "--mode",
        default="naive",
        help=(
            "Retrieval mode. Supported: naive, naive_dense, "
            "lightrag (pure entity/relation dual retrieval), and graphrag local/global/hybrid."
        ),
    )
    parser.add_argument(
        "--sub-mode",
        "--sub_mode",
        dest="sub_mode",
        default="hybrid",
        choices=["local", "global", "hybrid"],
        help="Sub-mode for --mode lightrag or --mode graphrag.",
    )
    parser.add_argument("--query", required=True, help="User query to retrieve evidence for.")
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=3, help="Number of chunks to return.")
    parser.add_argument(
        "--community-top-k",
        "--community_top_k",
        dest="community_top_k",
        type=int,
        default=3,
        help="Number of communities to retrieve for global/hybrid modes.",
    )
    parser.add_argument("--storage", default="storage", help="Storage directory.")
    return parser.parse_args()


def _parse_artifact_mode(mode: str, sub_mode: str) -> tuple[str, str] | None:
    normalized = mode.lower().replace("-", "_")
    aliases = {
        "graphrag": "GraphRAG-like",
        "graph_rag": "GraphRAG-like",
        "graph": "GraphRAG-like",
    }
    if normalized in aliases:
        return aliases[normalized], sub_mode

    for prefix, rag_type in [
        ("graphrag_", "GraphRAG-like"),
        ("graph_rag_", "GraphRAG-like"),
        ("graph_", "GraphRAG-like"),
    ]:
        if normalized.startswith(prefix):
            maybe_sub_mode = normalized[len(prefix) :]
            if maybe_sub_mode in {"local", "global", "hybrid"}:
                return rag_type, maybe_sub_mode
    return None


def main() -> None:
    args = parse_args()
    root = project_root()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = root / storage_dir

    mode = args.mode.lower()
    if mode == "naive":
        result = run_naive_query(args.query, top_k=args.top_k, storage_dir=storage_dir)
    elif mode == "naive_dense":
        result = run_naive_dense_query(args.query, top_k=args.top_k, storage_dir=storage_dir)
    elif mode in {"lightrag", "light_rag", "lightrag_dual", "light_rag_dual"}:
        result = retrieve_lightrag_dual(
            args.query,
            top_k=args.top_k,
            storage_dir=storage_dir,
        )
    else:
        artifact_mode = _parse_artifact_mode(mode, args.sub_mode)
        if artifact_mode is None:
            raise SystemExit(
                "Supported --mode values: naive, naive_dense, lightrag, graphrag, "
                "graphrag_local, graphrag_global, graphrag_hybrid."
            )
        rag_type, sub_mode = artifact_mode
        result = retrieve_artifact_rag(
            args.query,
            rag_type=rag_type,
            mode=sub_mode,
            top_k=args.top_k,
            storage_dir=storage_dir,
            community_top_k=args.community_top_k,
        )

    print(f"{result['rag_type']} retrieval")
    print(f"Query: {result['query']}")
    print(f"Backend: {result['backend']}")
    if result.get("model_name"):
        print(f"Model: {result['model_name']}")
    print(f"Top-k: {args.top_k}")
    if result.get("mode"):
        print(f"Mode: {result['mode']}")
    print()

    selected_communities = result.get("selected_communities") or []
    if selected_communities:
        print("Selected communities:")
        for community in selected_communities:
            print(
                f"- {community.get('community_id', '')} | "
                f"score={float(community.get('score', 0.0) or 0.0):.6f} | "
                f"{community.get('label', '')}"
            )
        print()

    if not result["retrieved_chunks"]:
        print("No chunks retrieved.")
        return

    for row in result["retrieved_chunks"]:
        print(f"Rank: {row['rank']}")
        print(f"Score: {row['score']:.6f}")
        if int(row.get("row", -1)) >= 0:
            print(f"Row: {row['row']}")
        print(f"Chunk ID: {row['chunk_id']}")
        print(f"Doc ID: {row['doc_id']}")
        if row.get("doc_title"):
            print(f"Doc title: {row['doc_title']}")
        print(f"Section: {row['section_title']}")
        if row.get("score_breakdown"):
            breakdown = ", ".join(f"{key}={value:.4f}" for key, value in row["score_breakdown"].items())
            print(f"Score breakdown: {breakdown}")
        print(f"Preview: {row['preview']}")
        print("-" * 72)

    print(f"Trace: {storage_dir / 'traces' / 'retrieval_trace.jsonl'}")


if __name__ == "__main__":
    main()
