"""
main.py — Generate final_submission.csv

Usage:
    python main.py
    python main.py --data data/candidates.jsonl --out output/final_submission.csv
    python main.py --sample   # Use sample_candidates.json for quick testing
"""

import json
import csv
import argparse
import time
from pathlib import Path

from scorer import rank_candidates, build_reasoning, calculate_score


def generate_submission(
    data_path: str = "data/candidates.jsonl",
    out_path: str = "output/final_submission.csv",
    top_n: int = 100,
):
    print(f"\n🚀 AI Recruiter Pro — Ranking candidates from: {data_path}")
    t0 = time.time()

    ranked = rank_candidates(data_path)
    top = ranked[:top_n]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Normalise scores to 0–1 relative scale (required: non-increasing by rank)
    max_score = top[0]["composite"] if top else 1.0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, item in enumerate(top, start=1):
            cand = item["candidate"]
            raw = item["composite"]
            norm_score = round(raw / max_score, 4)
            reasoning = build_reasoning(cand, rank, item["score_data"])
            writer.writerow([cand["candidate_id"], rank, norm_score, reasoning])

    elapsed = time.time() - t0
    print(f"✅ Done in {elapsed:.1f}s — {len(ranked):,} candidates ranked")
    print(f"📄 Submission saved → {out_path}")
    print(f"🥇 Top candidate: {top[0]['candidate']['candidate_id']} "
          f"(score {top[0]['composite']:.4f})")
    return out_path


def quick_test(sample_path: str = "data/sample_candidates.json"):
    """Score the sample JSON file (list format) for fast iteration."""
    print(f"\n🔬 Quick test on: {sample_path}")
    with open(sample_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    results = []
    for c in candidates:
        sd = calculate_score(c)
        results.append((c["candidate_id"], sd["composite"], sd["components"]))

    results.sort(key=lambda x: -x[1])
    print(f"\n{'Rank':<5} {'Candidate ID':<16} {'Score':>7}  Components")
    print("─" * 80)
    for i, (cid, score, comps) in enumerate(results[:10], 1):
        comp_str = "  ".join(f"{k[:4]}={v:.2f}" for k, v in comps.items())
        print(f"{i:<5} {cid:<16} {score:>7.4f}  {comp_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Recruiter Pro — Ranking Engine")
    parser.add_argument("--data", default="data/candidates.jsonl", help="Path to candidates JSONL")
    parser.add_argument("--out", default="output/final_submission.csv", help="Output CSV path")
    parser.add_argument("--top", type=int, default=100, help="Number of candidates to output")
    parser.add_argument("--sample", action="store_true", help="Quick test on sample_candidates.json")
    args = parser.parse_args()

    if args.sample:
        quick_test()
    else:
        generate_submission(args.data, args.out, args.top)
