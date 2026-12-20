"""Measures answer quality against a running server.

Usage (server running, sample_docs uploaded):
    python eval/run_eval.py                 # default http://localhost:8000
    python eval/run_eval.py --url http://localhost:8000 --key MYKEY

Metrics:
- retrieval hit rate: was the right document the top source?
- answer match: does the answer contain the expected fact?
- refusal: for out-of-scope questions, did it refuse instead of inventing?
- average latency
"""
import argparse
import json
from pathlib import Path

import httpx

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--key", default="")
    args = parser.parse_args()

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    client = httpx.Client(base_url=args.url, timeout=300, headers={"X-API-Key": args.key})

    rows, hits, matches, latencies = [], 0, 0, []
    for q in questions:
        r = client.post("/ask", json={"question": q["question"]}).json()
        latencies.append(r["latency_ms"])
        top = r["sources"][0]["source"] if r["sources"] else None
        if q["expected_source"] is None:
            ok_source = ok_answer = top is None
        else:
            ok_source = top == q["expected_source"]
            ok_answer = q["expected_text"].lower() in r["answer"].lower()
        hits += ok_source
        matches += ok_answer
        rows.append({**q, "top_source": top, "answer": r["answer"], "source_ok": ok_source, "answer_ok": ok_answer, "latency_ms": r["latency_ms"]})
        print(f"{'✓' if ok_source and ok_answer else '✗'} {q['question'][:60]}  ({r['latency_ms']} ms)")

    n = len(questions)
    print(f"\nRetrieval hit rate: {hits}/{n} = {hits / n:.0%}")
    print(f"Answer match:       {matches}/{n} = {matches / n:.0%}")
    print(f"Average latency:    {sum(latencies) / n / 1000:.1f} s")
    (HERE / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Details saved to eval/results.json")


if __name__ == "__main__":
    main()
