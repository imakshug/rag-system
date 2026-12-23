"""Measure the deployed API: first /health (cold start if idle), /search latency, one /ask.

Usage:  python scripts/measure.py https://SERVICE-URL [--searches 20] [--ask]

For a real cold start, run it after the service has had no traffic for 15+ minutes
(Cloud Run scales to zero). /ask calls the paid LLM, so it runs only with --ask.
Prints a markdown table to paste into docs/DEPLOY.md and docs/PLAN.md. Stdlib only.
"""

import argparse
import json
import math
import time
import urllib.parse
import urllib.request

QUERIES = [
    "How do I declare a path parameter?",
    "How do I add CORS middleware?",
    "How do I return a custom status code?",
    "How do I use dependency injection?",
    "How do I upload a file?",
    "How do I handle errors with HTTPException?",
    "How do I define a request body with Pydantic?",
    "How do I run background tasks?",
    "How do I add OAuth2 password authentication?",
    "How do I test my FastAPI app?",
]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)) - 1, 0)]


def timed(request: urllib.request.Request | str, timeout: float) -> float:
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        response.read()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="service URL, e.g. https://rag-api-xyz.a.run.app")
    parser.add_argument("--searches", type=int, default=20, help="number of /search calls")
    parser.add_argument("--ask", action="store_true", help="also make ONE /ask call (costs money)")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    if urllib.parse.urlsplit(base).scheme not in ("http", "https"):
        parser.error("url must start with http:// or https://")
    # The API allows 30 searches a minute per client; stay under it.
    searches = min(max(args.searches, 1), 25)

    rows = [("First /health (cold start if idle)", f"{timed(base + '/health', 300):.2f} s")]

    times = []
    for i in range(searches):
        q = urllib.parse.quote(QUERIES[i % len(QUERIES)])
        times.append(timed(f"{base}/search?q={q}&k=5", 60))
    stats = ", ".join(f"p{p} {percentile(times, p):.2f} s" for p in (50, 95, 99))
    rows.append((f"/search x{searches}", f"{stats}, max {max(times):.2f} s"))

    if args.ask:
        body = json.dumps({"question": QUERIES[0]}).encode()
        request = urllib.request.Request(  # noqa: S310
            base + "/ask", data=body, headers={"Content-Type": "application/json"}
        )
        rows.append(("/ask x1", f"{timed(request, 120):.2f} s"))

    print(f"Measured {time.strftime('%Y-%m-%d %H:%M')} against {base}\n")
    print("| Metric | Result |\n|---|---|")
    for name, value in rows:
        print(f"| {name} | {value} |")


if __name__ == "__main__":
    main()
