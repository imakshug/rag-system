# Answer quality review (Phase 11)

Run: `python -m evals.answers --mode hybrid --rerank` on 2026-12-21, final configuration (chunk size 1200, overlap 150, hybrid + rerank over 20 candidates, k=5), model `openai/gpt-6-luna`, dataset sha256 `db17844a…`. Raw output: `evals/results/20261221T142916Z-answers-hybrid-rerank.json` (not committed).

Judgements were made by the assistant by reading each answer against the text of its cited chunks; the five claims most likely to be unsupported (#1, #5, #6, #14, #15) were checked word by word. A person should re-check before these are quoted as final.

## Summary

| Metric | Result |
|---|---|
| Citation validity | 100%: every citation names a retrieved chunk (enforced by `ask`; invented IDs are rejected) |
| Answered (held-out, 15) | 14/15; 1 false refusal |
| Correct (of answered) | 14/14 |
| Fully grounded (of answered) | 12/14; 2 add a small unsupported detail |
| Cites the expected evidence chunk | 10/15 (others cite a different, still supporting, chunk) |
| Refused (unanswerable, 12) | 12/12: 8 by the model, 4 caught by the citation check |
| Latency per answer | p50 9.5 s, p95 18.2 s (retrieval with reranking about 3.5 s, rest model) |
| Cost | 34,300 tokens, $0.0048 for 27 answers (about $0.0002 each) |

## Held-out questions

| # | Question | Answered | Correct | Grounded | Notes |
|---|---|---|---|---|---|
| 1 | How should user passwords be stored? | yes | yes | yes | Cites `tutorial/extra-models.md` ("Never store user's plaintext passwords"), not the expected `oauth2-jwt.md` |
| 2 | How do I generate a random secret key for signing JWTs? | yes | yes | yes | `openssl rand -hex 32` |
| 3 | What must the JSON returned by the token endpoint contain? | yes | yes | yes | |
| 4 | Which class implements the OAuth2 password flow with a bearer token? | yes | yes | yes | |
| 5 | What happens when a request has no HTTP Basic credentials? | yes | yes | yes | 401 plus `WWW-Authenticate: Basic`, both in the cited chunk |
| 6 | How do I compare a username and password safely in Basic auth? | yes | yes | yes | `secrets.compare_digest()`, UTF-8 encoding and timing attacks all in the chunk |
| 7 | How do I start several server processes to use more CPU cores? | yes | yes | yes | Cites the Recap section rather than the evidence chunk |
| 8 | When running on Kubernetes, should each container run several workers? | yes | yes | yes | |
| 9 | What usually takes care of HTTPS certificates in front of the application? | yes | yes | yes | Cites `concepts.md` and `docker.md`, not `https.md` |
| 10 | Should I fix the FastAPI version my app depends on? | yes | yes | yes | |
| 11 | Why copy requirements.txt into the image before the application code? | yes | yes | yes | Cites a neighbouring chunk of `docker.md` |
| 12 | How do I send test requests to my app without starting a server? | no | - | - | False refusal: retrieval did not return the `TestClient` chunk (also a retrieval miss in the held-out run) |
| 13 | How do I swap an authentication dependency for a fake one in tests? | yes | yes | yes | |
| 14 | How do I write a test function that awaits async code? | yes | yes | partly | The code example (`some_async_function`) is illustrative, not from the docs |
| 15 | Can the test client exercise WebSocket endpoints? | yes | yes | partly | "in a `with` statement" is not in the cited text (the docs' example code is not in the corpus) |

## Unanswerable questions

All 12 refused. The model replied `INSUFFICIENT_EVIDENCE` for 8. For 4 (the mascot, AWS Lambda SnapStart, a built-in rate limiter, the maximum number of routes) it wrote an answer without citations, which `ask` rejected as unverified, so no unsupported text reached the user. The citation check is therefore doing real work, not just the prompt.

## Weaknesses found

- Retrieval misses cause false refusals (#12); the answer step cannot recover a chunk that was not retrieved.
- The model sometimes adds plausible detail or example code beyond the sources (#14, #15). Citations are validated per answer, not per claim, so this is not caught automatically.
- Reranking roughly triples answer latency on a laptop CPU; the hosted CPU may be slower.
