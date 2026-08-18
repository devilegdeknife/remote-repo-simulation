Another developer added this line via GitHub web interface.
Another developer added another line via GitHub web interface.

## llm-as-a-verifier demo

`demo/` configures and runs a self-contained demo of
[llm-as-a-verifier](https://github.com/llm-as-a-verifier/llm-as-a-verifier),
a general-purpose LLM verification framework that scores agent trajectories
with fine-grained, logprob-based rewards (best-of-N selection, pairwise
comparison, and step-by-step progress tracking).

llm-as-a-verifier needs a backend that returns token-level logprobs
(DeepSeek, Gemini via Vertex AI, or any OpenAI-compatible server such as
vLLM), which normally means an API key. This demo ships its own local
OpenAI-compatible mock backend (`demo/mock_verifier_server.py`) so it runs
with **no API key required** — real `llm_verifier.select` / `.compare` /
`.track` calls run against it end to end, exercising the package's actual
pivot-tournament selection and score-extraction code, using a simple
heuristic in place of a real model's judgement.

### Run it

```bash
cd demo
./run_demo.sh
```

This creates a local virtualenv, installs `llm-verifier` and `flask`,
starts the mock backend on `127.0.0.1:8000`, and runs
`demo/run_demo.py`, which reproduces the project's Quickstart examples:
selecting the best of 3 candidate string-reversal implementations, scoring
a pair of them directly, and tracking an agent's progress across 5 steps.

### Use a real backend instead

To run the same `demo/run_demo.py` against a real verifier model:

1. Copy [`llm-as-a-verifier`'s `.env.example`](https://github.com/llm-as-a-verifier/llm-as-a-verifier/blob/main/.env.example)
   to `demo/.env` and fill in `DEEPSEEK_API_KEY`, `VERTEX_API_KEY`, or
   `OPENAI_BASE_URL`/`OPENAI_API_KEY`.
2. In `demo/run_demo.py`, change `MODEL` to a real model name (e.g.
   `"deepseek-v4-flash"` or `"gemini-2.5-flash"`).
3. Run `demo/.venv/bin/python demo/run_demo.py` directly (skip
   `run_demo.sh`, which points at the mock backend).
