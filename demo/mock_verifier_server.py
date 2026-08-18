"""Local OpenAI-compatible verifier backend for the llm-as-a-verifier demo.

llm-as-a-verifier (https://github.com/llm-as-a-verifier/llm-as-a-verifier)
scores candidates by reading token-level logprobs off a real LLM backend
(DeepSeek, Gemini/Vertex, or any OpenAI-compatible server such as vLLM).
This repo's sandbox has no paid API key configured, so this script stands in
for that backend: a tiny Flask server that implements the same
`/v1/chat/completions` contract llm_verifier's `call_openai` path expects —
including the `continue_final_message` score-tag prefill trick used by
`select`/`compare`, and the plain-text `<c1>...</c1>` checkpoint format used
by `track`/`ProgressTracker` — so the real llm_verifier package can run its
real selection/tournament/progress-tracking code end to end against it.

The "judging" itself is a simple heuristic over the candidate text (does it
contain the correct string-reversal slice, etc.) — good enough to produce a
sensible ranking for the Quickstart demo, not a stand-in for an actual LLM.

Run standalone:  python mock_verifier_server.py --port 8000
"""

import argparse
import math
import re
import time

from flask import Flask, jsonify, request

app = Flask(__name__)

GRANULARITY = 20
LETTERS = [chr(65 + i) for i in range(GRANULARITY)]  # A (best) .. T (worst)
VALUE_OF = {letter: float(GRANULARITY - i) for i, letter in enumerate(LETTERS)}

TRAJECTORY_RE = re.compile(
    r"\*\*Trajectory A:\*\*\n(.*?)\n\n\*\*Trajectory B:\*\*\n(.*?)\n\n\*\*Rating Scale",
    re.S,
)
CHECKPOINT_RE = re.compile(r"Checkpoint (\d+) = state right after Agent Step (\d+)")
AGENT_STEP_RE = re.compile(
    r"=== Agent Step (\d+) ===\n(.*?)(?=\n=== Agent Step \d+ ===|\Z)", re.S
)


def quality(candidate_text: str) -> float:
    """Heuristic 1-20 quality score standing in for a real judge model."""
    text = candidate_text.lower()
    if "[::-1]" in text:
        return 20.0
    if "sorted(" in text:
        return 6.0
    return 3.0


def letter_for(value: float) -> str:
    index = GRANULARITY - int(round(value))
    index = max(0, min(GRANULARITY - 1, index))
    return LETTERS[index]


def score_distribution(value: float, temperature: float = 0.7):
    """Log-probabilities over all 20 scale letters, peaked at `value`."""
    logits = {l: -abs(VALUE_OF[l] - value) * temperature for l in LETTERS}
    top = max(logits.values())
    exps = {l: math.exp(v - top) for l, v in logits.items()}
    total = sum(exps.values())
    return {l: math.log(p / total) for l, p in exps.items()}


def extract_trajectories(prompt_text: str):
    match = TRAJECTORY_RE.search(prompt_text or "")
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def message_text(message) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") for p in content if isinstance(p, dict)]
    return "\n".join(parts)


def progress_step_quality(cumulative_text: str) -> int:
    """Heuristic checkpoint quality (0 = no progress, 19 = verified done) on
    the progress-tracking A..T scale (A=0 here, unlike the pairwise scale)."""
    if 'returned "cba"' in cumulative_text:
        return 19  # fix applied and verified correct
    if "[::-1]" in cumulative_text:
        return 13  # fix applied, not yet verified
    if 'returned "abc"' in cumulative_text:
        return 2  # verified still wrong
    return 0  # no meaningful progress yet


def handle_progress(prompt_text: str) -> str:
    checkpoints = CHECKPOINT_RE.findall(prompt_text)
    steps = {int(k): body for k, body in AGENT_STEP_RE.findall(prompt_text)}
    lines = []
    for i_str, k_str in checkpoints:
        i, k = int(i_str), int(k_str)
        cumulative = "\n".join(steps[s] for s in range(1, k + 1) if s in steps)
        letter = LETTERS[progress_step_quality(cumulative)]
        lines.append(f"<c{i}>{letter}</c{i}>")
    return "\n".join(lines)


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    body = request.get_json(force=True)
    messages = body["messages"]
    model = body.get("model", "mock-verifier")

    prompt_text = message_text(messages[0])
    last = messages[-1]
    is_prefill = last.get("role") == "assistant" and body.get(
        "continue_final_message"
    )

    if is_prefill:
        # select()/compare() step 2: prefill "...\n<score_A>" or
        # "...\n<score_B>" and read the letter distribution at that position.
        last_text = message_text(last).rstrip()
        tag = next(
            (t for t in ("<score_A>", "<score_B>") if last_text.endswith(t)), None
        )
        traj_a, traj_b = extract_trajectories(prompt_text)
        target_text = traj_a if tag == "<score_A>" else traj_b
        value = quality(target_text)
        dist = score_distribution(value)
        letter = letter_for(value)
        top_logprobs = [
            {"token": l, "logprob": lp, "bytes": None}
            for l, lp in sorted(dist.items(), key=lambda kv: -kv[1])
        ]
        message = {"role": "assistant", "content": letter}
        logprobs = {
            "content": [
                {
                    "token": letter,
                    "logprob": dist[letter],
                    "bytes": None,
                    "top_logprobs": top_logprobs,
                }
            ]
        }
        finish_reason = "length"
        completion_tokens = 1
    elif "<score_A>" in prompt_text:
        # select()/compare() step 1: free-form analysis text. llm_verifier
        # discards this and always re-reads scores via the prefill step
        # above, so any short, tag-free response unblocks it.
        message = {
            "role": "assistant",
            "content": "Reviewing both trajectories against the stated criterion.",
        }
        logprobs = None
        finish_reason = "stop"
        completion_tokens = 12
    elif CHECKPOINT_RE.search(prompt_text):
        # track()/ProgressTracker: one call answers every checkpoint inline
        # as "<c1>LETTER</c1>...<cN>LETTER</cN>"; llm_verifier's text-based
        # fallback parser reads it directly (no logprobs needed here).
        content = handle_progress(prompt_text)
        message = {"role": "assistant", "content": content}
        logprobs = None
        finish_reason = "stop"
        completion_tokens = len(content.split())
    else:
        message = {"role": "assistant", "content": "OK"}
        logprobs = None
        finish_reason = "stop"
        completion_tokens = 1

    return jsonify(
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "logprobs": logprobs,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_text.split()),
                "completion_tokens": completion_tokens,
                "total_tokens": len(prompt_text.split()) + completion_tokens,
            },
        }
    )


@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify(
        {"object": "list", "data": [{"id": "mock-verifier", "object": "model"}]}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port)
