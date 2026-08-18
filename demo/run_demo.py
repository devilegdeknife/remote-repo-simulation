"""End-to-end demo of llm-as-a-verifier (https://github.com/llm-as-a-verifier/llm-as-a-verifier).

Runs the package's real `select`, `compare`, and `track` entry points against
the local mock verifier backend (`mock_verifier_server.py`) started by
`run_demo.sh`, so no paid API key is required. Point this script at a real
backend instead by setting `DEEPSEEK_API_KEY` / `VERTEX_API_KEY` /
`OPENAI_BASE_URL` in `.env` (see `.env.example`) and passing
`model="deepseek-v4-flash"` / `"gemini-2.5-flash"` to each call.
"""

import llm_verifier

MODEL = "mock-verifier"

problem = "Write a function that reverses a string."
candidates = [
    "def rev(s): return s[::-1]",
    "def rev(s): return s",
    "def rev(s): return ''.join(sorted(s))",
]
criteria = {"Correctness": "Does the code actually reverse the string?"}


def main():
    print("=" * 72)
    print("1) llm_verifier.select — best-of-N selection")
    print("=" * 72)
    result = llm_verifier.select(
        problem=problem, candidates=candidates, criteria=criteria, model=MODEL
    )
    print(f"Best candidate index: {result.index}")
    print(f"Best candidate:       {result.best!r}")
    print(f"Scores:               {[round(s, 4) for s in result.scores]}")
    print(f"Ranking (best first): {result.ranking}")

    print()
    print("=" * 72)
    print("2) llm_verifier.compare — raw pairwise reward")
    print("=" * 72)
    reward_a, reward_b = llm_verifier.compare(
        problem, candidates[0], candidates[1], criteria=criteria, model=MODEL
    )
    print(f"reward(correct candidate)  = {reward_a:.4f}")
    print(f"reward(identity candidate) = {reward_b:.4f}")

    print()
    print("=" * 72)
    print("3) llm_verifier.track — fine-grained progress tracking")
    print("=" * 72)
    steps = [
        "Read the problem statement",
        "Wrote def rev(s): return s ",
        'Tested: rev("abc") returned "abc"',
        "Changed to def rev(s): return s[::-1]",
        'Tested: rev("abc") returned "cba"',
    ]
    progress = llm_verifier.track(
        problem=problem,
        steps=steps,
        checkpoint_steps=[1, 2, 3, 4, 5],
        n_evaluations=4,
        model=MODEL,
    )
    for step, score in zip(steps, progress.scores):
        print(f"  {score:.4f}  {step}")

    print()
    print(llm_verifier.format_usage(llm_verifier.USAGE)[0])
    for line in llm_verifier.format_usage(llm_verifier.USAGE)[1:]:
        print(line)


if __name__ == "__main__":
    main()
