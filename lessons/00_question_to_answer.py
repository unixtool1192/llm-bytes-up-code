"""Module 0 - Start here: from question to answer.

Asks a running llama-server one question and prints every number the Start Here page quotes, in
the order the page walks through them: the prompt's tokens, prefill time, the first token's
probabilities, the next few choices, the full answer and why it stopped, decode speed, and the
time to first token and total time as a client sees them while the answer streams back. Then it
asks a question outside the model's specialty and prints the first token's probabilities, for the
page's note on what a model knows versus what it says.

Start a server first (see README), then:

    uv run python lessons/00_question_to_answer.py --server http://127.0.0.1:8099
"""

import argparse
import json
import math
import time
import urllib.request

import llmbytes  # noqa: F401  (switches stdout to UTF-8 on Windows, for tokens such as 'Ġ')
from llmbytes.server import LlamaServer

QUESTION = "How do I reverse a list in Python?"
OFF_TOPIC = "What is the capital of France?"


def as_prompt(question: str) -> str:
    """This model's chat template: the layout its instruct version was trained on."""
    return f"### Instruction:\n{question}\n### Response:\n"


def top(cp: dict) -> str:
    return "  ".join(f"{t['token']!r} {100 * math.exp(t['logprob']):.1f}%" for t in cp["top_logprobs"])


def stream_timing(url: str, prompt: str, n_predict: int) -> tuple[float, int, float]:
    """Stream the answer and time it from the client's side, as a chat app would see it."""
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "stream": True, "cache_prompt": False}
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, pieces = None, 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = json.loads(line[5:])
            if data.get("content"):
                pieces += 1
                if first is None:
                    first = time.perf_counter() - t0
            if data.get("stop"):
                break
    return first, pieces, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--max-tokens", type=int, default=600, help="the token limit; the answer should end well before it")
    args = ap.parse_args()
    srv = LlamaServer(args.server, timeout=600)
    if not srv.health():
        raise SystemExit(f"no llama-server answering at {args.server}")

    prompt = as_prompt(QUESTION)
    print("== steps 1-3: the question, the chat template, the tokens ==")
    print(f"  question: {QUESTION!r}")
    print(f"  prompt the model receives: {prompt!r}")
    q = srv.post("/tokenize", {"content": QUESTION, "add_special": False, "with_pieces": True})["tokens"]
    print(f"  the question alone is {len(q)} tokens:")
    for t in q:
        print(f"    {t['piece']!r:12} id {t['id']}")
    p = srv.post("/tokenize", {"content": prompt, "add_special": True, "with_pieces": True})["tokens"]
    print(f"  the whole prompt is {len(p)} tokens: {[t['piece'] for t in p]}")

    srv.complete("Hello", n_predict=4)   # warm-up, so the timings below are not a cold start

    res = srv.complete(prompt, n_predict=args.max_tokens, temperature=0, n_probs=5, post_sampling_probs=False)
    tm = res["timings"]
    steps = res["completion_probabilities"]
    print("\n== step 5: prefill ==")
    print(f"  prefill: {tm['prompt_n']} tokens in {tm['prompt_ms']:.1f} ms")

    print("\n== step 6: the first token ==")
    print(f"  chose {steps[0]['token']!r}   top 5: {top(steps[0])}")

    print("\n== step 7: the next steps ==")
    for i, cp in enumerate(steps[1:6], 2):
        print(f"  step {i}: chose {cp['token']!r:12} {100 * math.exp(cp['logprob']):.1f}%   top 5: {top(cp)}")
    print(f"  decode: {tm['predicted_n']} tokens in {tm['predicted_ms']:.1f} ms = {tm['predicted_per_second']:.1f} tokens/s")

    print("\n== step 8: stopping ==")
    print(f"  stop: {res['stop_type']} after {res['tokens_predicted']} tokens"
          + ("   (eos = the model picked its end-of-sequence token)" if res["stop_type"] == "eos" else ""))

    print("\n== step 9: the answer, streamed ==")
    print("  " + res["content"].rstrip("\n").replace("\n", "\n  "))
    first, pieces, total = stream_timing(srv.url, prompt, args.max_tokens)
    print(f"  streamed: first text after {first * 1000:.0f} ms (time to first token); "
          f"{pieces} pieces of text; whole answer in {total:.1f} s")

    print("\n== what a model knows, and what it says ==")
    off = srv.complete(as_prompt(OFF_TOPIC), n_predict=24, temperature=0, n_probs=5, post_sampling_probs=False)
    print(f"  question: {OFF_TOPIC!r}")
    print(f"  first token top 5: {top(off['completion_probabilities'][0])}")
    print(f"  answer begins: {off['content'].strip()!r}")


if __name__ == "__main__":
    main()
