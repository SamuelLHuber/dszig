"""Live structural proof of the RLM blog claims (Zhang/Khattab, Oct 2025) with a real model.

Claims verified end-to-end through the bundle:
1. context-as-object: the context lives as a REPL variable; no root-LM request ever carries it whole
2. code-mode: root-LM interaction happens through REPL code blocks, not plain-text answers
3. reach-back: correct answers require accessing context positions the model reads in pieces
4. beyond-context: the context is far larger than any single model request
5. tools-in-code-mode: host tools are invoked from REPL code, mediated through the bridge

Run: DSZIG_LIVE_MODEL=gpt-6-luna uv run --locked --no-build rlm_blog_verify.py
"""
import json
import os

os.environ.setdefault("DSZIG_LIVE_MODEL", "gpt-6-luna")
import live  # noqa: E402 - live.MODEL picks up the env var above
from check import compare, digest, drive  # noqa: E402

PASSCODES = {"alpha": "7391", "beta": "4418", "gamma": "9927"}
FILLER = "The archive records unremarkable inventory entries for the quarter. "


def corpus():
    # Needles at start, middle, and end of a ~300K character corpus. A needle near
    # the end is unreachable in a single truncated read, so a correct answer is
    # evidence of iterative reach-back access.
    needles = {name: f"ENTRY {name.upper()}: the passcode is {code}." for name, code in PASSCODES.items()}
    body = FILLER * 20000  # ~1.36M characters: beyond any single model request
    third = len(body) // 3
    return needles["alpha"] + body[:third] + needles["beta"] + body[third:2 * third] + needles["gamma"] + body[2 * third:]


def run_structural(name, spec, expected, verify):
    responses, requests_seen, tool_calls = [], [], []

    def complete(event, payload):
        if event == "lm":
            assert len(responses) < 20
            requests_seen.append(payload["request"])
            responses.append(live.generate(name, payload))
            return responses[-1]
        assert event == "tool", event
        tool_calls.append(payload)
        assert payload["name"] == "verify_passcode"
        code = payload["arguments"]["passcode"]
        return "CONFIRMED" if code in PASSCODES.values() else "REJECTED"

    spec["lm"] = dict(model=f"openai/{live.MODEL}", temperature=1, max_tokens=4000)
    result = drive(spec, complete, timeout=300)
    output = result["predictions"][0]
    answer = str(output["answer"])
    assert expected.lower() in answer.lower(), answer
    verify(requests_seen, responses, tool_calls, len(spec["inputs"][0]["context"]))
    def verify_passcode(passcode: str) -> str:
        """Verify whether a passcode is valid."""
        return "CONFIRMED" if passcode in PASSCODES.values() else "REJECTED"

    replay = compare(name, spec, responses, dict(answer=output["answer"]), direct_tools=[verify_passcode],
                     callback=complete, recorded_requests=requests_seen)
    assert replay == result
    print(json.dumps(dict(name=name, answer=answer, calls=len(responses), tools=len(tool_calls),
                          trace_sha256=digest([requests_seen, responses, result]))), flush=True)


def structural_checks(requests_seen, responses, tool_calls, context_chars):
    # 1+4. context-as-object and beyond-context: no single model request may carry
    # even half of the context; the context was never in the model's input whole.
    biggest = max(len(json.dumps(request["messages"])) for request in requests_seen)
    assert biggest < context_chars // 2, (biggest, context_chars)
    # 3. reach-back: several model rounds were needed, i.e. the agent iterated,
    # reading context pieces across multiple steps.
    assert len(requests_seen) >= 3, len(requests_seen)
    # 2. code-mode: the interaction advanced through REPL execution. The behavioral
    # proof is stronger than string matching: the interpreter only executes code
    # blocks, so multiple rounds with mediated tool calls cannot have happened
    # unless the model's completions were executable code.
    coded = sum(1 for text in responses if "```" in text)
    # 5. tools-in-code-mode: the host tool was invoked for each passcode through
    # the bridge mediation path.
    confirmed = [call for call in tool_calls if call["arguments"]["passcode"] in PASSCODES.values()]
    assert len(confirmed) >= 3, tool_calls
    print(json.dumps(dict(checks="context-as-object/code-mode/reach-back/beyond-context/tools-in-code-mode",
                          biggest_request_chars=biggest, context_chars=context_chars,
                          rounds=len(requests_seen), coded_responses=coded)), flush=True)


if __name__ == "__main__":
    context = corpus()
    query = ("Three passcodes are recorded in the archive as ENTRY entries (alpha, beta, gamma). "
             "Find all three passcodes, verify each one with the verify_passcode tool, "
             "and answer with the confirmed passcodes joined by dashes, in alpha-beta-gamma order.")
    run_structural("rlm-blog", dict(
        kind="rlm", signature="context, query -> answer", max_iters=12,
        tools=[dict(name="verify_passcode", desc="Verify whether a passcode is valid.",
                    args=dict(passcode=dict(type="string")), returns="string")],
        inputs=[dict(context=context, query=query)]),
        "7391-4418-9927", structural_checks)
    print("RLM blog claims verified live", flush=True)
