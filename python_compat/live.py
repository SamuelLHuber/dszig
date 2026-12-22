"""Opt-in host-side live trace generation and exact cross-runtime replay."""
import json
import os
import requests
from check import compare, digest, drive, optimize

MODEL = os.environ.get("DSZIG_LIVE_MODEL", "gpt-5.6-luna")


def generate(name, payload):
    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
        json=dict(model=MODEL, input=payload["messages"], temperature=1, max_output_tokens=4000, store=False),
        timeout=90,
    )
    if response.status_code != 200:
        raise RuntimeError(f"OpenAI returned HTTP {response.status_code}")
    wire = response.json()
    assert wire["status"] == "completed", wire["status"]
    text = "".join(part["text"] for item in wire["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")
    print(name, wire["model"], wire["usage"]["total_tokens"], digest(text), flush=True)
    return text


def run(name, spec, expected):
    responses, requests_seen = [], []

    def complete(event, payload):
        assert event == "lm" and len(responses) < 12
        requests_seen.append(payload["request"])
        responses.append(generate(name, payload))
        return responses[-1]

    spec["lm"] = dict(model=f"openai/{MODEL}", temperature=1, max_tokens=4000)
    result = drive(spec, complete, timeout=300)
    output = result["predictions"][0]
    assert expected.lower() in str(output["answer"]).lower(), output["answer"]
    replay = compare(name, spec, responses, dict(answer=output["answer"]), recorded_requests=requests_seen)
    assert replay == result
    print(json.dumps(dict(name=name, answer=output["answer"], calls=len(responses),
                          trace_sha256=digest([requests_seen, responses, result]))), flush=True)


if __name__ == "__main__":
    run("sum", dict(kind="rlm", signature="context, query -> answer", max_iters=5, inputs=[
        dict(context={"numbers": [1, 2, 3, 4, 5]}, query="What is the sum of the numbers?")]), "15")
    run("subquery", dict(kind="rlm", signature="context, query -> answer", max_iters=5, inputs=[
        dict(context="The quick brown fox jumps over the lazy dog.",
             query="Use llm_query to describe what animal is mentioned as lazy.")]), "dog")
    run("flex", dict(kind="flex", signature="question -> answer", inputs=[
        dict(question="What is 6 times 7? Reply with an integer.")]), "42")
    optimize(lambda data: generate("GEPA/reflection", data))
