"""Hash-pinned external workloads. Execute reviewed fixture helpers and replay through both hosts."""
import ast
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import random
import re
import textwrap
import sqlite3
import sys
from types import SimpleNamespace
from urllib.request import urlopen

import dspy
from dspy.utils.dummies import DummyLM
from check import Interpreter, action, chat, compare, drive, rlm


def source(repo, revision, path, sha):
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
    with urlopen(url, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(url)
    print(url, sha, flush=True)
    return data.decode()


def sections(src, *ranges, **context):
    # Only the reviewed definitions at the locked revision. The original
    # application entrypoints configure external services and credentials.
    lines = src.splitlines()
    body = "\n".join("\n".join(lines[start-1:end]) for start, end in ranges)
    scope = {"dspy": dspy, **context}
    exec("from __future__ import annotations\n" + body, scope)
    return SimpleNamespace(**scope)


def conformance():
    src = source("cmpnd-ai/dspy-interpreters", "f05f3bdca9b2fc543bc3f8512b887e36b90c7e04",
                 "src/dspy_interpreters/checks.py", "2e1b76aa6d726ef8b4f65268035f8ddcf02a222e132ddb165b7999e89f756f0e")
    upstream = sections(src, (244, 346), (380, 411), DummyLM=DummyLM)
    upstream._exercise_rlm(Interpreter)
    upstream._flex_facade_real_consumer(Interpreter)

    def add(left: int, right: int):
        return left + right

    def add_two(value: int):
        return value + 2

    def tool(event, payload):
        assert event == "tool"
        return {"add": add, "add_two": add_two}[payload["name"]](**payload["arguments"])

    integer = {"type": "integer"}
    spec = dict(kind="rlm", signature="question: str -> answer: str", inputs=[dict(question="compute")],
                sub_lm={}, max_iters=2, tools=[dict(name="add", args=dict(left=integer, right=integer))])
    compare("cmpnd/rlm", spec, [action("partial = add(left=20, right=22)\nsemantic = llm_query(prompt='classify')\nprint(partial, semantic)"),
                                "brokered", action("SUBMIT(answer=f'{partial}:{semantic}')")],
            dict(answer="42:brokered"), direct_tools=[add], callback=tool)
    code = next(n.value.strip() for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant)
                and isinstance(n.value, str) and "class ConformanceModule(" in n.value)
    spec = dict(kind="flex", signature="value: int -> result: int", inputs=[dict(value=20)],
                tools=[dict(name="add_two", args=dict(value=integer))], module_src=code)
    result = compare("cmpnd/flex", spec, [chat(result=40)], dict(result=42), direct_tools=[add_two], callback=tool)
    del spec["module_src"]
    restored = drive(dict(spec, state=result["state"]), lambda e, x: chat(result=40) if e == "lm" else tool(e, x))
    assert result == restored


def orders():
    src = source("dbreunig/dspy-monty-interpreter", "a14e29353e458447fbf0ba239caf994a6687fa2a",
                 "scripts/flex_gepa_poc.py", "fc08e321de935ef1213f8dd1492eefd0fbc2d673bd9300873b70c1778d73a01c")
    module = sections(src, (42, 132), random=random, Decimal=Decimal, ROUND_HALF_UP=ROUND_HALF_UP)
    rows = module.make_split(3, 42)
    sig = module.OrderTotal
    spec = dict(kind="flex", signature="order: str -> total_cents: int", signature_name=sig.__name__,
                instructions=sig.instructions, descriptions={k: f.json_schema_extra["desc"] for k, f in sig.fields.items()},
                inputs=[dict(order=r.order) for r in rows])
    result = compare("monty/orders", spec, [chat(total_cents=r.total_cents) for r in rows],
                     dict(total_cents=rows[0].total_cents), reference=lambda _: dspy.Flex(sig))
    assert [r["total_cents"] for r in result["predictions"]] == [r.total_cents for r in rows]


def smoke():
    src = source("dbreunig/dspy-monty-interpreter", "a14e29353e458447fbf0ba239caf994a6687fa2a",
                 "scripts/smoke_rlm.py", "46231772646d88ac3874d179e0d1ca286d542b4ee85a0318b3f817521c69733d")
    lookup = sections(src, (38, 40)).lookup_city_population
    opts = dict(max_iters=5, max_llm_calls=3)
    rlm("monty/product", "numbers: list[int] -> product: int", dict(numbers=[2, 3, 5, 7]),
        "import math\nSUBMIT(product=math.prod(numbers))", dict(product=210), **opts)
    tool = dict(name=lookup.__name__, desc=lookup.__doc__, args=dict(city=dict(type="string")), returns="string")
    spec = dict(kind="rlm", signature="city: str -> population: int", tools=[tool], inputs=[dict(city="Paris")], **opts)
    compare("monty/city", spec, [action("SUBMIT(population=int(lookup_city_population(city)))")],
            dict(population=2161000), direct_tools=[lookup], callback=lambda _, data: lookup(**data["arguments"]))
    spec = dict(kind="rlm", signature="records: dict, key: str -> value: str", max_iters=6, max_llm_calls=3,
                inputs=[dict(records=dict(alpha="1", beta="2"), key=key) for key in ("beta", "gamma")])
    read = action("SUBMIT(value=records[key])")
    result = compare("monty/recovery", spec, [read, read, action("SUBMIT(value='missing')")], dict(value="2"))
    assert result["predictions"][1]["value"] == "missing"


def milestones():
    src = source("codecrack3/Recursive-Language-Models-RLM-with-DSpy", "8870dbf204e99f304287f7fc267a8919b1b2f1ef",
                 "examples/dspy_usage.py", "62ff0253e8bafeca61d77d72e7781e1805491a8afe2226eb73eeab0354c3d3d6")
    data = {}
    exec(textwrap.dedent("\n".join(src.splitlines()[144:153])), data)
    code = """import datetime, re
dates = [datetime.date.fromisoformat(x) for x in re.findall(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', context)]
SUBMIT(answer=str((dates[2] - dates[1]).days))"""
    rlm("codecrack3/milestones", "context, query -> answer",
        dict(context=data["context_with_dates"], query=data["query"]), code, dict(answer="82"))


def incidents():
    def fetch(path, sha):
        return source("e2b-dev/e2b-cookbook", "6ab501a6be246f0385337562e01134f7eda997ea",
                      "examples/dspy-rlms-python/" + path, sha)

    src = fetch("main.py", "cfc472c72f4ecc96e89f88557e2729b6256065ffc6c6da5bf6426a5516e047a9")
    rows = json.loads(fetch("fixtures/incidents.json", "e4a2b00b33ae5b3b8f65e8b72c594e0e646e61518bdf5ffd44b682d270fcda5c"))
    module = sections(src, (16, 33), (54, 85), sqlite3=sqlite3, Counter=Counter)
    sig = module.IncidentAnalysis
    spec = dict(kind="rlm", signature_name=sig.__name__, instructions=sig.instructions,
                descriptions={k: f.json_schema_extra["desc"] for k, f in sig.fields.items()},
                signature="records: list[dict], query: str -> candidate_ids: list[str], queue_incident_ids: list[str], counts_by_region: dict[str, int], summary: str",
                inputs=[dict(records=rows, query=module.QUERY)], sub_lm={})
    code = """import sqlite3
db = sqlite3.connect(':memory:')
db.execute('CREATE TABLE incidents(id,service,status,severity,region)')
db.executemany('INSERT INTO incidents VALUES (:id,:service,:status,:severity,:region)', records)
ids = [r[0] for r in db.execute("SELECT id FROM incidents WHERE service='inference' AND status='resolved' AND severity='high' ORDER BY id")]
flags = llm_query_batched(ids)
selected = [k for k,v in zip(ids, flags) if v == 'yes']
counts = dict(db.execute('SELECT region, count(*) FROM incidents WHERE id IN ('+','.join('?'*len(selected))+') GROUP BY region', selected))
SUBMIT(candidate_ids=ids, queue_incident_ids=selected, counts_by_region=counts, summary='queue buildup')"""
    labels = ["INC-001", "INC-004", "INC-006"]
    def answer(event, payload):
        assert event == "lm"
        if payload["role"] == "task":
            return action(code)
        return "yes" if payload["messages"][-1]["content"] in labels else "no"

    result = drive(spec, answer)["predictions"][0]
    assert module.assess_fixture(rows, SimpleNamespace(**result))["fixture_semantic_labels_match"]
    from check import Oracle
    with dspy.context(lm=Oracle(answer).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        def direct(event, payload):
            if payload["role"] == "task":
                return action(code)
            return "yes" if payload["request"]["messages"][-1]["parts"][0]["text"] in labels else "no"

        original = dspy.RLM(sig, sub_lm=Oracle(direct, "sub").lm())(**spec["inputs"][0])
        assert result == original.toDict()
        print("e2b/incidents", module.assess_fixture(rows, original), flush=True)


def samples():
    src = source("intertwine/dspy-agent-skills", "623dca091e43c9c6485ffff066f60639354ec591",
                 "skills/dspy-rlm-module/example_rlm.py", "266bd56ff03fe764520a4a53ce778b856e75be8f45bfe79d7a1f8ea8dd622466")
    example = sections(src, (19, 43))
    try:
        example.build_rlm()
    except TypeError as exc:
        assert "max_iterations" in str(exc)
    rlm("intertwine/logs", "context, query -> answer",
        dict(context=example.SAMPLE_CONTEXT, query="Count the unique error classes and how many times each appears."),
        "from collections import Counter\nSUBMIT(answer=str(dict(Counter(line.split()[2] for line in context.splitlines() if 'ERROR' in line))))",
        dict(answer="{'DatabaseConnection': 2}"), max_iters=10, max_llm_calls=20)
    guide = source("daytona/guides", "ef806992ccefeb250a7b92c87fd1613cc1dde4e7", "python/dspy-rlms/README.md",
                   "a3972347d3d2d5700ba145fb6400fce65dd479ec2a4e3ce7cd557e30435d5242")
    question = "What is the sum of the first 10 prime numbers?"
    assert question in guide
    rlm("daytona/primes", "question -> answer: str", dict(question=question),
        "SUBMIT(answer=str(sum([2,3,5,7,11,13,17,19,23,29])))", dict(answer="129"))
    notebook = source("miptgirl/miptgirl_medium", "9af97a41207c3ee3341f9a9fc9c4b81a4a34bb34",
                      "dspy_rlm/dspy_rlm.ipynb", "d29e0311bc8d790cb70db5c3c42ee599f18f3c4ec1d7b6cce70531e64ab505c0")
    question = "What were the main AI trends of 2025 based on provided articles? Pay attention to the content not only the titles."
    assert question in notebook
    rlm("miptgirl/articles", "articles, question -> trends: list[str]",
        dict(articles=["agents", "reasoning", "agents"], question=question),
        "SUBMIT(trends=sorted(set(articles)))", dict(trends=["agents", "reasoning"]))


def typed_spec(kind, sig, signature, inputs):
    return dict(kind=kind, signature=signature, signature_name=sig.__name__,
                instructions=sig.instructions, inputs=inputs,
                descriptions={k: f.json_schema_extra["desc"] for k, f in sig.fields.items()})


def factorio():
    src = source("ukituki/dspy-factorio", "60adee1436d0a79cbed9fb4848c2289ee52a4884",
                 "dspy_factorio/agent.py", "a59a1721ae0dbd4852b32a6c6730f2442b6038c41adc31987730b957d2af599e")
    sig = sections(src, (27, 55)).FactorioProgrammer
    spec = typed_spec("flex", sig, "goal, observation, inventory_hint -> program",
                      [dict(goal="Mine iron", observation="Ready", inventory_hint="Check inventory")])
    output = dict(program="print(inspect_inventory())")
    compare("factorio/step", spec, [chat(**output)], output, reference=lambda _: dspy.Flex(sig))


def fleet():
    src = source("Qredence/fleet-rlm", "55d08ff626fd15e58ad04ab90c6bf55d0ea39408",
                 "backend/src/fleet_rlm/rlm.py", "a507e0b3ba96dfb477263f775686681a8013e3ddab7fcbd05fbe6476ebf94a47")
    sig = sections(src, (27, 81)).WorkspaceTask
    signature = ("task, files_manifest: list[dict], memories: list[str], active_skills, "
                 "prior_turns: list[dict[str,str]] -> answer, artifact_paths: list[str]")
    rows = [dict(task="Repeat my earlier message", prior_turns=[dict(user="hello", assistant="hi")],
                 memories=[], files_manifest=[], active_skills="")]
    output = dict(answer="hello", artifact_paths=[])
    compare("fleet/rlm", typed_spec("rlm", sig, signature, rows),
            [action("SUBMIT(answer=prior_turns[0]['user'], artifact_paths=[])")], output,
            reference=lambda _: dspy.RLM(sig))
    compare("fleet/flex", typed_spec("flex", sig, signature, rows),
            [chat(**output)], output, reference=lambda _: dspy.Flex(sig))


def invoices():
    src = source("hung-phan/prototypes", "2fb9e709353ca0903c096884593640e476277664",
                 "dspy-bedrock/src/dspy_bedrock/scenarios.py", "8ba4096141e677e2815ecda8a468e11409df04766be0decb81a52931e902422f")
    module = sections(src, (138, 250), re=re)
    sig = module.InvoiceTotal
    spec = typed_spec("flex", sig, "footer -> total_cents: int, currency",
                      [dict(footer=footer) for footer in module.FOOTERS])
    lines = [module.grand_total_line(footer) for footer in module.FOOTERS]
    expected = [dict(total_cents=module.parse_amount_cents(line), currency=module.detect_currency(line)) for line in lines]
    spec["max_predictor_calls"] = 8
    result = compare("bedrock/invoices", spec, [chat(**r) for r in expected], expected[0],
                     reference=lambda _: dspy.Flex(sig, max_predictor_calls=8))
    assert result["predictions"] == expected
    # Run the repository's own parsing functions as the optimized procedure.
    helpers = textwrap.indent("\n".join(src.splitlines()[137:240]), "        ")
    code = """class Invoice(dspy.Module):
    def forward(self, footer):
        import re
""" + helpers + """
        line = grand_total_line(footer)
        return dspy.Prediction(total_cents=parse_amount_cents(line), currency=detect_currency(line))"""

    def bound(_):
        program = dspy.Flex(sig, max_predictor_calls=8)
        program._bind_code(code)
        return program
    result = compare("bedrock/procedure", dict(spec, module_src=code), [], expected[0], reference=bound)
    assert result["predictions"] == expected


def review():
    src = source("AsyncFuncAI/AsyncReview", "0c9cd438b1682befc4f3e56b150f9840f1baf745",
                 "cr/diff_rlm.py", "ef9e6a57d99d944bb5906998aaed0a7c2727bcde0c2971c28a0f7b02076754ed")
    context = sections(src, (33, 64))._build_patch_context([dict(path="main.py", additions=1, patch="+print('ok')")])
    signature = "diff_context, pr_info, selection, conversation, question -> answer, citations"
    assert signature in src
    rlm("async-review/diff", signature,
        dict(diff_context=context, pr_info="", selection="", conversation="", question="Which file changed?"),
        "name=diff_context.split('## File: ')[1].split()[0]\nSUBMIT(answer=name,citations='[]')",
        dict(answer="main.py", citations="[]"))


def contract():
    src = source("aliirz/dspy-mostly-harmless-code", "95f74fcf83ff92e147f6577e6fa47033656e10eb",
                 "ch08_rlm/contract_engine.py", "6d73cd5862530bc6da34c7be22580703108e424327d2a3653afeabecda705b0a")
    fixture = sections(src, (115, 212))
    rlm("contracts/liability", "contract -> liability_cap", dict(contract=fixture.SAMPLE_CONTRACT),
        "import re\nSUBMIT(liability_cap=re.search(r'THREE .* MONTH PERIOD', contract).group())",
        dict(liability_cap="THREE (3) MONTH PERIOD"), max_iters=12, max_llm_calls=20)


def opspam():
    src = source("cmpnd-ai/dspy-side-questions", "aa88a32bd7e0a1a945e952726cf2b60f8b66123f",
                 "experiments/gepa/run.py", "f8dd08039df832cd3ee15a5f410b82b051ca9a3ecfa17cbf8a817347896b4621")
    assert "student = dspy.Flex(sig)" in src
    spec = dict(kind="flex", signature="review -> verdict: Literal['Deceptive','Truthful']",
                inputs=[dict(review="Our second floor room overlooked the park.")])
    compare("side-questions/opspam", spec, [chat(verdict="Truthful")], dict(verdict="Truthful"))


if __name__ == "__main__":
    for case in (conformance, orders, smoke, milestones, samples, incidents, factorio, fleet, invoices,
                 review, contract, opspam):
        if len(sys.argv) == 1 or case.__name__ in sys.argv:
            case()
