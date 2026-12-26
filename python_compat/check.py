"""Differential gate. Run from python_compat after building the bundle."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import difflib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "zig-out"
DRIVER = OUT / "bin/dszig-python"
BUNDLE = OUT / "python-compat"
os.environ.update(DENO_DIR=str(ROOT / ".venv/deno"), DSPY_CACHEDIR=str(ROOT / ".venv/cache"))

import dspy
from dspy.adapters.base import Prompt, prompt_to_openai_messages
from dspy._vendor.lm15 import serde
from dspy.lm15 import Message, Response, Usage

PACKAGES = ("pillow", "numpy", "pandas", "pyarrow", "sqlite3")
COUNT = """class Count(dspy.Module):
    def forward(self, text):
        from collections import Counter
        return dspy.Prediction(total=Counter(text)['a'])"""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def drive(spec, callback=None, *, timeout=120, memory=2048, failure=None):
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
        [DRIVER, BUNDLE, str(timeout), str(memory)], stdin=-1, stdout=-1, stderr=log, env={}, text=True
    ) as child:
        try:
            outgoing = spec
            while True:
                child.stdin.write(json.dumps(outgoing) + "\n")
                child.stdin.flush()
                line = child.stdout.readline()
                if not line:
                    status = child.wait(timeout=10)
                    log.seek(0)
                    error = log.read()
                    assert failure and failure in error and status != 0, error[-2000:]
                    return None
                event, raw = line.split("\t", 1)
                value = json.loads(raw)
                if event in ("result", "error"):
                    assert child.wait(timeout=10) == 0
                    if failure:
                        assert event == "error" and value["error"] == failure, value
                    else:
                        assert event == "result", value
                    return value
                assert callback, event
                outgoing = callback(event, value)
        finally:
            if child.poll() is None:
                child.terminate()


def chat(**fields):
    return "\n\n".join(f"[[ ## {key} ## ]]\n{value}" for key, value in fields.items()) + "\n\n[[ ## completed ## ]]"


def action(code):
    return chat(plan="execute", code=code)


class Interpreter(dspy.PythonInterpreter):
    def __init__(self, **kwargs):
        super().__init__(sandbox_packages=PACKAGES, **kwargs)


class Oracle:
    """Use DSPy's own request path and Deno runtime outside the bundle."""
    def __init__(self, reply, role="task"):
        self.reply = reply
        self.role = role

    def complete(self, request):
        prompt = Prompt(messages=request.messages, system=request.system)
        result = self.reply("lm", dict(role=self.role, request=serde.request_to_dict(request),
                                       messages=prompt_to_openai_messages(prompt)))
        return Response(id=None, model=request.model, message=Message.assistant(result), finish_reason="stop",
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    def lm(self, model="dszig/host", **options):
        # Mirror real dspy.LM passthrough: absent config means the provider
        # default. The oracle must not hardcode values real DSPy omits.
        return dspy.BaseLM(model=model, cache=False, num_retries=options.pop("num_retries", 3),
                           engine=self, async_engine=AsyncOracle(self.reply, self.role), **options)


class AsyncOracle(Oracle):
    async def complete(self, request):
        return super().complete(request)


def compare(name, spec, replies, expected, *, direct_tools=(), callback=None, reference=None,
            direct_inputs=None, recorded_requests=None):
    requests = []
    sequence = iter(replies)

    def answer(event, payload):
        if event == "lm":
            requests.append([payload["role"], payload["request"]])
            return next(sequence)
        return callback(event, payload)

    with dspy.context(lm=Oracle(answer).lm(**spec.get("lm", {})),
                      adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        if reference:
            program = reference(answer)
        elif spec["kind"] == "flex":
            program = dspy.Flex(spec["signature"], tools=list(direct_tools),
                                max_predictor_calls=spec.get("max_predictor_calls", 100))
            if "module_src" in spec:
                program._bind_code(spec["module_src"])
        else:
            kwargs = {k: spec[k] for k in ("max_iters", "max_llm_calls", "max_output_chars") if k in spec}
            if "sub_lm" in spec:
                kwargs["sub_lm"] = Oracle(answer, "sub").lm()
            program = dspy.RLM(spec["signature"], tools=list(direct_tools), **kwargs)
        predictions = []
        for inputs in deepcopy(direct_inputs or spec["inputs"]):
            pred = asyncio.run(program.acall(**inputs)) if spec.get("acall") else program(**inputs)
            predictions.append(pred.toDict())
        state = program.dump_state()

    assert len(requests) == len(replies), name
    if recorded_requests is not None:
        assert [request for role, request in requests] == recorded_requests, name
    original = requests.copy()
    sequence = iter(replies)
    requests.clear()
    result = drive(spec, answer)
    if requests != original:
        diff = difflib.unified_diff(canonical(original).split("\\n"), canonical(requests).split("\\n"))
        raise AssertionError(name + "\n" + "\n".join(diff)[:2000])
    assert result["state"] == state, (name, "state")
    assert result["predictions"] == predictions, (name, result["predictions"][0].keys(), predictions[0].keys())
    for key, val in expected.items():
        assert predictions[0][key] == val, (name, key, predictions[0][key])
    print(name, len(requests), digest([requests, predictions, state]), flush=True)
    return result


def rlm(name, signature, inputs, code, expected, **options):
    spec = dict(kind="rlm", signature=signature, inputs=[inputs], **options)
    compare(name, spec, [action(code)], expected)


def examples():
    rlm("docs/factorial", "question -> answer",
        dict(question="What is 12 factorial divided by the sum of primes below 30?"),
        "import math\nSUBMIT(answer=str(math.factorial(12)/sum([2,3,5,7,11,13,17,19,23,29])))",
        dict(answer=str(math.factorial(12)/129)))
    rlm("docs/logs", "logs -> error_count: int, critical_errors: list[str]",
        dict(logs="ERROR A\nCRITICAL B\nERROR C"),
        "SUBMIT(error_count=logs.count('ERROR'), critical_errors=[x for x in logs.splitlines() if 'CRITICAL' in x])",
        dict(error_count=2, critical_errors=["CRITICAL B"]))
    rlm("docs/large-report", "document, question -> answer",
        dict(document=" " * 500000 + "USD 3200", question="What is the total revenue mentioned?"),
        "SUBMIT(answer=document.strip())", dict(answer="USD 3200"), max_iters=10)
    rlm("blog/miller-logs", "logs, question -> answer", dict(logs="A\nB\nA", question="Count A"),
        "SUBMIT(answer=str(logs.splitlines().count('A')))", dict(answer="2"))
    rlm("blog/miller-code-tree", "code_tree: dict, feature -> relevant_filepaths: list[str]",
        dict(code_tree={"a.py": "invoices", "b.py": "logging"}, feature="logging"),
        "SUBMIT(relevant_filepaths=[path for path, src in code_tree.items() if feature in src])",
        dict(relevant_filepaths=["b.py"]))
    compare("docs/invoice", dict(kind="flex", signature="invoice: str -> total_cents: int",
                                 inputs=[dict(invoice="2 widgets @ $3.50, shipping $1.00")]),
            [chat(total_cents=800)], dict(total_cents=800))
    compare("blog/flex", dict(kind="flex", signature="question: str -> answer: str",
                              inputs=[dict(question="What is 2 + 2?")]), [chat(answer=4)], dict(answer="4"))
    compare("blog/same-place", dict(kind="flex", signature="address_analysis: str -> is_same: bool",
                                    inputs=[dict(address_analysis="12 Main Street / 12 Main St")]),
            [chat(is_same=True)], dict(is_same=True))


def semantics():
    spec = dict(kind="rlm", signature="text -> total: int, reply", sub_lm={}, inputs=[dict(text="abracadabra")])
    compare("nested", spec, [action("from collections import Counter\nc=Counter(text)\nprint(c)"),
                             action("import dspy\na=dspy.Predict('q -> answer')(q=text)\nSUBMIT(total=c['a'], reply=a.answer)"),
                             chat(answer="nested")], dict(total=5, reply="nested"))
    spec = dict(kind="rlm", signature="question -> answer", inputs=[dict(question="test")])
    compare("recovery", spec, [action("raise ValueError('retry')"), action("SUBMIT(wrong='missing')"),
                               action("SUBMIT(answer='ok')")], dict(answer="ok"))
    compare("fallback", dict(spec, max_iters=1, max_output_chars=20),
            [action("print('long'*100)"), chat(answer="extracted")], dict(answer="extracted"))
    compare("budget", dict(spec, max_llm_calls=1, sub_lm={}),
            [action("print(llm_query('one')); print(llm_query('two'))"), "ok",
             action("SUBMIT(answer='limit')")], dict(answer="limit"))
    compare("batched", dict(spec, sub_lm={}),
            [action("SUBMIT(answer=','.join(llm_query_batched(['one','two'])))"), "ok", "ok"],
            dict(answer="ok,ok"))
    fresh = dict(kind="flex", signature="text -> total: int", inputs=[dict(text="a"), dict(text="aaaa")],
                 module_src=COUNT.replace("from collections", "assert not hasattr(self, 'seen')\n        self.seen=True\n        from collections"))
    assert compare("fresh", fresh, [], dict(total=1))["predictions"][1]["total"] == 4
    drive(dict(fresh, module_src="class invalid("), failure="SyntaxError")
    drive(dict(fresh, module_src=COUNT.replace("total=", "wrong=")), failure="CodeInterpreterError")
    assert drive(dict(kind="interpreter", steps=[dict(code="x=7"), dict(code="print(x*6)")]))[-1]["output"] == "42\n"
    stuck = dict(kind="interpreter", steps=[dict(code="while True: pass")])
    drive(stuck, timeout=3, failure="Timeout")
    drive(stuck, memory=128, failure="MemoryLimit")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda n: drive(dict(kind="interpreter", steps=[
            dict(code=f"x={n}"), dict(code="print(x)")]))[-1]["output"], [42, 73]))
        assert results == ["42\n", "73\n"]
    print("limits and isolation passed", flush=True)


def isolation():
    source = """class Nested(dspy.Module):
    def forward(self, value):
        import builtins, sys
        def halve(n: int) -> int:
            return n // 2
        rlm = dspy.RLM("value: int -> result: int", max_iters=2, tools=[halve])
        answer = rlm(value=value).result
        assert not hasattr(builtins, 'leaked') and 'leaked' not in sys.modules
        return dspy.Prediction(result=answer)"""
    spec = dict(kind="flex", signature="value: int -> result: int", module_src=source,
                max_predictor_calls=3, inputs=[dict(value=40)])
    code = """import builtins, sys
builtins.leaked = sys.modules['leaked'] = True
SUBMIT(result=halve(n=value) + (2 if llm_query('two?') else 0))"""
    compare("nested-rlm", spec, [action(code), "2"], dict(result=22))
    source = """class Repeat(dspy.Module):
    def forward(self, value):
        p = dspy.Predict('value: int -> result: int')
        for i in range(value):
            result = p(value=i)
        return result"""
    spec.update(module_src=source, max_predictor_calls=2, inputs=[dict(value=2), dict(value=2)])
    compare("fresh-budget", spec, [chat(result=1)] * 4, dict(result=1))
    calls = []

    def answer(event, data):
        assert event == "lm"
        calls.append(data)
        return chat(result=1)

    with dspy.context(lm=Oracle(answer).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        program = dspy.Flex(spec["signature"], max_predictor_calls=2)
        program._bind_code(source)
        try:
            program(value=3)
        except dspy.CodeInterpreterError as exc:
            expected = dict(error=type(exc).__name__, message=str(exc))
        else:
            raise AssertionError("DSPy exceeded the predictor budget")
    assert len(calls) == 2 and "budget (2)" in expected["message"]
    calls.clear()
    error = drive(dict(spec, inputs=[dict(value=3)]), answer, failure=expected["error"])
    assert len(calls) == 2 and error == expected
    history = dict(messages=[dict(question="before", answer="old")])
    spec = dict(kind="rlm", signature="question -> answer", acall=True, history_processor=True,
                inputs=[dict(question="now", history=history)])
    seen = []

    def trim(event, data):
        assert event == "history"
        seen.append(data)
        return dict(messages=[])

    def direct(_):
        return dspy.RLM(spec["signature"], history_processor=lambda h: dspy.History(**trim("history", h.model_dump())))

    compare("async-history", spec, [action("SUBMIT(answer='new')")], dict(answer="new"),
            callback=trim, reference=direct)
    assert seen == [history, history], seen


def optimize(reflect=None):
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        return int(gold.total == pred.total)

    opts = dict(max_metric_calls=4, reflection_minibatch_size=1)
    train, val = [dict(text="aa", total=2)], [dict(text="aba", total=2)]
    signature = "text -> total: int"
    instructions = "Count the lowercase letter a in text. Return that count as total."
    calls, scores = [], []
    proposals = []

    def answer(event, data):
        if event == "metric":
            assert data["program_trace"] is not None
            scores.append(int(data["gold"]["total"] == data["prediction"]["total"]))
            return scores[-1]
        calls.append([data["role"], data["request"]])
        if data["role"] != "reflection":
            return chat(total=0)
        if not proposals:
            proposals.append(reflect(data) if reflect else chat(revised_source=COUNT))
        return proposals[0]

    with dspy.context(lm=Oracle(answer).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        optimizer = dspy.GEPA(metric=metric, num_threads=1, track_stats=True,
                              reflection_lm=Oracle(answer, "reflection").lm(), **opts)
        student = dspy.Flex(dspy.Signature(signature, instructions))
        original = optimizer.compile(student, trainset=[dspy.Example(**train[0]).with_inputs("text")],
                                     valset=[dspy.Example(**val[0]).with_inputs("text")])
        reference = json.loads(canonical(original.detailed_results.to_dict()))
        expected = calls.copy()
        calls.clear()
        base = dict(kind="flex", signature=signature, instructions=instructions, inputs=[dict(text="abracadabra")])
        result = drive(dict(base, compile=dict(trainset=train, valset=val, options=opts)), answer)
        assert result["state"] == original.dump_state()
        assert result["stats"] == reference, (result["stats"].keys(), reference.keys())
        assert scores == [0, 0, 1, 1] and reference["total_metric_calls"] == 4
        assert reference["parents"] == [[None], [0]] and reference["val_aggregate_scores"] == [0, 1]
        assert calls == expected
        loaded = dspy.Flex(dspy.Signature(signature, instructions))
        loaded.load_state(result["state"])
        assert loaded(text="abracadabra").total == 5
        assert drive(dict(base, state=original.dump_state()))["predictions"] == result["predictions"] == [{"total": 5}]
        print("GEPA", scores, digest([calls, result]), flush=True)

    # Custom instruction proposers run inside the sandbox from source: pure Python
    # over serializable GEPA state, exactly like real DSPy in-process. The student
    # is a plain Predict so the instruction proposer actually fires (a Flex student
    # optimizes source code instead and would never engage it).
    proposer_src = """def proposer(candidate, reflective_dataset, components_to_update):
    return {name: "Custom proposer instruction." for name in components_to_update}
"""
    calls2 = []

    def answer2(event, data):
        if event == "metric":
            return int(data["gold"]["total"] == data["prediction"]["total"])
        calls2.append([data["role"], data["request"]])
        # Programs carrying the custom instruction behave correctly; the seed does
        # not. GEPA must select the custom-proposed candidate, so the marker
        # instruction landing in the final state is proof the proposer ran.
        if "Custom proposer instruction." in json.dumps(data["request"]):
            return chat(total=2)
        return chat(total=0)

    namespace = {}
    exec(proposer_src, namespace)
    popts = dict(max_metric_calls=4, reflection_minibatch_size=1)
    with dspy.context(lm=Oracle(answer2).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        optimizer = dspy.GEPA(metric=metric, num_threads=1, track_stats=True,
                              instruction_proposer=namespace["proposer"],
                              reflection_lm=Oracle(answer2, "reflection").lm(), **popts)
        student = dspy.Predict(signature)
        original2 = optimizer.compile(student, trainset=[dspy.Example(**train[0]).with_inputs("text")],
                                      valset=[dspy.Example(**val[0]).with_inputs("text")])
        assert "Custom proposer instruction." in original2.dump_state()["signature"]["instructions"], \
            "the custom proposer never fired"
        # The bridge evaluates the compiled program on the spec inputs after
        # compile; mirror that here so the call sequences line up.
        original2(text="abracadabra")
        expected2 = calls2.copy()
        reference2 = json.loads(canonical(original2.detailed_results.to_dict()))
        calls2.clear()
        pbase = dict(kind="predict", signature=signature, inputs=[dict(text="abracadabra")])
        result2 = drive(dict(pbase, compile=dict(trainset=train, valset=val, options=popts,
                                                 instruction_proposer_src=proposer_src)), answer2)
        assert result2["state"] == original2.dump_state(), "custom proposer state"
        assert result2["stats"] == reference2, "custom proposer stats"
        assert calls2 == expected2, "custom proposer calls"
        assert "Custom proposer instruction." in result2["state"]["signature"]["instructions"]
        print("GEPA custom proposer", digest([calls2, result2]), flush=True)


def advanced():
    from dspy.teleprompt.gepa.gepa_utils import DspyAdapter

    train = [dict(text="aa", total=2), dict(text="error", total=0)]
    rows = [dspy.Example(**r).with_inputs("text") for r in train]
    signature = "text -> total: int"
    base = dict(kind="flex", signature=signature)
    runtime_error = COUNT.replace("from collections", "assert text != 'error'\n        from collections")

    def metric(gold, pred, **kwargs):
        return int(pred.total == gold.total)

    def score(event, data):
        assert event == "metric"
        return int(data["prediction"]["total"] == data["gold"]["total"])

    with dspy.context(lm=Oracle(score).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
        adapter = DspyAdapter(dspy.Flex(signature), metric, {}, failure_score=-1, num_threads=1)
        for src, expected in (("class Broken(", [-1, -1]), (runtime_error, [1, -1])):
            candidate = {"self": src}
            config = dict(trainset=train, candidate=candidate, options=dict(failure_score=-1))
            result = drive(dict(base, compile=config), score)
            assert result["stats"]["scores"] == adapter.evaluate(rows, candidate).scores == expected
    print("GEPA failure alignment passed", flush=True)

    def callback(event, data):
        if event == "propose":
            assert data["components_to_update"] == ["self"]
            assert "Feedback" in data["reflective_dataset"]["self"][0]
            return {"self": COUNT}
        if event == "lm":
            return chat(total=0)
        return score(event, data)

    cfg = dict(trainset=train[:1], valset=train[:1], code_proposer=True,
               options=dict(max_metric_calls=4, reflection_minibatch_size=1))
    result = drive(dict(base, compile=cfg), callback)
    assert result["state"]["module_src"] == COUNT
    print("GEPA host proposal passed", flush=True)
    pipeline = dict(kind="pipeline", signature="question -> total: int",
                    stages=[dict(kind="predict", signature="question -> text"), dict(base, module_src=COUNT)])
    cfg = dict(trainset=[dict(question="aa", total=2)], valset=[dict(question="aa", total=2)],
               options=dict(max_metric_calls=1))
    def pipeline_reply(event, data):
        if event == "lm":
            return chat(text="aa")
        return score(event, data)
    result = drive(dict(pipeline, compile=cfg), pipeline_reply)
    components = result["stats"]["candidates"][0]
    assert set(components.values()) == {COUNT, "Given the fields `question`, produce the fields `text`."}, components
    print("mixed", list(components), flush=True)
    restored = drive(dict(pipeline, state=result["state"], inputs=[dict(question="aa")]), pipeline_reply)
    assert restored["predictions"] == [dict(total=2)]

    spec = dict(kind="rlm", signature="text -> total: int", inputs=[dict(text="aa")])
    def rlm_reply(event, payload):
        if event == "history":
            return payload
        if event == "lm":
            return action("SUBMIT(total=text.count('a'))")
        return score(event, payload)
    result = drive(dict(spec, history_processor=True), rlm_reply)
    assert result["predictions"][0]["total"] == 2

    spec = dict(base, inputs=[dict(text="a")], lm=dict(model="test/config", max_tokens=81), set_lm=True)
    configured = drive(spec, lambda *_: chat(total=1))
    assert configured["state"]["lm"]["model"] == "test/config"
    restored = drive(dict(base, inputs=spec["inputs"], state=configured["state"]), lambda *_: chat(total=1))
    assert restored == configured
    assert drive(dict(base, state=restored["state"], reset=True))["state"]["lm"] is None
    typed = dict(kind="flex", signature="text -> person: Person", types=dict(Person=dict(name="str", age="int")),
                 inputs=[dict(text="Alice")], module_src="""class People(dspy.Module):
    def forward(self, text):
        return dspy.Prediction(person=dict(name=text, age=22))""")
    assert drive(typed)["predictions"] == [dict(person=dict(name="Alice", age=22))]
    print("configured model, reset, typed output passed", flush=True)


def errors():
    """Mediated LM errors must surface with the same type and retry count as real DSPy."""
    from dspy.utils import exceptions

    def real_outcome(name):
        cls = getattr(exceptions, name)
        calls = []

        class FailEngine:
            def complete(self, request):
                calls.append(1)
                raise cls(message="boom")

        class AsyncFail:
            async def complete(self, request):
                raise cls(message="boom")

        lm = dspy.BaseLM(model="openai/x", cache=False, num_retries=3, engine=FailEngine(), async_engine=AsyncFail())
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            try:
                dspy.Predict("question -> answer")(question="hi")
                return None, len(calls)
            except Exception as exc:
                return type(exc).__name__, len(calls)

    def bridge_outcome(name):
        calls = []

        def callback(event, payload):
            calls.append(event)
            return dict(error=name, message="boom")

        spec = dict(kind="rlm", signature="question -> answer", max_iters=2,
                    inputs=[dict(question="hi")], lm=dict(model="openai/x"))
        drive(spec, callback, failure=name)
        return name, len(calls)

    for name in ("LMRateLimitError", "LMServerError", "LMUnexpectedError", "LMAuthError", "ContextWindowExceededError"):
        real, bridge = real_outcome(name), bridge_outcome(name)
        assert real == bridge, (name, real, bridge)
        print("error parity", name, real, flush=True)
    # An unknown error name must never masquerade as a DSPy error type.
    spec = dict(kind="rlm", signature="question -> answer", max_iters=2,
                inputs=[dict(question="hi")], lm=dict(model="openai/x"))
    drive(spec, lambda *_: dict(error="RateLimitError", message="boom"), failure="LMUnexpectedError")
    print("error mediation passed", flush=True)


def optimizers():
    configurations = {
        "LabeledFewShot": dict(k=1),
        "BootstrapFewShot": dict(max_bootstrapped_demos=1, max_labeled_demos=0),
        "BootstrapFewShotWithRandomSearch": dict(restrict=[-3], num_candidate_programs=1),
        "COPRO": dict(breadth=2, depth=1),
        "SIMBA": dict(bsize=1, num_candidates=2, max_steps=1),
        "MIPROv2": dict(auto=None, num_candidates=2, num_trials=2, max_bootstrapped_demos=0,
                        max_labeled_demos=0, minibatch=False, program_aware_proposer=False,
                        data_aware_proposer=False, tip_aware_proposer=False, fewshot_aware_proposer=False),
    }
    train = [dict(text="aa", total=2)]
    rows = [dspy.Example(**train[0]).with_inputs("text")]
    spec = dict(kind="rlm", signature="text -> total: int", inputs=[dict(text="aa")])

    def failed_example(event, data):
        if event == "metric":
            assert data["prediction"]["total"] == 0
            return dict(score=0, feedback="wrong count")
        return action("SUBMIT(total=0)")

    config = dict(optimizer="BootstrapFewShot", trainset=train, options=configurations["BootstrapFewShot"])
    failed = drive(dict(spec, compile=config), failed_example)
    assert failed["state"]["generate_action"]["demos"] == []

    for name, options in configurations.items():
        calls, scores = [], []

        def reply(event, data):
            if event == "metric":
                scores.append(int(data["prediction"]["total"] == data["gold"]["total"]))
                return scores[-1]
            assert event == "lm"
            calls.append([data["role"], data["request"]])
            if data["role"] == "task":
                return action("SUBMIT(total=text.count('a'))")
            if name == "COPRO":
                return chat(proposed_instruction="Count a", proposed_prefix_for_output_field="Answer:")
            return chat(proposed_instruction="Count a")

        def metric(gold, pred, trace=None):
            return reply("metric", dict(gold=gold, prediction=pred))

        with dspy.context(lm=Oracle(reply).lm(), adapter=dspy.ChatAdapter(), interpreter_factory=Interpreter):
            student = dspy.RLM(spec["signature"])
            reflection = Oracle(reply, "reflection").lm()
            if name == "LabeledFewShot":
                compiled = dspy.LabeledFewShot(k=1).compile(student, trainset=rows)
            elif name == "BootstrapFewShot":
                compiled = dspy.BootstrapFewShot(metric=metric, **options).compile(student, trainset=rows)
            elif name == "BootstrapFewShotWithRandomSearch":
                search = dspy.BootstrapFewShotWithRandomSearch(metric=metric, num_threads=1, num_candidate_programs=1)
                compiled = search.compile(student, trainset=rows, valset=rows, restrict={-3})
            elif name == "COPRO":
                search = dspy.COPRO(metric=metric, prompt_model=reflection, **options)
                compiled = search.compile(student, trainset=rows, eval_kwargs={"num_threads": 1})
            elif name == "SIMBA":
                search = dspy.SIMBA(metric=metric, prompt_model=reflection, num_threads=1, **options)
                compiled = search.compile(student, trainset=rows)
            else:
                search = dspy.MIPROv2(metric=metric, prompt_model=reflection, num_threads=1, auto=None,
                                      num_candidates=2, max_bootstrapped_demos=0, max_labeled_demos=0)
                compiled = search.compile(student, trainset=rows, valset=rows, num_trials=2, minibatch=False,
                                          program_aware_proposer=False, data_aware_proposer=False,
                                          tip_aware_proposer=False, fewshot_aware_proposer=False)
            prediction = compiled(text="aa").toDict()
            expected = calls.copy(), scores.copy()
            calls.clear()
            scores.clear()
            config = dict(optimizer=name, trainset=train, valset=train, options=options)
            result = drive(dict(spec, compile=config), reply)
            assert result["predictions"] == [prediction] and prediction["total"] == 2, name
            assert result["state"] == compiled.dump_state(), name
            assert (calls, scores) == expected, (name, digest(expected), digest([calls, scores]))
            print(name, len(calls), scores, digest([calls, result]), flush=True)


if __name__ == "__main__":
    assert dspy.__version__ == "3.5.1"
    for group in (examples, semantics, isolation, optimize, advanced, errors, optimizers):
        if len(sys.argv) == 1 or group.__name__ in sys.argv:
            group()
