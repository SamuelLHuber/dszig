"""One trusted DSPy controller per request. Generated source runs in Pyodide only."""
import asyncio
import base64
import inspect
import json
import os
from pathlib import Path
import sys
import threading

import dspy
from dspy.teleprompt.gepa import gepa_utils
from dspy.adapters.base import Prompt, prompt_to_openai_messages
from dspy._vendor.lm15 import serde
from dspy.lm15 import Message, Response, Usage
from dspy.primitives.code_interpreter import CodeExecutionError, CodeInterpreterError, FinalOutput
from dspy.signatures.signature import make_signature
from pydantic import create_model

ROOT = Path(__file__).resolve().parent
MAX_FRAME = 16 * 1024 * 1024
channel = sys.stdout.buffer
sys.stdout = sys.stderr  # progress bars and DSPy logging never enter the protocol
lock = threading.Lock()


def read():
    line = sys.stdin.buffer.readline(MAX_FRAME + 1)
    if not line.endswith(b"\n") or len(line) > MAX_FRAME:
        raise ValueError("incomplete or oversized frame")
    return json.loads(line)


def encode(value):
    if isinstance(value, dspy.SandboxSerializable):
        return str(value)
    if isinstance(value, dspy.Example):
        return dict(value.items())
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"Cannot encode {type(value).__name__}")


def send(event, value):
    data = json.dumps(value, default=encode, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    frame = f"{event}\t{data}\n".encode()
    if len(frame) > MAX_FRAME:
        raise ValueError("oversized response")
    channel.write(frame)
    channel.flush()


def call(event, value):
    # Batched queries and optimizer threads share one synchronous host pipe.
    with lock:
        send(event, value)
        return read()


class Interpreter(dspy.PythonInterpreter):
    """Resolve every runtime asset from the installed bundle, including nested REPLs."""

    slots = threading.BoundedSemaphore(8)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.has_slot = False
        i = self.deno_command.index("--no-lock")
        self.deno_command[i:i+1] = ["--cached-only", "--frozen", f"--lock={ROOT / 'deno.lock'}"]
        assets = {"stdlib": ROOT / "stdlib.zip", "bundle": ROOT / "guest.zip"}
        snapshot = Path.cwd() / "guest.snap"
        if snapshot.is_file():
            assets["snapshot"] = snapshot
        for key, path in assets.items():
            self._allow_read(str(path))
            self.deno_command.append(f"--dspy-{key}={path}")

    def _spawn_process(self):
        if not self.slots.acquire(blocking=False):
            raise CodeInterpreterError("interpreter limit reached")
        self.has_slot = True
        try:
            super()._spawn_process()
        except BaseException:
            self.shutdown()
            raise

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            if self.has_slot:
                self.has_slot = False
                self.slots.release()


class Engine:
    def __init__(self, role, model):
        self.role = role
        self.model = model

    def complete(self, request):
        prompt = Prompt(messages=request.messages, system=request.system)
        result = call("lm", dict(role=self.role, request=serde.request_to_dict(request),
                                 messages=prompt_to_openai_messages(prompt)))
        if isinstance(result, str):
            return Response(id=None, model=self.model, message=Message.assistant(result), finish_reason="stop",
                            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))
        if "error" in result:
            from dspy.utils import exceptions
            cls = getattr(exceptions, result["error"], None)
            if not isinstance(cls, type) or not issubclass(cls, exceptions.LMError):
                raise ValueError("invalid LM error")
            raise cls(message=result["message"])
        return serde.response_from_dict(result)


class AsyncEngine(Engine):
    async def complete(self, request):
        return await asyncio.to_thread(super().complete, request)


class HostLM(dspy.BaseLM):
    def dump_state(self):
        # Persist the logical model configuration, never the transport.
        return dict(model=self.model, model_type=self.model_type, **self.kwargs)


def model(role, options):
    name = options.get("model", "dszig/host")
    # Pass generation config through exactly like DSPy: absent means the
    # provider default, not a hardcoded value. Retries likewise follow DSPy's
    # default so mediated LMError subclasses retry the same way users expect.
    kwargs = {}
    for key in ("temperature", "max_tokens", "num_retries"):
        if key in options:
            kwargs[key] = options[key]
    return HostLM(model=name, model_type=options.get("model_type", "chat"), cache=False,
                  num_retries=kwargs.pop("num_retries", 3),
                  engine=Engine(role, name), async_engine=AsyncEngine(role, name), **kwargs)


def host_tool(spec, sandbox_types):
    name = spec["name"]
    types = {"string": str, "integer": int, "number": float, "array": list, "object": dict, "boolean": bool}
    types["image"] = dspy.Image
    params = [inspect.Parameter(key, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                annotation=types[arg["type"]], default=arg.get("default", inspect.Parameter.empty))
              for key, arg in spec.get("args", {}).items()]
    signature = inspect.Signature(params)
    returns = spec.get("returns")
    if returns in sandbox_types:
        types[returns] = type(returns, (SandboxInput,), {})
    if returns:
        signature = signature.replace(return_annotation=types[returns])

    def invoke(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        result = call("tool", dict(name=name, arguments=bound.arguments))
        # Opt in per tool so ordinary dictionaries can contain an "error" key.
        if spec.get("wrapped"):
            if "error" in result:
                errors = {cls.__name__: cls for cls in (ValueError, TypeError, KeyError, LookupError,
                                                         PermissionError, TimeoutError, RuntimeError)}
                raise errors.get(result["error"], RuntimeError)(result["message"])
            result = result["value"]
        if returns == "image" or returns in sandbox_types:
            return types[returns](result)
        return result

    invoke.__name__ = name
    invoke.__signature__ = signature
    invoke.__annotations__ = {p.name: p.annotation for p in params}
    if returns:
        invoke.__annotations__["return"] = types[returns]
    invoke.__doc__ = spec.get("desc", "")
    return invoke


def execute(request, tools):
    results = []
    with Interpreter(tools={fn.__name__: fn for fn in tools}, output_fields=request.get("output_fields")) as repl:
        for step in request["steps"]:
            try:
                result = repl.execute(step["code"], step.get("variables"))
            except (CodeExecutionError, SyntaxError) as exc:
                results.append(dict(error=type(exc).__name__, message=str(exc)))
                continue
            if isinstance(result, FinalOutput):
                results.append(dict(final=result.output))
                break
            results.append(dict(output=result))
    return results


def trace_rows(trace):
    if trace is None:
        return None
    return [dict(signature=str(p.signature), inputs=inputs, prediction=pred) for p, inputs, pred in trace]


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
    result = call("metric", dict(gold=gold, prediction=pred, trace=trace_rows(trace),
                                 pred_name=pred_name, pred_trace=trace_rows(pred_trace),
                                 program_trace=trace_rows(program_trace)))
    return dspy.Prediction(**result) if isinstance(result, dict) else result


def score_metric(gold, pred, trace=None):
    # Only GEPA consumes feedback. Bootstrap tests the score for truthiness.
    result = metric(gold, pred, trace)
    return result.score if isinstance(result, dspy.Prediction) else result


def propose(candidate, reflective_dataset, components_to_update, task_descriptions, context_blurbs):
    return call("propose", dict(candidate=candidate, reflective_dataset=reflective_dataset,
                                components_to_update=components_to_update, task_descriptions=task_descriptions,
                                context_blurbs=context_blurbs))


class TracedAdapter(gepa_utils.DspyAdapter):
    """Cover every GEPA batch, including seed and validation evaluations."""

    def evaluate(self, batch, candidate, **kwargs):
        with lock:
            send("candidate", dict(count=len(batch), components=candidate, examples=batch))
        result = super().evaluate(batch, candidate, **kwargs)
        with lock:
            send("scores", dict(scores=result.scores, objective_scores=result.objective_scores))
        return result


def compile_program(program, config, reflection):
    def examples(rows):
        return [dspy.Example(**prepare_inputs(program, row)).with_inputs(*program.signature.input_fields)
                for row in rows]

    train = examples(config["trainset"])
    val = examples(config["valset"]) if "valset" in config else None
    kind = config.get("optimizer", "GEPA")
    options = config.get("options", {}).copy()
    if kind == "GEPA":
        # DSPy imports its adapter inside compile(). This worker handles one
        # program and runs one evaluation at a time.
        gepa_utils.DspyAdapter = TracedAdapter
        if "candidate" in config:
            adapter = TracedAdapter(student_module=program, metric_fn=metric, feedback_map={}, num_threads=1,
                                    failure_score=options.get("failure_score", 0))
            batch = adapter.evaluate(train, config["candidate"])
            return program, dict(scores=batch.scores, objective_scores=batch.objective_scores)
        allowed = {"seed", "max_metric_calls", "max_full_evals", "auto", "reflection_minibatch_size",
                   "candidate_selection_strategy", "skip_perfect_score", "add_format_failure_as_feedback",
                   "component_selector", "use_merge", "max_merge_invocations", "failure_score",
                   "perfect_score", "track_best_outputs", "warn_on_score_mismatch"}
        if options.keys() - allowed:
            raise ValueError("unsupported GEPA options")
        proposer = None
        if "instruction_proposer_src" in config:
            # Custom proposers are pure Python over serializable GEPA state and the
            # (already host-mediated) reflection LM, so they run inside the sandbox
            # like Flex module sources — no host mediation needed.
            namespace = {}
            exec(compile(config["instruction_proposer_src"], "<instruction-proposer>", "exec"), namespace)
            proposer = namespace.get("proposer")
            if proposer is None:
                raise ValueError("instruction_proposer_src must define `proposer`")
        optimizer = dspy.GEPA(metric=metric, reflection_lm=reflection, track_stats=True,
                              instruction_proposer=proposer,
                              code_proposer=propose if config.get("code_proposer") else None,
                              num_threads=1, **options)
        compiled = optimizer.compile(program, trainset=train, valset=val)
        return compiled, compiled.detailed_results.to_dict()
    bootstrap = {"max_bootstrapped_demos", "max_labeled_demos", "max_rounds", "max_errors", "metric_threshold"}
    supported = {
        "BootstrapFewShot": bootstrap,
        "LabeledFewShot": {"k", "sample"},
        "BootstrapFewShotWithRandomSearch": bootstrap | {"restrict", "num_candidate_programs", "stop_at_score"},
        "COPRO": {"breadth", "depth", "init_temperature", "track_stats"},
        "SIMBA": {"bsize", "num_candidates", "max_steps", "max_demos", "demo_input_field_maxlen",
                  "temperature_for_sampling", "temperature_for_candidates", "seed"},
        "MIPROv2": {"auto", "max_bootstrapped_demos", "max_labeled_demos", "max_errors",
                    "seed", "num_candidates", "init_temperature", "metric_threshold", "num_trials", "minibatch",
                    "minibatch_size", "minibatch_full_eval_steps", "program_aware_proposer", "data_aware_proposer",
                    "view_data_batch_size", "tip_aware_proposer", "fewshot_aware_proposer"},
    }
    if kind not in supported or options.keys() - supported[kind]:
        raise ValueError("unsupported optimizer or options")
    if kind == "BootstrapFewShot":
        optimizer = dspy.BootstrapFewShot(metric=score_metric, **options)
    elif kind == "LabeledFewShot":
        sample = options.pop("sample", True)
        optimizer = dspy.LabeledFewShot(**options)
        return optimizer.compile(program, trainset=train, sample=sample), None
    elif kind == "BootstrapFewShotWithRandomSearch":
        restrict = options.pop("restrict", None)
        if restrict is not None:
            restrict = set(restrict)
        optimizer = dspy.BootstrapFewShotWithRandomSearch(metric=score_metric, num_threads=1, **options)
        return optimizer.compile(program, trainset=train, valset=val, restrict=restrict), None
    elif kind == "COPRO":
        optimizer = dspy.COPRO(prompt_model=reflection, metric=score_metric, **options)
        return optimizer.compile(program, trainset=train, eval_kwargs={"num_threads": 1}), None
    elif kind == "SIMBA":
        seed = options.pop("seed", 0)
        optimizer = dspy.SIMBA(prompt_model=reflection, metric=score_metric, num_threads=1, **options)
        return optimizer.compile(program, trainset=train, seed=seed), None
    elif kind == "MIPROv2":
        compile_args = {key: options.pop(key) for key in list(options)
                        if key in inspect.signature(dspy.MIPROv2.compile).parameters}
        optimizer = dspy.MIPROv2(prompt_model=reflection, metric=score_metric, num_threads=1, **options)
        return optimizer.compile(program, trainset=train, valset=val, **compile_args), None
    else:
        raise ValueError("unsupported optimizer")
    return optimizer.compile(program, trainset=train), None


def history_processor(history):
    updated = call("history", history)
    return None if updated is None else dspy.History(**updated)


class SandboxInput(dspy.SandboxSerializable):
    """The host serializes the data. Its loader runs in the guest."""

    def __init__(self, spec):
        self.spec = spec

    def sandbox_setup(self):
        return self.spec["setup"]

    def to_sandbox(self):
        if "base64" in self.spec:
            return base64.b64decode(self.spec["base64"], validate=True)
        return self.spec["data"].encode()

    def sandbox_assignment(self, var_name, data_expr):
        return self.spec["assignment"].replace("{name}", var_name).replace("{data}", data_expr)

    def rlm_preview(self, max_chars=500):
        return self.spec["preview"]

    def __str__(self):
        return self.spec["display"]


def signature_for(request):
    types = {name: type(name, (SandboxInput,), {}) for name in request.get("sandbox_types", [])}
    for name, fields in request.get("types", {}).items():
        # Reuse DSPy's annotation parser. The host supplies data schemas only.
        spec = ", ".join(f"{key}: {annotation}" for key, annotation in fields.items())
        schema = make_signature(f"{spec} -> unused", custom_types=types)
        types[name] = create_model(name, **{k: (f.annotation, ...) for k, f in schema.input_fields.items()})
    signature = make_signature(request["signature"], instructions=request.get("instructions"),
                               signature_name=request.get("signature_name", "StringSignature"), custom_types=types)
    for key, description in request.get("descriptions", {}).items():
        signature.fields[key].json_schema_extra["desc"] = description
    return signature


def restore(program, state):
    # Never instantiate a provider or a custom engine from a saved artifact.
    params = [("self", program)] if isinstance(program, dspy.Flex) else program.named_parameters()
    bindings = []
    for name, param in params:
        entry = state if isinstance(program, dspy.Flex) else state[name]
        options = entry.pop("lm", None)
        entry["lm"] = None
        if options:
            bindings.append((param, model("task", options)))
    program.load_state(state)
    for param, lm in bindings:
        param.lm = lm


class Pipeline(dspy.Module):
    """Named stages let GEPA see instruction and source components together."""

    def __init__(self, signature, stages):
        super().__init__()
        self.signature = signature
        self.stages = stages

    def forward(self, **inputs):
        for stage in self.stages:
            row = {key: inputs[key] for key in stage.signature.input_fields}
            result = stage(**prepare_inputs(stage, row))
            inputs.update(result.items())
        return dspy.Prediction(**{key: inputs[key] for key in self.signature.output_fields})


def make_program(request, tools):
    signature = signature_for(request)
    if request["kind"] == "rlm":
        sub = model("sub", request["sub_lm"]) if "sub_lm" in request else None
        program = dspy.RLM(signature, tools=tools, sub_lm=sub, interpreter_factory=Interpreter,
                           verbose=request.get("verbose", False),
                           history_processor=history_processor if request.get("history_processor") else None,
                           max_iters=request.get("max_iters", 20), max_llm_calls=request.get("max_llm_calls", 50),
                           max_output_chars=request.get("max_output_chars", 10000))
    elif request["kind"] == "flex":
        program = dspy.Flex(signature, tools=tools, interpreter_factory=Interpreter,
                            max_predictor_calls=None if request.get("unlimited_predictors") else
                            request.get("max_predictor_calls", 100))
        if "module_src" in request:
            program._bind_code(request["module_src"])
    elif request["kind"] == "predict":
        program = dspy.Predict(signature)
    elif request["kind"] == "pipeline":
        program = Pipeline(signature, [make_program(stage, tools) for stage in request["stages"]])
    else:
        raise ValueError("unknown module")
    if "state" in request:
        restore(program, request["state"])
    if request.get("set_lm"):
        program.set_lm(model("task", request.get("lm", {})))
    if request.get("reset"):
        program.reset()
    return program


def prepare_inputs(program, row):
    inputs = row.copy()
    for key, field in program.signature.input_fields.items():
        if key not in inputs or isinstance(inputs[key], (SandboxInput, dspy.Image)):
            continue
        if isinstance(field.annotation, type) and issubclass(field.annotation, SandboxInput):
            inputs[key] = field.annotation(inputs[key])
        elif field.annotation is dspy.Image:
            inputs[key] = dspy.Image(inputs[key])
    if isinstance(program, dspy.RLM) and isinstance(inputs.get("history"), dict):
        inputs["history"] = dspy.History(**inputs["history"])
    return inputs


def run(request):
    tools = [host_tool(spec, request.get("sandbox_types", [])) for spec in request.get("tools", [])]
    if request["kind"] == "interpreter":
        return execute(request, tools)
    options = request.get("lm", {})
    adapters = {"chat": dspy.ChatAdapter, "xml": dspy.XMLAdapter, "json": dspy.JSONAdapter}
    dspy.configure(lm=model("task", options), adapter=adapters[request.get("adapter", "chat")](),
                   interpreter_factory=Interpreter)
    program = make_program(request, tools)
    stats = None
    if "compile" in request:
        reflection = model("reflection", request.get("reflection_lm", options))
        program, stats = compile_program(program, request["compile"], reflection)
    predictions = []
    for row in request.get("inputs", []):
        inputs = prepare_inputs(program, row)
        if request.get("acall"):
            predictions.append(asyncio.run(program.acall(**inputs)))
        else:
            predictions.append(program(**inputs))
    return dict(predictions=predictions, state=program.dump_state(), stats=stats)


def read_exact_line():
    """Byte-exact unbuffered frame read. Python-level buffered readers consume
    past the newline, which makes forked children miss bytes the parent already
    swallowed; warm mode forks per request, so every byte must be accounted."""
    data = bytearray()
    while len(data) <= MAX_FRAME:
        byte = os.read(0, 1)
        if not byte:
            return bytes(data) if data else b""
        data += byte
        if byte == b"\n":
            return bytes(data)
    raise ValueError("oversized frame")


def warm():
    """Prefork server: import once, then fork a fully isolated child per request.

    The child inherits the imported interpreter copy-on-write and the exact fd
    position (see read_exact_line), executes one request with the normal
    callback protocol, then exits — per-request isolation is the process
    boundary itself, stronger than any in-process reset. The host ends the
    session by closing stdin; each child exit is reaped before the next fork.
    """
    import os as posix
    import signal
    import time
    while True:
        line = read_exact_line()
        if not line:
            return
        request = json.loads(line)
        # Per-request deadline enforced by the parent: a runaway child is killed
        # without taking down the warm worker. Bounded like the supervisor limits.
        seconds = min(max(int(request.get("timeout", 300)), 1), 86400)
        pid = posix.fork()
        if pid == 0:
            try:
                try:
                    send("result", run(request))
                except Exception as exc:
                    send("error", dict(error=type(exc).__name__, message=str(exc)[:4096]))
            finally:
                posix._exit(0)
        deadline = time.monotonic() + seconds
        while True:
            done, _ = posix.waitpid(pid, posix.WNOHANG)
            if done:
                break
            if time.monotonic() >= deadline:
                posix.kill(pid, signal.SIGKILL)
                posix.waitpid(pid, 0)
                send("error", dict(error="Timeout", message=f"request exceeded {seconds}s"))
                # A callback response may be in flight unread: framing state is
                # unknowable, so the only safe continuation is a fresh worker.
                return
            time.sleep(0.01)


if __name__ == "__main__":
    if "--warm" in sys.argv:
        warm()
    else:
        try:
            send("result", run(read()))
        except Exception as exc:
            send("error", dict(error=type(exc).__name__, message=str(exc)[:4096]))
