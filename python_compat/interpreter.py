"""Replay upstream PythonInterpreter tests through the Zig step protocol."""
import asyncio
import hashlib
import inspect
from pathlib import Path
import random
import re
import runpy
import sys

from dspy.primitives.code_interpreter import CodeExecutionError, FinalOutput
from dspy.primitives.python_interpreter import _make_jsonable
from check import Interpreter, digest, drive


def describe(name, fn):
    args = {}
    types = {str: "string", int: "integer"}
    for key, param in inspect.signature(fn).parameters.items():
        args[key] = dict(type=types[param.annotation])
        if param.default is not inspect.Parameter.empty:
            args[key]["default"] = param.default
    return dict(name=name, args=args, wrapped=True)


class Recorder:
    """Let the upstream assertions run, retaining the steps of each session."""

    def __init__(self, tools=None, output_fields=None):
        self.tools = tools or {}
        self.steps = []
        self.expected = []
        self.output_fields = output_fields
        self.direct = Interpreter(tools=self.tools, output_fields=output_fields)

    def execute(self, code, variables=None):
        # Variable injection sorts comparable sets. Tool serialization preserves iteration order.
        self.steps.append(dict(code=code, variables=self.direct._to_json_compatible(variables)))
        try:
            result = self.direct.execute(code, variables)
        except (CodeExecutionError, SyntaxError) as exc:
            self.expected.append(dict(error=type(exc).__name__, message=str(exc)))
            raise
        if isinstance(result, FinalOutput):
            self.expected.append(dict(final=result.output))
        else:
            self.expected.append(dict(output=result))
        return result

    __call__ = execute

    def reply(self, event, data):
        assert event == "tool"
        try:
            result = self.tools[data["name"]](**data["arguments"])
            if inspect.isawaitable(result):
                result = asyncio.run(result)
        except ValueError as exc:
            return dict(error=type(exc).__name__, message=str(exc))
        return dict(value=_make_jsonable(result))

    def replay(self, name):
        # CPython object addresses are nondeterministic; upstream regex-matches them.
        def stable(value):
            if isinstance(value, str):
                return re.sub(r"object at 0x[0-9a-f]+", "object at 0x...", value)
            if isinstance(value, list):
                return [stable(item) for item in value]
            if isinstance(value, dict):
                return {key: stable(item) for key, item in value.items()}
            return value

        tools = [describe(k, fn) for k, fn in self.tools.items()]
        spec = dict(kind="interpreter", steps=self.steps, tools=tools, output_fields=self.output_fields)
        result = drive(spec, self.reply)
        assert stable(result) == stable(self.expected), (name, result, self.expected)
        print(name, len(result), digest(result), flush=True)


def main(root):
    path = root / "tests/primitives/test_python_interpreter.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "8bf34a4a659cb69f6e30c20b0219d2b4dca765883643fe399ddf85d084bec3fc"
    tests = runpy.run_path(str(path))
    random.seed(42)
    plain = [
        "execute_simple_code", "import", "user_variable_definitions", "failure_syntax_error",
        "failure_zero_division", "exception_args", "generated_exception_name_cannot_spoof_interpreter_failure",
        "serialize_tuple", "serialize_set", "serialize_set_mixed_types", "serialize_pydantic_variable",
        "serialize_pydantic_nested_in_dict", "serialize_pydantic_in_list_variable", "nested_sets_and_tuples",
        "system_exit_is_recoverable_and_session_stays_synced",
        "keyboard_interrupt_is_recoverable_and_session_stays_synced",
        "base_exception_subclasses_are_recoverable_and_session_stays_synced", "submit_with_list",
    ]
    pooled = Recorder()
    try:
        for name in plain:
            tests["test_" + name](pooled)
    finally:
        pooled.direct.shutdown()
    pooled.replay(f"pooled/{len(plain)}")

    fresh = Recorder()
    try:
        unserializable = [
            ('{"a": 1}[:3]', r"KeyError: \['slice\(None, 3, None\)'\]"),
            ("raise ValueError({(1, 2): 'bad'})", r"ValueError: \[\"\{\(1, 2\): 'bad'\}\"\]"),
            ("x = []; x.append(x); raise ValueError(x)", r"ValueError: \['\[\[\.\.\.\]\]'\]"),
            (
                "class Bad:\n    def __repr__(self):\n        raise RuntimeError\nraise ValueError(Bad())",
                r"ValueError: \['<[\w.]*Bad object at 0x[0-9a-f]+>'\]",
            ),
        ]
        for code, expected in unserializable:
            tests["test_exception_with_unserializable_args_is_recoverable"](fresh, code, expected)
        tests["test_unserializable_result_does_not_report_stale_exception_args"](fresh)
    finally:
        fresh.direct.shutdown()
    fresh.replay(f"fresh/{len(unserializable) + 1}")

    configured = [
        "submit_with_typed_signature", "submit_positional_args", "submit_multi_output", "submit_wrong_arg_count",
        "tool_error_surfaces_as_runtime_error", "tool_async_def_raises_propagates",
        "tool_with_typed_signature", "tool_positional_args", "tool_keyword_args", "tool_default_args",
        "tool_all_positional_args", "tool_async_def_function", "tool_returning_int", "tool_returning_float",
        "tool_returning_bool", "tool_returning_none", "tool_returning_list", "tool_returning_dict",
        "tool_json_null_is_python_none", "tool_returns_pydantic_model", "tool_returns_list_of_pydantic_models",
        "tool_returns_dataclass", "tool_returns_nested_dataclass", "tool_returns_list_of_dataclasses",
        "tool_returns_typing_namedtuple", "tool_returns_collections_namedtuple",
    ]
    for name in configured:
        sessions = []

        def configure(**options):
            sessions.append(Recorder(**options))
            return sessions[-1]

        try:
            tests["test_" + name](configure)
        finally:
            for session in sessions:
                session.direct.shutdown()
        assert len(sessions) == 1
        sessions[0].replay(name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
