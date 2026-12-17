"""Differential MCP oracle: DSZig's native MCP client vs the reference python
MCP SDK client on the same live server, over both stdio and streamable HTTP.

Canonical evidence lines are derived from the python client's observations
and compared byte-exactly against the zig consumer output. --negative corrupts
the expectation and requires the comparison to fail.
"""
import asyncio
import subprocess
import sys
import time
import urllib.request

HERE = __file__.rsplit("/", 1)[0]
SERVER = f"{HERE}/mcp_server.py"
PORT = 8177
URL = f"http://127.0.0.1:{PORT}/mcp"
TYPE_MAP = {"int": "integer", "str": "string", "float": "float", "bool": "boolean", "list": "array", "dict": "object"}


def python_reference_lines() -> list[str]:
    """Canonical lines as the python MCP client + DSPy conversion observe them."""
    from mcp import Client
    from dspy.utils.mcp import convert_mcp_tool, _convert_mcp_tool_result

    lines = []

    async def run():
        async with Client(URL) as client:
            response = await client.list_tools()
            lines.append(f"tools: count={len(response.tools)}")
            for tool in response.tools:
                lines.append(f"tool: {tool.name} desc='{tool.description}'")
            add_result = await client.call_tool("add", {"a": 2, "b": 3})
            lines.append(f"add: '{_convert_mcp_tool_result(add_result)}'")
            greet_result = await client.call_tool("greet", {"name": "dszig"})
            lines.append(f"greet: '{_convert_mcp_tool_result(greet_result)}'")
            fail_result = await client.call_tool("fail_tool", {"x": 1})
            lines.append(f"fail: is_error={str(fail_result.is_error).lower()}")
            try:
                _convert_mcp_tool_result(fail_result)
                lines.append("fail-converted: no error")
            except RuntimeError:
                lines.append("fail-converted: error=RpcError")
            for tool in response.tools:
                if tool.name == "add":
                    converted = convert_mcp_tool(client, tool)
                    for name in converted.args:
                        pytype = converted.arg_types[name].__name__
                        ztype = TYPE_MAP.get(pytype, "any")
                        lines.append(f"arg: {name} type={ztype} desc='{converted.arg_desc[name]}'")

    asyncio.run(run())
    return lines


def wait_ready(timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(URL, timeout=1)
        except Exception:
            pass
        # readiness probe: a POST with garbage should yield a response, not connrefused
        try:
            req = urllib.request.Request(URL, data=b"{}", headers={"content-type": "application/json"})
            urllib.request.urlopen(req, timeout=1)
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            time.sleep(0.2)
    return False


def zig_lines(mode_args: list[str]) -> list[str]:
    binary = sys.argv[sys.argv.index("--binary") + 1] if "--binary" in sys.argv else "/tmp/mcp_consumer"
    out = subprocess.run(
        [binary] + mode_args, capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        print(out.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"zig consumer failed rc={out.returncode}")
    return [line for line in out.stderr.strip().splitlines() if line]


def compare(expected: list[str], actual: list[str], label: str) -> list[str]:
    """Compare ignoring transport-dependent lines (session id, ordering noise)."""
    def canon(lines):
        return sorted(l for l in lines if not l.startswith("session:") and not l.startswith("init:"))
    problems = []
    if canon(expected) != canon(actual):
        problems.append(label)
    return problems


def main():
    negative = "--negative" in sys.argv
    server = subprocess.Popen(
        [sys.executable, SERVER, str(PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_ready():
            raise SystemExit("server did not start")
        expected = python_reference_lines()
        if negative:
            expected = [l.replace("'5'", "'6'") for l in expected]

        failures = []
        zig_http = zig_lines(["http", URL])
        failures += compare(expected, zig_http, "http")
        zig_stdio = zig_lines(["stdio", sys.executable, SERVER, "stdio"])
        failures += compare(expected, zig_stdio, "stdio")
        react_lines = zig_lines(["react-stdio", sys.executable, SERVER, "stdio"])
        want_react = ["react-answer: 'the sum is 5'", "react-termination: submit", "react-tools: count=4"]
        if sorted(react_lines) != sorted(want_react):
            failures.append("react")

        if negative:
            if failures:
                print("mcp negative control passed: corruption detected in", ",".join(failures))
                return
            raise SystemExit("negative control FAILED: corruption not detected")
        if failures:
            for label in failures:
                actual = zig_http if label == "http" else zig_stdio
                print(f"--- {label} mismatch ---")
                print("expected:", sorted(l for l in expected if not l.startswith(("session:", "init:"))))
                print("actual:  ", sorted(l for l in actual if not l.startswith(("session:", "init:"))))
            raise SystemExit(f"mcp oracle failed: {failures}")
        print("mcp oracle passed: stdio+http exact vs python client; react-loop end-to-end exact")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
