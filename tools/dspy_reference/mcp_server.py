"""Arithmetic MCP server over streamable HTTP, mirroring the DSPy docs tutorial."""
import sys
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("arith")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@mcp.tool()
def greet(name: str) -> str:
    """Greet someone by name."""
    return f"hello {name}"

@mcp.tool()
def fail_tool(x: int) -> str:
    """Always fails."""
    raise ValueError("deliberate failure")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stdio":
        mcp.run(transport="stdio")
    else:
        port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
        mcp.run(transport="streamable-http", host="127.0.0.1", port=port)
