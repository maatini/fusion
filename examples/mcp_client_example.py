"""Example: Using the Fusion MCP Server from a client/agent.

This demonstrates two patterns:
1. Direct stdio subprocess (Claude Desktop, Cursor style)
2. HTTP/SSE transport (for network-accessible agents)

Usage (inside devbox):
    # Start the MCP server first (in another terminal):
    devbox run mcp-server

    # Then run this client:
    uv run python examples/mcp_client_example.py

For stdio mode, this script launches the MCP server as a subprocess.
For HTTP mode, start with: uv run python -m fusion.scripts.mcp_server --transport streamable-http
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AsyncExitStack


async def demo_stdio() -> None:
    """Connect to MCP server via stdio (subprocess)."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_params = StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", "fusion.scripts.mcp_server"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # List available tools
            tools = await session.list_tools()
            print(f"Available tools: {[t.name for t in tools.tools]}")

            # Call fusion_run
            print("\n--- fusion_run('What is 2+2?') ---")
            result = await session.call_tool("fusion_run", {"prompt": "What is 2+2?"})
            for content in result.content:
                if hasattr(content, "text"):
                    data = json.loads(content.text)
                    print(f"Answer: {data['final_answer'][:200]}...")
                    print(f"Cost: ${data['total_cost_usd']:.6f}")
                    print(f"Complexity: {data['classification'].get('complexity', '?')}")

            # Call fusion_run_detailed
            print("\n--- fusion_run_detailed('Explain REST vs GraphQL briefly') ---")
            result = await session.call_tool(
                "fusion_run_detailed",
                {"prompt": "Explain REST vs GraphQL briefly"},
            )
            for content in result.content:
                if hasattr(content, "text"):
                    data = json.loads(content.text)
                    print(f"Final answer: {data['final_answer'][:200]}...")
                    print(f"Total cost: ${data['total_cost_usd']:.6f}")
                    print(f"Models used: {len(data.get('answers', []))}")

            # Submit feedback
            print("\n--- fusion_submit_feedback ---")
            result = await session.call_tool(
                "fusion_submit_feedback",
                {"run_id": "example123", "score": 4, "comments": "Concise and accurate"},
            )
            for content in result.content:
                if hasattr(content, "text"):
                    print(f"Feedback: {content.text}")


async def demo_http() -> None:
    """Connect to MCP server via streamable HTTP (requires server running on :8000)."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    print("Connecting to Fusion MCP via HTTP on http://localhost:8000/mcp...")
    try:
        async with streamablehttp_client("http://localhost:8000/mcp") as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(f"Available tools: {[t.name for t in tools.tools]}")

                result = await session.call_tool("fusion_run", {"prompt": "Hello!"})
                for content in result.content:
                    if hasattr(content, "text"):
                        data = json.loads(content.text)
                        print(f"Answer: {data['final_answer'][:200]}...")
    except Exception as e:
        print(f"HTTP connection failed: {e}")
        print("Start the server with: uv run python -m fusion.scripts.mcp_server --transport streamable-http")


async def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "stdio"
    if mode == "http":
        await demo_http()
    else:
        await demo_stdio()


if __name__ == "__main__":
    asyncio.run(main())
