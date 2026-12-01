"""通过本地 stdio 实际发现并调用一个 MCP 工具。依赖 mcp==1.26.0。"""
import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP

server = FastMCP("售后示例")


@server.tool()
def get_demo_order_status(order_id: str) -> dict[str, str]:
    """查阅虚构订单 A102 的状态。"""
    if order_id != "A102":
        return {"error": "示例订单不存在"}
    return {"status": "已发货"}


async def run_client():
    config = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).resolve()), "--server"],
    )
    async with stdio_client(config) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            available = await session.list_tools()
            print([tool.name for tool in available.tools])
            result = await session.call_tool(
                "get_demo_order_status", {"order_id": "A102"},
            )
            if result.isError or result.structuredContent is None:
                raise RuntimeError("MCP 工具响应失败")
            print(json.dumps(result.structuredContent, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--server"]:
        server.run(transport="stdio")
    else:
        asyncio.run(run_client())
