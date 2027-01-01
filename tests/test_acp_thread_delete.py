"""Thread deletion must release the real outbound ACP child processes."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from octop_harness.acp.models import ACPRunnerConfig
from octop_harness.agent import HarnessAgent
from octop_harness.config import HarnessAgentConfig

# A local ACP protocol peer (no model or external service). The real SDK
# launches it over stdio and retains a real OS process after each turn.
_RUNNER = """
import json
import sys
import uuid

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method = message["method"]
    if method == "initialize":
        result = {"protocolVersion": message["params"]["protocolVersion"]}
    elif method == "session/new":
        result = {"sessionId": str(uuid.uuid4())}
    elif method == "session/prompt":
        result = {"stopReason": "end_turn"}
    elif method == "session/close":
        result = {}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"],
                          "error": {"code": -32601, "message": "Not implemented"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("has_checkpointer", [False, True])
async def test_delete_thread_reaps_only_its_acp_children(tmp_path: Path, has_checkpointer: bool) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text(_RUNNER, encoding="utf-8")
    config = HarnessAgentConfig(
        name="test-acp-deletion",
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        managed_runner="first",
        acp_runners={
            name: ACPRunnerConfig(enabled=True, command=sys.executable, args=[str(runner)])
            for name in ("first", "second")
        },
        checkpointer=InMemorySaver() if has_checkpointer else False,
        memory_enabled=False,
    )
    agent = HarnessAgent(config)
    service = agent._acp_service

    async def on_message(_message: dict[str, Any], _final: bool) -> None:
        pass

    async def open_thread(thread_id: str, runner_name: str) -> Any:
        await asyncio.wait_for(
            service.run_turn(
                thread_id=thread_id,
                runner=runner_name,
                cwd=str(tmp_path),
                prompt_blocks=[{"type": "text", "text": "hello"}],
                on_message=on_message,
            ),
            timeout=15,
        )
        session = await service.get_session(thread_id, runner_name)
        assert session is not None
        assert session.process.returncode is None
        return session.process

    try:
        first = await open_thread("delete-me", "first")
        second = await open_thread("delete-me", "second")
        keep = await open_thread("keep-me", "first")

        assert await agent.adelete_thread("delete-me") is has_checkpointer
        assert first.returncode is not None, "deleted thread's first ACP process is still running"
        assert second.returncode is not None, "deleted thread's second ACP process is still running"
        assert await service.get_session("delete-me", "first") is None
        assert await service.get_session("delete-me", "second") is None
        assert keep.returncode is None
        assert (await service.get_session("keep-me", "first")).process is keep
        assert await agent.adelete_thread("delete-me") is has_checkpointer
    finally:
        await agent.aclose()
