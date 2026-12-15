# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Unit tests for WorkspaceToolBox and OpenAICompatEvolver with Mock LLM client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from phys_harness.evolver import OpenAICompatEvolver, WorkspaceToolBox


@dataclass
class _MockFunction:
    name: str
    arguments: str


@dataclass
class _MockToolCall:
    id: str
    function: _MockFunction


@dataclass
class _MockMessage:
    content: str | None
    tool_calls: list[_MockToolCall] | None = None


@dataclass
class _MockChoice:
    message: _MockMessage


@dataclass
class _MockUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _MockResponse:
    choices: list[_MockChoice]
    usage: _MockUsage


class _MockCompletionsAPI:
    def __init__(self, scripted_responses: list[_MockResponse]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _MockResponse:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _MockChatAPI:
    def __init__(self, scripted_responses: list[_MockResponse]) -> None:
        self.completions = _MockCompletionsAPI(scripted_responses)


class _MockOpenAIClient:
    def __init__(self, scripted_responses: list[_MockResponse]) -> None:
        self.chat = _MockChatAPI(scripted_responses)


def test_toolbox_patch_precision_and_path_traversal_blocking(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    toolbox = WorkspaceToolBox(workspace)

    toolbox.write_workspace_file(
        "harness.py",
        "ALPHA = 1.0\nBETA = 2.0\nDUP = 0\nDUP = 0\n",
    )
    assert toolbox.list_workspace_files() == ["harness.py"]

    # Unique match succeeds.
    res = toolbox.patch_workspace_file("harness.py", "ALPHA = 1.0", "ALPHA = 3.5")
    assert res["ok"] is True
    assert "ALPHA = 3.5" in toolbox.read_workspace_file("harness.py")

    # Zero matches rejected.
    with pytest.raises(ValueError, match="not found"):
        toolbox.patch_workspace_file("harness.py", "NON_EXISTENT = 9", "X = 1")

    # Multiple (>1) matches rejected.
    with pytest.raises(ValueError, match="matched 2 times"):
        toolbox.patch_workspace_file("harness.py", "DUP = 0", "DUP = 1")

    # Path traversal and .git tampering strictly blocked.
    for bad_path in (
        "../outside.txt",
        "sub/../../escape.py",
        "/etc/passwd",
        "C:\\Windows\\System32\\cmd.exe",
        ".git/config",
    ):
        with pytest.raises(PermissionError):
            toolbox.read_workspace_file(bad_path)
        with pytest.raises(PermissionError):
            toolbox.write_workspace_file(bad_path, "evil")

    # Confirm no shell/bash tool is exposed in schemas.
    tool_names = {schema["function"]["name"] for schema in toolbox.tool_schemas()}
    assert tool_names == {
        "list_workspace_files",
        "read_workspace_file",
        "patch_workspace_file",
        "write_workspace_file",
        "check_harness_contract",
    }
    assert "bash" not in tool_names


def test_openai_compat_evolver_mock_tool_calling_and_token_accounting(tmp_path: Path) -> None:
    workspace = tmp_path / "ws_evolve"
    toolbox = WorkspaceToolBox(
        workspace,
        required_hooks=["transform"],
        synthetic_inputs={"transform": {"x": 4.0}},
        protected_sample_ids=["holdout_secret_77"],
    )
    toolbox.write_workspace_file(
        "harness.py",
        "def transform(sample):\n    return {'y': float(sample['x']) + 0.0}\n",
    )

    scripted = [
        # Turn 1: inspect harness.py
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockMessage(
                        content="Reading harness.py first.",
                        tool_calls=[
                            _MockToolCall(
                                id="call_1",
                                function=_MockFunction(
                                    name="read_workspace_file",
                                    arguments=json.dumps({"path": "harness.py"}),
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=_MockUsage(prompt_tokens=120, completion_tokens=25, total_tokens=145),
        ),
        # Turn 2: patch harness.py and run synthetic contract check
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockMessage(
                        content="Applying bias fix and checking contract.",
                        tool_calls=[
                            _MockToolCall(
                                id="call_2",
                                function=_MockFunction(
                                    name="patch_workspace_file",
                                    arguments=json.dumps(
                                        {
                                            "path": "harness.py",
                                            "old_text": "return {'y': float(sample['x']) + 0.0}",
                                            "new_text": "return {'y': float(sample['x']) * 2.0}",
                                        }
                                    ),
                                ),
                            ),
                            _MockToolCall(
                                id="call_3",
                                function=_MockFunction(
                                    name="check_harness_contract",
                                    arguments=json.dumps({"path": "harness.py"}),
                                ),
                            ),
                        ],
                    )
                )
            ],
            usage=_MockUsage(prompt_tokens=200, completion_tokens=60, total_tokens=260),
        ),
        # Turn 3: final response without tool calls
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockMessage(
                        content="Patched transform() and verified contract passes.",
                        tool_calls=[],
                    )
                )
            ],
            usage=_MockUsage(prompt_tokens=260, completion_tokens=18, total_tokens=278),
        ),
    ]

    mock_client = _MockOpenAIClient(scripted)
    evolver = OpenAICompatEvolver(
        toolbox=toolbox,
        model="mock-deepseek-chat",
        client=mock_client,
        max_turns=5,
    )

    result = evolver.run_evolution_round(
        system_prompt="You are a clean-room harness evolver.",
        user_prompt="Fix the linear scaling in harness.py.",
    )

    assert result.stopped_reason == "completed"
    assert result.turns_used == 3
    assert "Patched transform()" in result.final_message
    assert len(result.tool_calls_made) == 3
    assert result.tool_calls_made[1]["result"]["ok"] is True
    assert result.tool_calls_made[2]["result"]["passed"] is True
    assert "float(sample['x']) * 2.0" in toolbox.read_workspace_file("harness.py")

    # Verify exact token accounting across all 3 turns.
    assert result.usage.prompt_tokens == 120 + 200 + 260
    assert result.usage.completion_tokens == 25 + 60 + 18
    assert result.usage.total_tokens == 145 + 260 + 278
    assert result.usage.reasoning_tokens == 0


@dataclass
class _MockCompletionDetails:
    reasoning_tokens: int


@dataclass
class _MockReasoningUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    completion_tokens_details: _MockCompletionDetails


@dataclass
class _MockReasoningMessage:
    content: str | None
    tool_calls: list[_MockToolCall] | None = None
    reasoning_content: str | None = None
    model_extra: dict[str, Any] | None = None


class _MockBadTempError(Exception):
    status_code = 400


class _MockRejectTempCompletionsAPI:
    def __init__(self, scripted_responses: list[_MockResponse]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _MockResponse:
        # Deep-copy messages snapshot so assertions inspect what was actually sent on each call.
        snapshot = dict(kwargs)
        snapshot["messages"] = json.loads(json.dumps(kwargs["messages"]))
        self.calls.append(snapshot)
        if "temperature" in kwargs:
            raise _MockBadTempError(
                "Error code: 400 - Unsupported parameter: 'temperature' is not supported."
            )
        return self._responses.pop(0)


class _MockSnapshotCompletionsAPI:
    def __init__(self, scripted_responses: list[Any]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        snapshot = dict(kwargs)
        snapshot["messages"] = json.loads(json.dumps(kwargs["messages"]))
        self.calls.append(snapshot)
        return self._responses.pop(0)


def test_evolver_preserves_reasoning_content_and_counts_reasoning_tokens(tmp_path: Path) -> None:
    workspace = tmp_path / "ws_reasoning"
    toolbox = WorkspaceToolBox(workspace)
    toolbox.write_workspace_file("harness.py", "VAL = 1\n")

    scripted = [
        # Turn 1: reasoning_content on direct attribute
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockReasoningMessage(  # type: ignore[arg-type]
                        content="",
                        reasoning_content="Step 1: inspect harness.py first.",
                        tool_calls=[
                            _MockToolCall(
                                id="rc_1",
                                function=_MockFunction(
                                    name="read_workspace_file",
                                    arguments=json.dumps({"path": "harness.py"}),
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=_MockReasoningUsage(  # type: ignore[arg-type]
                prompt_tokens=100,
                completion_tokens=90,
                total_tokens=190,
                completion_tokens_details=_MockCompletionDetails(reasoning_tokens=70),
            ),
        ),
        # Turn 2: reasoning_content via Pydantic model_extra dict
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockReasoningMessage(  # type: ignore[arg-type]
                        content="",
                        reasoning_content=None,
                        model_extra={"reasoning_content": "Step 2: patch VAL to 2."},
                        tool_calls=[
                            _MockToolCall(
                                id="rc_2",
                                function=_MockFunction(
                                    name="patch_workspace_file",
                                    arguments=json.dumps(
                                        {
                                            "path": "harness.py",
                                            "old_text": "VAL = 1",
                                            "new_text": "VAL = 2",
                                        }
                                    ),
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=_MockReasoningUsage(  # type: ignore[arg-type]
                prompt_tokens=210,
                completion_tokens=110,
                total_tokens=320,
                completion_tokens_details=_MockCompletionDetails(reasoning_tokens=85),
            ),
        ),
        # Turn 3: final answer
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockReasoningMessage(  # type: ignore[arg-type]
                        content="Updated VAL to 2.",
                        reasoning_content="Done.",
                        tool_calls=[],
                    )
                )
            ],
            usage=_MockReasoningUsage(  # type: ignore[arg-type]
                prompt_tokens=300,
                completion_tokens=40,
                total_tokens=340,
                completion_tokens_details=_MockCompletionDetails(reasoning_tokens=25),
            ),
        ),
    ]

    completions_api = _MockSnapshotCompletionsAPI(scripted)
    mock_client = type(
        "_Client",
        (),
        {"chat": type("_Chat", (), {"completions": completions_api})()},
    )()

    evolver = OpenAICompatEvolver(
        toolbox=toolbox,
        model="mock-deepseek-reasoner",
        client=mock_client,
        max_turns=5,
        omit_temperature=True,
    )
    result = evolver.run_evolution_round("sys", "usr")

    assert result.stopped_reason == "completed"
    assert result.turns_used == 3
    assert result.usage.reasoning_tokens == 70 + 85 + 25
    assert result.usage.prompt_tokens == 100 + 210 + 300
    assert result.usage.completion_tokens == 90 + 110 + 40
    assert "VAL = 2" in toolbox.read_workspace_file("harness.py")

    # Confirm omit_temperature=True never sends temperature.
    for call in completions_api.calls:
        assert "temperature" not in call

    # Confirm Turn 2 & Turn 3 requests received prior assistant reasoning_content verbatim.
    turn2_assistant_msgs = [
        m for m in completions_api.calls[1]["messages"] if m["role"] == "assistant"
    ]
    assert len(turn2_assistant_msgs) == 1
    assert turn2_assistant_msgs[0]["reasoning_content"] == "Step 1: inspect harness.py first."

    turn3_assistant_msgs = [
        m for m in completions_api.calls[2]["messages"] if m["role"] == "assistant"
    ]
    assert len(turn3_assistant_msgs) == 2
    assert turn3_assistant_msgs[1]["reasoning_content"] == "Step 2: patch VAL to 2."


def test_evolver_temperature_400_fallback_retries_cleanly(tmp_path: Path) -> None:
    workspace = tmp_path / "ws_temp_fallback"
    toolbox = WorkspaceToolBox(workspace)
    toolbox.write_workspace_file("harness.py", "X = 0\n")

    scripted = [
        _MockResponse(
            choices=[
                _MockChoice(
                    message=_MockMessage(
                        content="",
                        tool_calls=[
                            _MockToolCall(
                                id="t_1",
                                function=_MockFunction(
                                    name="list_workspace_files",
                                    arguments="{}",
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=_MockUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
        ),
        _MockResponse(
            choices=[_MockChoice(message=_MockMessage(content="All set.", tool_calls=[]))],
            usage=_MockUsage(prompt_tokens=80, completion_tokens=12, total_tokens=92),
        ),
    ]

    completions_api = _MockRejectTempCompletionsAPI(scripted)
    mock_client = type(
        "_Client",
        (),
        {"chat": type("_Chat", (), {"completions": completions_api})()},
    )()

    evolver = OpenAICompatEvolver(
        toolbox=toolbox,
        model="mock-reasoning-no-temp",
        client=mock_client,
        max_turns=4,
    )
    result = evolver.run_evolution_round("sys", "usr")

    assert result.stopped_reason == "completed"
    assert result.turns_used == 2
    # Call 0 tried with temperature -> 400; Call 1 retried without temperature; Call 2 omitted it.
    assert len(completions_api.calls) == 3
    assert "temperature" in completions_api.calls[0]
    assert "temperature" not in completions_api.calls[1]
    assert "temperature" not in completions_api.calls[2]
