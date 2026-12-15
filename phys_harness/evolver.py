# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""OpenAI-compatible LLM evolver and pure-Python sandboxed workspace toolbox."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from phys_harness.audit import HarnessAuditor


class WorkspaceToolBox:
    """Pure-Python restricted workspace tool set for outer-loop harness evolution.

    Security invariants:
      - No shell / bash execution exposed.
      - Strict workspace containment: blocks ``..`` traversal, absolute paths,
        drive-letter escapes, symlinks escaping root, and ``.git`` tampering.
      - Exact unique-match patching for deterministic edits.
    """

    def __init__(
        self,
        workspace_dir: Path | str,
        *,
        auditor: HarnessAuditor | None = None,
        required_hooks: Sequence[str] = (),
        synthetic_inputs: dict[str, Any] | None = None,
        protected_sample_ids: Iterable[str] = (),
        output_validator: Callable[[str, Any], tuple[bool, str]] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.auditor = auditor or HarnessAuditor()
        self.required_hooks = tuple(required_hooks)
        self.synthetic_inputs = dict(synthetic_inputs or {})
        self.protected_sample_ids = tuple(str(sid) for sid in protected_sample_ids)
        self.output_validator = output_validator

    def _resolve_safe_path(self, rel_path: str, *, allow_root: bool = False) -> Path:
        if "\x00" in rel_path:
            raise PermissionError("Invalid null byte in path.")

        normalized = rel_path.strip()
        if allow_root and normalized in ("", "."):
            return self.workspace_dir
        if not normalized:
            raise PermissionError("Empty relative path is not allowed.")

        raw = Path(normalized)
        if raw.is_absolute() or normalized.startswith(("/", "\\")):
            raise PermissionError(f"Absolute path blocked: '{rel_path}'")
        if raw.drive or (raw.parts and ":" in raw.parts[0]):
            raise PermissionError(f"Drive-qualified path blocked: '{rel_path}'")

        resolved = (self.workspace_dir / raw).resolve()
        try:
            rel_to_root = resolved.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise PermissionError(
                f"Path traversal outside workspace blocked: '{rel_path}'"
            ) from exc

        if rel_to_root.parts and rel_to_root.parts[0] == ".git":
            raise PermissionError(f"Access to '.git' directory is blocked: '{rel_path}'")

        return resolved

    def list_workspace_files(self, subdir: str = "") -> list[str]:
        """List relative POSIX paths inside the workspace (excluding .git and __pycache__)."""
        base = self._resolve_safe_path(subdir, allow_root=True)
        if not base.exists():
            raise FileNotFoundError(f"Directory does not exist: '{subdir}'")
        if not base.is_dir():
            raise NotADirectoryError(f"Path is not a directory: '{subdir}'")

        files: list[str] = []
        for entry in base.rglob("*"):
            if not entry.is_file():
                continue
            rel = entry.resolve().relative_to(self.workspace_dir)
            if any(part in (".git", "__pycache__") for part in rel.parts):
                continue
            files.append(rel.as_posix())
        return sorted(files)

    def read_workspace_file(self, path: str) -> str:
        """Read a UTF-8 text file within the workspace."""
        target = self._resolve_safe_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        return target.read_text(encoding="utf-8")

    def patch_workspace_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
    ) -> dict[str, Any]:
        """Replace an exact, unique substring ``old_text`` with ``new_text``.

        Raises ``ValueError`` if ``old_text`` is empty, not found (0 matches),
        or ambiguous (> 1 matches).
        """
        if not old_text:
            raise ValueError("old_text must be non-empty.")

        target = self._resolve_safe_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_text)
        if occurrences == 0:
            raise ValueError(f"Patch rejected: old_text not found in '{path}'.")
        if occurrences > 1:
            raise ValueError(
                f"Patch rejected: old_text matched {occurrences} times in '{path}' "
                "(must match exactly once)."
            )

        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return {
            "ok": True,
            "path": target.relative_to(self.workspace_dir).as_posix(),
            "replacements": 1,
        }

    def write_workspace_file(self, path: str, content: str) -> dict[str, Any]:
        """Write UTF-8 text to a workspace file, creating parent directories if needed."""
        target = self._resolve_safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": target.relative_to(self.workspace_dir).as_posix(),
            "bytes_written": len(content.encode("utf-8")),
        }

    def check_harness_contract(self, path: str = "harness.py") -> dict[str, Any]:
        """Run AST security, anti-cheat, and synthetic contract verification on a file."""
        target = self._resolve_safe_path(path)
        result = self.auditor.check_contract(
            target,
            required_hooks=self.required_hooks,
            synthetic_inputs=self.synthetic_inputs,
            protected_sample_ids=self.protected_sample_ids,
            output_validator=self.output_validator,
        )
        return result.to_dict()

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function calling tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_workspace_files",
                    "description": "List relative files inside the evolution workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "subdir": {
                                "type": "string",
                                "description": "Optional relative subdirectory to list.",
                            }
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_workspace_file",
                    "description": "Read a UTF-8 file from the evolution workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative path of the file to read.",
                            }
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "patch_workspace_file",
                    "description": (
                        "Replace an exact unique substring old_text with new_text in a file."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                        },
                        "required": ["path", "old_text", "new_text"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_workspace_file",
                    "description": "Write full UTF-8 content to a file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_harness_contract",
                    "description": (
                        "Run AST safety audit, anti-cheat scan, and synthetic contract checks."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative harness file path (default: harness.py).",
                            }
                        },
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an LLM tool call by name and return a JSON-serializable response."""
        try:
            if name == "list_workspace_files":
                files = self.list_workspace_files(subdir=str(arguments.get("subdir", "")))
                return {"ok": True, "files": files}
            if name == "read_workspace_file":
                content = self.read_workspace_file(path=str(arguments["path"]))
                return {"ok": True, "content": content}
            if name == "patch_workspace_file":
                return self.patch_workspace_file(
                    path=str(arguments["path"]),
                    old_text=str(arguments["old_text"]),
                    new_text=str(arguments["new_text"]),
                )
            if name == "write_workspace_file":
                return self.write_workspace_file(
                    path=str(arguments["path"]),
                    content=str(arguments["content"]),
                )
            if name == "check_harness_contract":
                return self.check_harness_contract(
                    path=str(arguments.get("path", "harness.py"))
                )
            return {"ok": False, "error": f"Unknown tool: '{name}'"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@dataclass(slots=True)
class TokenUsage:
    """Accumulated prompt, completion, reasoning, and total token counts."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
        reasoning_tokens: int = 0,
    ) -> None:
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.reasoning_tokens += int(reasoning_tokens)
        if total_tokens is not None:
            self.total_tokens += int(total_tokens)
        else:
            self.total_tokens += int(prompt_tokens) + int(completion_tokens)


@dataclass(slots=True)
class EvolutionRunResult:
    """Result of one OpenAI-compatible tool-calling evolution session."""

    final_message: str
    turns_used: int
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    stopped_reason: str = "completed"


def _extract_reasoning_tokens(usage: Any) -> int:
    """Extract reasoning_tokens from OpenAI-compatible usage payloads (0 if absent)."""
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return int(details.get("reasoning_tokens") or 0)
        if usage.get("reasoning_tokens") is not None:
            return int(usage.get("reasoning_tokens") or 0)
        return 0

    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return int(details.get("reasoning_tokens") or 0)
        rt = getattr(details, "reasoning_tokens", None)
        if rt is not None:
            return int(rt or 0)

    rt_direct = getattr(usage, "reasoning_tokens", None)
    if rt_direct is not None:
        return int(rt_direct or 0)
    model_extra = getattr(usage, "model_extra", None)
    if isinstance(model_extra, dict) and model_extra.get("reasoning_tokens") is not None:
        return int(model_extra.get("reasoning_tokens") or 0)
    return 0


def _extract_usage(response: Any) -> tuple[int, int, int, int]:
    """Extract (prompt, completion, total, reasoning) tokens from SDK or dict response."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0, 0, 0
    reasoning = _extract_reasoning_tokens(usage)
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        total = int(usage.get("total_tokens", prompt + completion) or (prompt + completion))
        return prompt, completion, total, reasoning
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total_raw = getattr(usage, "total_tokens", None)
    total = int(total_raw) if total_raw is not None else prompt + completion
    return prompt, completion, total, reasoning


def _extract_reasoning_fields(message: Any) -> dict[str, Any]:
    """Preserve provider reasoning fields (e.g. reasoning_content) on assistant messages."""
    extra_fields: dict[str, Any] = {}
    model_extra = getattr(message, "model_extra", None)
    for field_name in ("reasoning_content", "reasoning"):
        val: Any = None
        if isinstance(message, dict):
            val = message.get(field_name)
        else:
            val = getattr(message, field_name, None)
            if val is None and isinstance(model_extra, dict):
                val = model_extra.get(field_name)
        if val is not None:
            extra_fields[field_name] = val
    return extra_fields


def _is_temperature_unsupported_error(exc: Exception) -> bool:
    """Detect HTTP 400 errors caused by reasoning models rejecting the temperature parameter."""
    status_code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    is_bad_request = (
        status_code == 400
        or type(exc).__name__ == "BadRequestError"
        or "error code: 400" in msg
        or "status 400" in msg
    )
    return is_bad_request and "temperature" in msg


class OpenAICompatEvolver:
    """OpenAI-compatible Tool Calling outer-loop evolver with DI client support."""

    def __init__(
        self,
        toolbox: WorkspaceToolBox,
        *,
        model: str | None = None,
        client: Any = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_turns: int = 8,
        temperature: float = 0.2,
        omit_temperature: bool = False,
    ) -> None:
        self.toolbox = toolbox
        self.model = model or os.environ.get("PHYS_HARNESS_MODEL", "deepseek-chat")
        self.max_turns = max_turns
        self.temperature = temperature
        self.omit_temperature = omit_temperature
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from openai import OpenAI

        resolved_key = self._api_key or os.environ.get("PHYS_HARNESS_API_KEY")
        resolved_base = self._base_url or os.environ.get("PHYS_HARNESS_BASE_URL")
        if not resolved_key:
            raise ValueError(
                "No LLM client injected and PHYS_HARNESS_API_KEY is not set."
            )
        kwargs: dict[str, Any] = {"api_key": resolved_key}
        if resolved_base:
            kwargs["base_url"] = resolved_base
        self._client = OpenAI(**kwargs)
        return self._client

    def run_evolution_round(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> EvolutionRunResult:
        """Execute a multi-turn OpenAI-compatible tool-calling evolution loop."""
        client = self._get_client()
        tools = self.toolbox.tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        usage = TokenUsage()
        tool_calls_log: list[dict[str, Any]] = []
        last_content = ""
        drop_temperature = self.omit_temperature

        for turn in range(1, self.max_turns + 1):
            request_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": tools,
            }
            if not drop_temperature:
                request_kwargs["temperature"] = self.temperature

            try:
                response = client.chat.completions.create(**request_kwargs)
            except Exception as exc:  # noqa: BLE001
                if not drop_temperature and _is_temperature_unsupported_error(exc):
                    drop_temperature = True
                    request_kwargs.pop("temperature", None)
                    response = client.chat.completions.create(**request_kwargs)
                else:
                    raise

            prompt_t, completion_t, total_t, reasoning_t = _extract_usage(response)
            usage.add(prompt_t, completion_t, total_t, reasoning_tokens=reasoning_t)

            choice = response.choices[0]
            message = choice.message
            content = getattr(message, "content", None) or ""
            last_content = content
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                return EvolutionRunResult(
                    final_message=content,
                    turns_used=turn,
                    tool_calls_made=tool_calls_log,
                    usage=usage,
                    stopped_reason="completed",
                )

            assistant_tool_calls_payload: list[dict[str, Any]] = []
            for tc in tool_calls:
                assistant_tool_calls_payload.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )
            assistant_message_payload: dict[str, Any] = {
                "role": "assistant",
                "content": content,
                "tool_calls": assistant_tool_calls_payload,
            }
            assistant_message_payload.update(_extract_reasoning_fields(message))
            messages.append(assistant_message_payload)

            for tc in tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tool arguments JSON must decode to an object.")
                except Exception as exc:  # noqa: BLE001
                    tool_result: dict[str, Any] = {
                        "ok": False,
                        "error": f"Invalid tool arguments JSON: {exc}",
                    }
                    parsed_args = {"_raw": raw_args}
                else:
                    tool_result = self.toolbox.dispatch_tool(fn_name, parsed_args)

                tool_calls_log.append(
                    {
                        "turn": turn,
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "arguments": parsed_args,
                        "result": tool_result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        return EvolutionRunResult(
            final_message=last_content,
            turns_used=self.max_turns,
            tool_calls_made=tool_calls_log,
            usage=usage,
            stopped_reason="max_turns_reached",
        )
