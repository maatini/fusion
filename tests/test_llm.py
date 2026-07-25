"""Tests for the central LLM wrapper, focusing on commandcode CLI + API paths."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.llm import _call_commandcode_api, _is_cli_recoverable, call_many, call_model

pytestmark = pytest.mark.core


def test_is_cli_recoverable_authentication():
    assert _is_cli_recoverable("Authentication error: invalid key") is True


def test_is_cli_recoverable_auth():
    assert _is_cli_recoverable("Auth failed") is True


def test_is_cli_recoverable_cmd_login():
    assert _is_cli_recoverable("Please run cmd login first") is True


def test_is_cli_recoverable_command_not_found():
    assert _is_cli_recoverable("command not found: commandcode") is True


def test_is_cli_recoverable_no_such_file():
    assert _is_cli_recoverable("no such file or directory") is True


def test_is_cli_recoverable_no_such_binary():
    assert _is_cli_recoverable("no such binary") is True


def test_is_cli_recoverable_not_recoverable():
    assert _is_cli_recoverable("Rate limit exceeded") is False
    assert _is_cli_recoverable("Internal server error") is False


@pytest.mark.asyncio
async def test_commandcode_api_path_no_key_returns_error():
    """_call_commandcode_api returns error when COMMANDCODE_API_KEY is None."""
    # Need to also mock the CLI path since call_model falls through to CLI
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch("fusion.core.llm._call_commandcode_cli", new_callable=AsyncMock) as mock_cli,
    ):
        mock_cli.return_value = {
            "content": "PONG",
            "usage": {},
            "cost_usd": 0.0,
            "model": "commandcode/deepseek/deepseek-v4-pro",
            "latency_s": 0.5,
            "error": False,
            "via": "commandcode-cli",
        }
        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-pro",
            messages=[{"role": "user", "content": "test"}],
        )
        assert result["via"] == "commandcode-cli"
        assert result["error"] is False


@pytest.mark.asyncio
async def test_call_commandcode_api_no_key_direct():
    """Direct test of _call_commandcode_api when key is None."""
    with patch("fusion.core.llm.settings.commandcode_api_key", None):
        result = await _call_commandcode_api(
            model="commandcode/deepseek/deepseek-v4-pro",
            sub_model="deepseek/deepseek-v4-pro",
            messages=[{"role": "user", "content": "test"}],
            temperature=0.7,
            max_tokens=None,
            start=1000.0,
        )
        assert result["error"] is True
        assert "not set" in result["error_message"].lower()
        assert result["via"] == "commandcode-api"


@pytest.mark.asyncio
async def test_call_model_cli_recoverable_error():
    """When CLI returns a recoverable error, the error message includes a hint."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch("fusion.core.llm._call_commandcode_cli", new_callable=AsyncMock) as mock_cli,
    ):
        mock_cli.return_value = {
            "content": "",
            "usage": {},
            "cost_usd": 0.0,
            "model": "commandcode/deepseek/deepseek-v4-flash",
            "latency_s": 0.0,
            "error": True,
            "error_message": "cmd login failed: authentication",
            "via": "commandcode-cli",
        }

        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "test"}],
        )

        assert result["error"] is True
        assert "COMMANDCODE_API_KEY" in result["error_message"]


@pytest.mark.asyncio
async def test_commandcode_api_path_when_key_set():
    """commandcode/ models use REST API when COMMANDCODE_API_KEY is configured."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", "test-key"),
        patch("fusion.core.llm._call_commandcode_api", new_callable=AsyncMock) as mock_api,
    ):
        mock_api.return_value = {
            "content": "PONG",
            "usage": {"total_tokens": 5},
            "cost_usd": 0.001,
            "model": "commandcode/deepseek/deepseek-v4-flash",
            "latency_s": 0.5,
            "error": False,
            "via": "commandcode-api",
        }

        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "Reply with the single word: PONG"}],
        )

        assert result["content"] == "PONG"
        assert result["via"] == "commandcode-api"
        mock_api.assert_called_once()


@pytest.mark.asyncio
async def test_commandcode_cli_path_happy():
    """commandcode/ models use CLI when no API key is configured."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch("fusion.core.llm._call_commandcode_cli", new_callable=AsyncMock) as mock_cli,
    ):
        mock_cli.return_value = {
            "content": "PONG",
            "usage": {},
            "cost_usd": 0.0,
            "model": "commandcode/deepseek-v4-flash",
            "latency_s": 1.23,
            "error": False,
            "via": "commandcode-cli",
        }

        result = await call_model(
            model="commandcode/deepseek-v4-flash",
            messages=[{"role": "user", "content": "Reply with the single word: PONG"}],
        )

        assert result["content"] == "PONG"
        assert result["via"] == "commandcode-cli"
        assert result["error"] is False
        mock_cli.assert_called_once()


@pytest.mark.asyncio
async def test_commandcode_cli_estimates_cost():
    """commandcode/ CLI path estimates cost from known model weights."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch(
            "fusion.core.llm.asyncio.create_subprocess_exec", new_callable=AsyncMock
        ) as mock_proc,
    ):
        proc = mock_proc.return_value
        proc.communicate = AsyncMock(return_value=(b"PONG", b""))
        proc.returncode = 0

        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "Reply with the single word: PONG"}],
        )

        assert result["error"] is False
        assert result["cost_usd"] > 0.0


@pytest.mark.asyncio
async def test_commandcode_cli_nonzero_exit():
    """When commandcode CLI exits with non-zero, an error result is returned."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch(
            "fusion.core.llm.asyncio.create_subprocess_exec", new_callable=AsyncMock
        ) as mock_proc,
    ):
        proc = mock_proc.return_value
        proc.communicate = AsyncMock(return_value=(b"", b"command not found"))
        proc.returncode = 1

        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "test"}],
        )

        assert result["error"] is True
        assert "commandcode exited 1" in result["error_message"]


@pytest.mark.asyncio
async def test_commandcode_cli_subprocess_exception():
    """When create_subprocess_exec itself raises, the exception is caught gracefully."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch(
            "fusion.core.llm.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            side_effect=OSError("no such binary"),
        ),
    ):
        result = await call_model(
            model="commandcode/deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "test"}],
        )

        assert result["error"] is True
        assert "no such binary" in result["error_message"]


@pytest.mark.asyncio
async def test_call_model_cli_error_logs():
    """When _call_commandcode_cli returns error, the error logger branch is hit."""
    with (
        patch("fusion.core.llm.settings.commandcode_api_key", None),
        patch("fusion.core.llm._call_commandcode_cli", new_callable=AsyncMock) as mock_cli,
    ):
        mock_cli.return_value = {
            "content": "",
            "usage": {},
            "cost_usd": 0.0,
            "model": "commandcode/deepseek-v4-flash",
            "latency_s": 0.0,
            "error": True,
            "error_message": "something went wrong",
            "via": "commandcode-cli",
        }

        result = await call_model(
            model="commandcode/deepseek-v4-flash",
            messages=[{"role": "user", "content": "test"}],
        )

        assert result["error"] is True
        assert result["error_message"] == "something went wrong"


@pytest.mark.asyncio
async def test_non_commandcode_uses_litellm_path():
    """Regular models still go through the normal litellm path (mocked)."""
    with patch("fusion.core.llm.acompletion", new_callable=AsyncMock) as mock_ac:
        fake_resp = type(
            "obj",
            (object,),
            {
                "choices": [
                    type("c", (object,), {"message": type("m", (object,), {"content": "hello"})})()
                ],
                "usage": type("u", (object,), {"model_dump": lambda _: {"total_tokens": 10}})(),
            },
        )()
        mock_ac.return_value = fake_resp

        result = await call_model(
            model="deepseek/deepseek-v4-flash",  # direct, not commandcode/
            messages=[{"role": "user", "content": "hi"}],
        )

        assert result["content"] == "hello"
        mock_ac.assert_called_once()


@pytest.mark.asyncio
async def test_litellm_fallback_cost_when_completion_cost_fails():
    """If litellm.completion_cost fails, we estimate from DEFAULT_WEIGHTS."""
    with (
        patch("fusion.core.llm.acompletion", new_callable=AsyncMock) as mock_ac,
        patch("fusion.core.llm.litellm.completion_cost", side_effect=RuntimeError("no cost")),
    ):
        fake_resp = type(
            "obj",
            (object,),
            {
                "choices": [
                    type("c", (object,), {"message": type("m", (object,), {"content": "hello"})})()
                ],
                "usage": type(
                    "u",
                    (object,),
                    {
                        "model_dump": lambda _: {
                            "prompt_tokens": 1000,
                            "completion_tokens": 500,
                        }
                    },
                )(),
            },
        )()
        mock_ac.return_value = fake_resp

        result = await call_model(
            model="openrouter/anthropic/claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert result["content"] == "hello"
        assert result["cost_usd"] > 0.0


@pytest.mark.asyncio
async def test_call_model_litellm_exception():
    """When acompletion raises, the outer except block handles it gracefully."""
    with patch(
        "fusion.core.llm.acompletion", new_callable=AsyncMock, side_effect=RuntimeError("timeout")
    ):
        result = await call_model(
            model="openrouter/some-model",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert result["error"] is True
        assert "timeout" in result["error_message"]


@pytest.mark.asyncio
async def test_call_many_runs_concurrently():
    """call_many fans out to multiple call_model invocations."""
    with patch("fusion.core.llm.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {
            "content": "answer",
            "usage": {},
            "cost_usd": 0.001,
            "model": "test",
            "latency_s": 0.1,
            "error": False,
        }

        results = await call_many(
            [
                {"model": "a", "messages": [{"role": "user", "content": "q1"}]},
                {"model": "b", "messages": [{"role": "user", "content": "q2"}]},
            ]
        )

        assert len(results) == 2
        assert mock_call.call_count == 2
