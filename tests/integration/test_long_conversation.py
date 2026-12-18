from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletionMessage

from mini_agent.agent.agent import Agent
from mini_agent.agent.events import (
    AgentEvent,
    ContextUsage,
    ContextWarning,
    HistoryCompacted,
    HistoryTruncated,
)
from mini_agent.context import ContextLevel, ContextSettings
from mini_agent.telemetry.telemetry import LLMCallMetrics
from tests.integration.fakes import FakeLLM, final_response, tool_call_response

RELEASE_SUMMARY = (
    "## Requirements\nKeep release configuration in TOML.\n"
    "## Decisions and progress\nDeploy first to staging.\n"
    "## Open work\nReview release readiness."
)


@pytest.fixture
def release_history(
    sample_project: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[str], list[tuple[ChatCompletionMessage, LLMCallMetrics]]]:
    monkeypatch.setattr("mini_agent.agent.agent.agent_trace", lambda: nullcontext(Mock()))
    monkeypatch.setattr(
        "mini_agent.agent.tool_execution.tool_trace", lambda name: nullcontext(Mock())
    )
    prompts = [
        "Keep release configuration in TOML.",
        *(f"Review release checklist item {item}." for item in range(1, 11)),
        "Choose a deployment target.",
    ]
    responses = []
    for index in range(len(prompts)):
        metrics = LLMCallMetrics(0.1, 200 + 50 * index, 20)
        read = tool_call_response("read_file", {"path": "README.md"}, f"history-{index}")
        answer = (
            "Deploy first to staging." if index == len(prompts) - 1 else f"Recorded review {index}."
        )
        responses.extend([(read, metrics), (final_response(answer), metrics)])
    return prompts, responses


def tool_batches(messages: list[dict[str, Any]]) -> list[list[str]]:
    batches = []
    for index, message in enumerate(messages):
        if message.get("tool_calls"):
            assert message["role"] == "assistant"
            call_ids = [call["id"] for call in message["tool_calls"]]
            results = messages[index + 1 : index + 1 + len(call_ids)]
            assert [result["role"] for result in results] == ["tool"] * len(call_ids)
            assert [result["tool_call_id"] for result in results] == call_ids
            batches.append(call_ids)
    assert sum(message["role"] == "tool" for message in messages) == sum(map(len, batches))
    return batches


@pytest.mark.integration
@pytest.mark.parametrize("summary_finish", ["stop", "length"], ids=["compaction", "fallback"])
def test_long_session_preserves_tool_batches_after_context_reduction(
    release_history: tuple[list[str], list[tuple[ChatCompletionMessage, LLMCallMetrics]]],
    summary_finish: str,
) -> None:
    prompts, responses = release_history
    reads = [
        tool_call_response("read_file", {"path": "README.md"}, f"active-{index}")
        for index in range(1, 5)
    ]
    source_read = tool_call_response("read_file", {"path": "src/main.py"}, "active-5")
    reads[-1].tool_calls.extend(source_read.tool_calls)
    llm = FakeLLM(
        [
            *responses,
            *[
                (read, LLMCallMetrics(0.1, tokens, 20))
                for read, tokens in zip(reads, [799, 800, 949, 950], strict=True)
            ],
            (
                final_response(RELEASE_SUMMARY),
                LLMCallMetrics(0.1, 960, 60, finish_reason=summary_finish),
            ),
            (final_response("Reviewed the release."), LLMCallMetrics(0.1, 400, 20)),
            (final_response("Prepared the checklist."), LLMCallMetrics(0.1, 440, 20)),
        ]
    )
    events: list[AgentEvent] = []
    agent = Agent(
        llm,
        on_event=events.append,
        context_settings=ContextSettings(context_window=1200, output_reserve=200),
    )
    for prompt in prompts:
        agent.run(prompt)
    events.clear()

    active_task = "Review release readiness."
    assert agent.run(active_task) == "Reviewed the release."
    assert [event.input_tokens for event in events if isinstance(event, ContextUsage)] == [
        799,
        800,
        949,
        950,
        400,
    ]
    assert [event for event in events if isinstance(event, ContextWarning)] == [
        ContextWarning(2, ContextLevel.WARNING, 800, 1000, 80.0),
        ContextWarning(4, ContextLevel.CRITICAL, 950, 1000, 95.0),
    ]

    before, summary_call, reduced_call = llm.calls[-3:]
    assert summary_call["tools"] == []
    transcript = summary_call["messages"][-1]["content"]
    assert prompts[0] in transcript
    assert "Deploy first to staging." in transcript
    assert "active-1" not in transcript

    messages = reduced_call["messages"]
    system_prompt = before["messages"][0]["content"]
    active_batches = [["active-1"], ["active-2"], ["active-3"], ["active-4", "active-5"]]
    history_batches = [[f"history-{index}"] for index in range(len(prompts))]
    assert tool_batches(before["messages"]) == history_batches + active_batches[:-1]
    remaining_prompts = [message["content"] for message in messages if message["role"] == "user"]
    history_events = [
        event for event in events if isinstance(event, (HistoryCompacted, HistoryTruncated))
    ]
    if summary_finish == "stop":
        assert history_events == [HistoryCompacted()]
        assert messages[0]["content"].startswith(system_prompt)
        assert RELEASE_SUMMARY in messages[0]["content"]
        assert remaining_prompts == [active_task]
        assert tool_batches(messages) == active_batches
    else:
        assert history_events == [HistoryTruncated()]
        assert messages[0]["content"] == system_prompt
        assert messages[1] == {"role": "user", "content": prompts[1]}
        assert remaining_prompts == [*prompts[1:], active_task]
        assert tool_batches(messages) == history_batches[1:] + active_batches

    assert agent.run("Prepare the release checklist.") == "Prepared the checklist."
    assert llm.calls[-1]["messages"] == [
        *messages,
        {"role": "assistant", "content": "Reviewed the release."},
        {"role": "user", "content": "Prepare the release checklist."},
    ]
