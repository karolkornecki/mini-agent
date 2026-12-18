import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError
from openai.types.chat import ChatCompletionMessage

from mini_agent.agent.agent import Agent
from mini_agent.agent.events import AgentEvent, TextDelta, ToolFinished
from mini_agent.cli.renderer import CLIRenderer
from mini_agent.context import ContextSettings
from mini_agent.telemetry.telemetry import LLMCallMetrics
from tests.integration.fakes import FakeLLM, fake_metrics, final_response, tool_call_response


@pytest.fixture(autouse=True)
def offline_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mini_agent.agent.agent.agent_trace", lambda: nullcontext(Mock()))
    monkeypatch.setattr(
        "mini_agent.agent.tool_execution.tool_trace", lambda name: nullcontext(Mock())
    )


def read_calls(*call_ids: str) -> ChatCompletionMessage:
    response = tool_call_response("read_file", {"path": "README.md"}, call_ids[0])
    for call_id in call_ids[1:]:
        call = tool_call_response("read_file", {"path": "README.md"}, call_id)
        response.tool_calls.extend(call.tool_calls)
    return response


@pytest.mark.integration
def test_tool_output_cap_preserves_call_ids_and_full_execution_events(project: Path) -> None:
    (project / "large.txt").write_text("é" * 64, encoding="utf-8")
    (project / "exact.txt").write_text("a" * 30, encoding="utf-8")
    response = tool_call_response("read_file", {"path": "large.txt"}, "large")
    exact = tool_call_response("read_file", {"path": "exact.txt"}, "exact")
    invalid = tool_call_response("unknown_tool_" * 4, {}, "error")
    denied = tool_call_response("write_file", {"path": "never.txt", "content": ""}, "denied")
    response.tool_calls.extend(exact.tool_calls + invalid.tool_calls + denied.tool_calls)
    llm = FakeLLM([(response, fake_metrics()), (final_response("Done"), fake_metrics())])
    events: list[AgentEvent] = []
    agent = Agent(
        llm,
        on_event=events.append,
        approve=lambda name, arguments: False,
        context_settings=ContextSettings(max_tool_output_chars=32),
    )

    agent.run("Read the files")

    messages = llm.calls[1]["messages"]
    results = messages[3:]
    assert results == [
        {"role": "tool", "tool_call_id": "large", "content": '"ééééééé\n[Tool result truncated]'},
        {"role": "tool", "tool_call_id": "exact", "content": '"' + "a" * 30 + '"'},
        {"role": "tool", "tool_call_id": "error", "content": "Tool err\n[Tool result truncated]"},
        {"role": "tool", "tool_call_id": "denied", "content": "User rej\n[Tool result truncated]"},
    ]
    assert [message["tool_call_id"] for message in results] == [
        call["id"] for call in messages[2]["tool_calls"]
    ]
    finished = [event for event in events if isinstance(event, ToolFinished)]
    assert [event.status for event in finished] == ["success", "success", "error", "denied"]
    assert json.loads(finished[0].output) == "é" * 64
    assert finished[2].output == "Tool error: Unknown tool: " + "unknown_tool_" * 4
    assert finished[3].output == "User rejected execution of write_file"
    assert agent.metrics.tool_calls == 4
    assert agent.metrics.tool_errors == 1
    assert agent.messages[3:-1] == results
    assert not (project / "never.txt").exists()


@pytest.mark.integration
def test_critical_history_is_summarized_for_the_next_task() -> None:
    requirement = "Keep configuration in TOML."
    decision = "Use the existing settings loader."
    summary = (
        f"## Requirements\n- {requirement}\n"
        f"## Decisions and progress\n- {decision}\n"
        "## Open work\n- Add the timeout setting."
    )
    llm = FakeLLM(
        [
            (final_response(decision), LLMCallMetrics(0.1, 950, 20)),
            (final_response(summary), LLMCallMetrics(0.1, 120, 35)),
            (final_response("I added the timeout to the TOML configuration."), fake_metrics()),
        ]
    )
    events: list[AgentEvent] = []
    agent = Agent(
        llm,
        on_event=events.append,
        context_settings=ContextSettings(context_window=1200, output_reserve=200),
    )
    agent.run(f"Plan the settings change. {requirement}")
    events.clear()

    assert agent.run("Implement the plan.") == "I added the timeout to the TOML configuration."

    compaction_request = llm.calls[1]
    assert compaction_request["tools"] == []
    transcript = compaction_request["messages"][-1]["content"]
    assert requirement in transcript and decision in transcript
    assert "Implement the plan." not in transcript
    system, active = llm.calls[2]["messages"]
    assert system["role"] == "system"
    assert system["content"].startswith(llm.calls[0]["messages"][0]["content"])
    assert summary in system["content"]
    assert active == {"role": "user", "content": "Implement the plan."}
    assert [event.text for event in events if isinstance(event, TextDelta)] == [
        "I added the timeout to the TOML configuration."
    ]


@pytest.mark.integration
def test_compaction_tokens_are_reported_separately_and_in_task_totals() -> None:
    llm = FakeLLM(
        [
            (final_response("Plan ready"), LLMCallMetrics(0.1, 950, 20)),
            (
                final_response(
                    "## Requirements\nUse TOML.\n## Decisions and progress\nPlan ready."
                    "\n## Open work\nImplement the plan."
                ),
                LLMCallMetrics(0.1, 150, 25, cached_tokens=10),
            ),
            (final_response("Done"), LLMCallMetrics(0.1, 100, 8, cached_tokens=5)),
        ]
    )
    agent = Agent(llm, context_settings=ContextSettings(context_window=1200, output_reserve=200))
    agent.run("Plan a change to the TOML configuration")
    agent.run("Implement the plan")

    metrics = agent.metrics
    assert metrics.context_input_tokens == 100
    assert metrics.iterations == 1
    assert metrics.input_tokens_total == 250
    assert metrics.output_tokens_total == 33
    assert metrics.cached_tokens_total == 15
    report = metrics.report()
    assert "LLM calls: 2" in report
    assert "Compaction calls: 1" in report
    assert "Compaction input tokens: 150" in report
    assert "Compaction output tokens: 25" in report


@pytest.mark.integration
def test_unusable_summaries_remove_one_whole_turn_at_a_time(sample_project: Path, capsys) -> None:
    critical = LLMCallMetrics(0.1, 950, 20)
    unknown = LLMCallMetrics(0.1, 0, 0, usage_available=False)
    llm = FakeLLM(
        [
            (read_calls("old"), fake_metrics()),
            (final_response("Old answer"), fake_metrics()),
            (read_calls("middle_1", "middle_2"), fake_metrics()),
            (final_response("Middle answer"), fake_metrics()),
            (final_response("Recent answer"), fake_metrics()),
            (read_calls("active_1", "active_2"), critical),
            (
                final_response(
                    "## Requirements\nUse TOML.\n## Decisions and progress\nPlan ready."
                    "\n## Open work\nPartial summary"
                ),
                LLMCallMetrics(0.1, 150, 200, finish_reason="length"),
            ),
            (read_calls("active_3"), critical),
            (read_calls("unexpected_summary_tool"), fake_metrics()),
            (read_calls("active_4"), unknown),
            (final_response("Active answer"), fake_metrics()),
        ]
    )
    agent = Agent(
        llm,
        on_event=CLIRenderer().render,
        context_settings=ContextSettings(context_window=1200, output_reserve=200),
    )
    system = agent.messages[0]
    for task in ("Old", "Middle", "Recent", "Active"):
        agent.run(task)

    before, after_first, after_second, after_unknown = [
        call["messages"] for call in llm.calls[5:] if call["tools"]
    ]
    assert [message["content"] for message in before if message["role"] == "user"] == [
        "Old",
        "Middle",
        "Recent",
        "Active",
    ]
    assert after_first == [system, *before[5:], *after_first[-3:]]
    assert after_second == [system, *after_first[6:], *after_second[-2:]]
    assert after_unknown == [*after_second, *after_unknown[-2:]]
    for messages, expected_batches in (
        (after_first, [("middle_1", "middle_2"), ("active_1", "active_2")]),
        (after_second, [("active_1", "active_2"), ("active_3",)]),
        (after_unknown, [("active_1", "active_2"), ("active_3",), ("active_4",)]),
    ):
        batches = []
        for index, message in enumerate(messages):
            if message.get("tool_calls"):
                ids = tuple(call["id"] for call in message["tool_calls"])
                results = messages[index + 1 : index + 1 + len(ids)]
                assert all(result["role"] == "tool" for result in results)
                assert tuple(result["tool_call_id"] for result in results) == ids
                batches.append(ids)
        assert batches == expected_batches
        assert sum(message["role"] == "tool" for message in messages) == sum(
            len(ids) for ids in expected_batches
        )
    assert agent.messages == [*after_unknown, {"role": "assistant", "content": "Active answer"}]
    assert agent.metrics.tool_calls == 4
    assert capsys.readouterr().out.count("Context: removed 1 older turn\n") == 2


@pytest.mark.integration
@pytest.mark.parametrize(
    "failure_result",
    [
        pytest.param(
            (final_response("I cannot summarize this conversation."), fake_metrics()),
            id="unstructured-text",
        ),
        pytest.param(
            (
                final_response("## Requirements\n\n## Decisions and progress\n\n## Open work"),
                fake_metrics(),
            ),
            id="empty-outline",
        ),
        pytest.param(
            APIConnectionError(request=httpx.Request("POST", "https://example.test")),
            id="connection-error",
        ),
    ],
)
def test_failed_compaction_can_continue_with_a_recent_turn(
    failure_result: tuple[ChatCompletionMessage, LLMCallMetrics] | APIConnectionError,
) -> None:
    llm = FakeLLM(
        [
            (final_response("Old answer"), fake_metrics()),
            (final_response("Recent answer"), LLMCallMetrics(0.1, 950, 20)),
            failure_result,
            (final_response("Done"), fake_metrics()),
        ]
    )
    agent = Agent(llm, context_settings=ContextSettings(context_window=1200, output_reserve=200))
    agent.run("Old task")
    agent.run("Recent task")

    assert agent.run("Active task") == "Done"
    assert llm.calls[-1]["messages"] == [
        llm.calls[0]["messages"][0],
        {"role": "user", "content": "Recent task"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Active task"},
    ]


@pytest.mark.integration
def test_repeated_compaction_keeps_earlier_requirements_and_the_active_tool_batch(
    sample_project: Path, capsys
) -> None:
    critical = LLMCallMetrics(0.1, 950, 20)
    first_summary = (
        "## Requirements\nUse TOML.\n## Decisions and progress\nPlan ready."
        "\n## Open work\nChoose a timeout."
    )
    merged_summary = (
        "## Requirements\nUse TOML.\n## Decisions and progress\nTimeout is 30 seconds."
        "\n## Open work\nUpdate the configuration."
    )
    llm = FakeLLM(
        [
            (final_response("Plan ready"), critical),
            (final_response(first_summary), fake_metrics()),
            (final_response("Timeout is 30 seconds."), fake_metrics()),
            (read_calls("active_1", "active_2"), critical),
            (final_response(merged_summary), fake_metrics()),
            (final_response("Updated the configuration."), fake_metrics()),
        ]
    )
    agent = Agent(
        llm,
        on_event=CLIRenderer().render,
        context_settings=ContextSettings(context_window=1200, output_reserve=200),
    )
    agent.run("Plan a change to the TOML configuration.")
    agent.run("Choose a timeout.")

    assert agent.run("Update the configuration.") == "Updated the configuration."

    transcript = llm.calls[4]["messages"][-1]["content"]
    assert "Use TOML." in transcript and "Timeout is 30 seconds." in transcript
    assert "active_1" not in transcript
    system, active, assistant, first_result, second_result = llm.calls[5]["messages"]
    assert merged_summary in system["content"]
    assert active == {"role": "user", "content": "Update the configuration."}
    assert [call["id"] for call in assistant["tool_calls"]] == ["active_1", "active_2"]
    assert [
        (result["role"], result["tool_call_id"]) for result in (first_result, second_result)
    ] == [
        ("tool", "active_1"),
        ("tool", "active_2"),
    ]
    assert capsys.readouterr().out.count("Context: compacted earlier conversation\n") == 2


@pytest.mark.integration
def test_pending_compaction_survives_task_failure_and_is_consumed_on_success() -> None:
    first_summary = "## Requirements\nFirst draft.\n## Decisions and progress\nReady.\n## Open work"
    retry_summary = "## Requirements\nRetry draft.\n## Decisions and progress\nReady.\n## Open work"
    llm = FakeLLM(
        [
            (final_response("Old answer"), LLMCallMetrics(0.1, 950, 20)),
            (final_response(first_summary), fake_metrics()),
            (final_response("Incomplete"), LLMCallMetrics(0.1, 950, 200, finish_reason="length")),
            (final_response(retry_summary), fake_metrics()),
            (final_response("Retry answer"), LLMCallMetrics(0.1, 800, 20)),
            (final_response("Follow-up answer"), fake_metrics()),
            (final_response("Fresh answer"), fake_metrics()),
        ]
    )
    agent = Agent(llm, context_settings=ContextSettings(context_window=1200, output_reserve=200))
    agent.run("Old task")
    saved = agent.messages.copy()

    with pytest.raises(RuntimeError, match="Response incomplete"):
        agent.run("Failed task")
    assert agent.messages == saved

    agent.run("Retry task")
    agent.run("Follow-up task")
    assert first_summary in llm.calls[2]["messages"][0]["content"]
    assert llm.calls[3]["messages"] == llm.calls[1]["messages"]
    system = llm.calls[4]["messages"][0]
    assert retry_summary in system["content"]
    assert llm.calls[5]["messages"] == [
        system,
        {"role": "user", "content": "Retry task"},
        {"role": "assistant", "content": "Retry answer"},
        {"role": "user", "content": "Follow-up task"},
    ]

    agent.reset_conversation()
    agent.run("Fresh task")
    assert llm.calls[6]["messages"] == [saved[0], {"role": "user", "content": "Fresh task"}]
