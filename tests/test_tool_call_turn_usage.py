"""An LLM request that ends in a tool call is metered like any other turn, whether or not the model also spoke."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.utils import collect_usage_rows
from bolna.llms.openai_llm import OpenAiLLM

TOOL_NAME = "transfer_call_support"
TOOL = {"type": "function", "function": {"name": TOOL_NAME, "parameters": {"properties": {}}}}
SPOKEN = "Sure, transferring you now."
USAGE = SimpleNamespace(
    prompt_tokens=1200,
    completion_tokens=18,
    completion_tokens_details=None,
    prompt_tokens_details=SimpleNamespace(cached_tokens=200),
)


def _chunk(content=None, tool_calls=None, finish_reason=None):
    return SimpleNamespace(
        id="c1",
        usage=None,
        service_tier=None,
        choices=[
            SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls), finish_reason=finish_reason)
        ],
    )


async def _stream(*chunks):
    for chunk in chunks:
        yield chunk


async def _async_value(value):
    return value


def _llm(spoken):
    llm = MagicMock()
    llm.model = "gpt-4.1-mini"
    llm.model_args = {}
    llm.trigger_function_call = True
    llm.api_params = {TOOL_NAME: {"url": None, "method": "POST"}}
    llm.language = "en"
    llm.run_id = "run-usage"
    llm.buffer_size = 400
    llm.llm_host = None
    llm.request_log_model = "gpt-4.1-mini"
    llm._parse_tools = MagicMock(return_value=[TOOL])
    llm._find_text_tool_call_start = MagicMock(return_value=-1)
    call = SimpleNamespace(index=0, id="call-1", function=SimpleNamespace(name=TOOL_NAME, arguments="{}"))
    usage_chunk = SimpleNamespace(id="c1", usage=USAGE, service_tier=None, choices=[])
    chunks = (
        ([_chunk(spoken)] if spoken else [])
        + [_chunk(tool_calls=[call]), _chunk(finish_reason="tool_calls")]
        + [usage_chunk]
    )
    llm.async_client.chat.completions.create = MagicMock(side_effect=lambda **_: _async_value(_stream(*chunks)))
    llm._first_chunk_timeout_s = None
    llm._open_stream_with_deadline = OpenAiLLM._open_stream_with_deadline.__get__(llm)
    return llm


def _task_manager(llm):
    tm = TaskManager.__new__(TaskManager)
    tm.task_id = 0
    tm.run_id = "run-usage"
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.stream = True
    tm.turn_based_conversation = False
    tm.language = "en"
    tm.llm_config = {"model": "gpt-4.1-mini"}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm._stamp_llm_latency_dict = MagicMock()
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm._TaskManager__process_stop_words = lambda data, meta_info: data
    tm._stage_assistant_history = MagicMock()
    tm.conversation_history = MagicMock()
    tm.llm_response_generated = False
    tm._usage_tasks = set()
    tm.on_turn_usage = AsyncMock()
    tm.on_overflow = AsyncMock()
    tm._TaskManager__execute_function_call = AsyncMock()
    tm._turn_audio_flushed = asyncio.Event()
    tm._turn_audio_flushed.set()
    tm.turn_audio_flush_claims = 0
    tm._turn_eos_forwarded = False
    tm.synthesizer_tasks = []

    async def _synthesize(packet):
        pass

    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        async for chunk in OpenAiLLM._generate_stream_chat(llm, messages, synthesize=synthesize, meta_info=meta_info):
            yield chunk

    tm._synthesize = _synthesize
    tm.tools = {"input": MagicMock(), "llm_agent": MagicMock(generate=generate)}
    return tm


async def _run_turn(spoken):
    tm = _task_manager(_llm(spoken))
    meta_info = {"llm_start_time": time.time(), "sequence_id": 3, "turn_id": 3, "_non_fatal_errors": []}
    with collect_usage_rows(tm.run_id) as rows:
        await TaskManager._TaskManager__do_llm_generation_impl(
            tm, [{"role": "user", "content": "connect me to support"}], meta_info, "synthesizer"
        )
        await asyncio.gather(*tm.synthesizer_tasks, *tm._usage_tasks)
    return tm, rows


@pytest.mark.parametrize("spoken", [None, SPOKEN], ids=["silent-tool-call", "spoken-tool-call"])
async def test_a_tool_call_turn_is_metered_once(spoken):
    tm, rows = await _run_turn(spoken)

    tm._TaskManager__execute_function_call.assert_awaited_once()
    tm.on_turn_usage.assert_awaited_once_with(1200, 18, 200)
    tm.on_overflow.assert_not_awaited()
    assert sum("1200" in row for row in rows) == 1
