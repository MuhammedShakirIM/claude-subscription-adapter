"""The Codex provider over HTTP, against a stand-in `codex app-server`: nothing real is started."""

import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

from claude_subscription_adapter.api import create_app
from claude_subscription_adapter.codex import CodexService
from claude_subscription_adapter.codex.home import CodexSettings
from claude_subscription_adapter.config import ServerConfig

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
PNG = "data:image/png;base64,AAAA"


def note(method, **params):
    return {"method": method, "params": {"threadId": "T", "turnId": "U", **params}}


def delta(text):
    return note("item/agentMessage/delta", itemId="m", delta=text)


def call(call_id, request_id=900):
    params = {"threadId": "T", "turnId": "U", "callId": call_id, "tool": "lookup", "arguments": {"q": "日本"}}
    return {"id": request_id, "method": "item/tool/call", "params": params}


def done(status="completed", error=None):
    return {
        "method": "turn/completed",
        "params": {"threadId": "T", "turn": {"id": "U", "status": status, "error": error}},
    }


class Server:
    """Plays one step after `turn/start`, then one after each answered tool call."""

    def __init__(self, *steps):
        self.steps, self.sent, self.out, self.killed = list(steps), [], asyncio.Queue(), False

    def play(self):
        for message in self.steps.pop(0) if self.steps else ():
            self.out.put_nowait(json.dumps(message).encode() + b"\n")

    async def write(self, data):
        message = json.loads(data)
        self.sent.append(message)
        method = message.get("method")
        if method is None:
            self.play()
        elif "id" in message:
            result = {"thread/start": {"thread": {"id": "T"}}, "turn/start": {"turn": {"id": "U"}}}.get(method, {})
            self.out.put_nowait(json.dumps({"id": message["id"], "result": result}).encode() + b"\n")
            if method == "turn/start":
                self.play()

    async def read_line(self):
        return await self.out.get()

    def kill(self):
        self.killed = True
        self.out.put_nowait(b"")

    async def wait(self):
        return 0

    def params(self, method):
        return next(m["params"] for m in self.sent if m.get("method") == method)


@pytest.fixture
def codex(tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text("{}")

    def build(*servers, **settings):
        waiting, seen = list(servers), []

        async def start(**kwargs):
            seen.append(kwargs)
            return waiting.pop(0)

        service = CodexService(
            starter=start,
            environment={"OPENAI_API_KEY": "sk-x", "CSA_API_KEY": "secret"},
            settings=CodexSettings(program="codex", auth_file=auth, root=tmp_path / "root", **settings),
        )
        service.started = seen
        return service, AsyncClient(
            transport=ASGITransport(app=create_app(ServerConfig(), codex=service)), base_url="http://test"
        )

    return build


async def ask(client, messages, **extra):
    return await client.post("/v1/chat/completions", json={"model": "codex", "messages": messages, **extra})


async def test_a_tool_call_leaves_the_turn_open_and_the_result_goes_on_in_it(codex):
    server = Server([delta("Looking. "), call("c1")], [delta("Found it"), done()])
    service, client = codex(server)
    messages = [{"role": "user", "content": "Find it"}]
    first = (await ask(client, messages, tools=TOOLS)).json()["choices"][0]
    assert first["finish_reason"] == "tool_calls"
    assert json.loads(first["message"]["tool_calls"][0]["function"]["arguments"]) == {"q": "日本"}
    assert not server.killed

    messages += [first["message"], {"role": "tool", "tool_call_id": "c1", "content": "42"}]
    second = (await ask(client, messages, tools=TOOLS)).json()["choices"][0]
    assert second["message"]["content"].strip() == "Found it"
    assert {
        "id": 900,
        "result": {"success": True, "contentItems": [{"type": "inputText", "text": "42"}]},
    } in server.sent
    assert len(service.started) == 1
    assert server.killed
    env = service.started[0]["env"]
    assert env["OPENAI_API_KEY"] == ""
    assert "CSA_API_KEY" not in env


async def test_a_lost_turn_starts_afresh_with_the_whole_conversation(codex):
    lost, fresh = Server([call("c1")]), Server([delta("Done"), done()])
    _, client = codex(lost, fresh, tool_wait_seconds=0.01)
    messages = [{"role": "user", "content": "Find it"}]
    first = (await ask(client, messages, tools=TOOLS)).json()["choices"][0]["message"]
    await asyncio.sleep(0.05)
    assert lost.killed
    messages += [first, {"role": "tool", "tool_call_id": "c1", "content": "42"}]
    assert (await ask(client, messages, tools=TOOLS)).json()["choices"][0]["message"]["content"] == "Done"
    text = fresh.params("turn/start")["input"][0]["text"]
    assert "Find it" in text
    assert "42" in text


async def test_streaming_reports_text_searches_and_usage(codex):
    search = {"type": "webSearch", "id": "w", "query": "python"}
    total = {"inputTokens": 10, "cachedInputTokens": 4, "outputTokens": 3}
    usage = note("thread/tokenUsage/updated", tokenUsage={"total": total, "last": total})
    _, client = codex(Server([note("item/completed", item=search), delta("Hi"), usage, done()]))
    body = (
        await ask(client, [{"role": "user", "content": "x"}], stream=True, stream_options={"include_usage": True})
    ).text
    chunks = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("content") or "" for d in deltas) == "Hi"
    assert any(d.get("provider_specific_fields", {}).get("web_search", {}).get("query") == "python" for d in deltas)
    assert chunks[-1]["usage"]["total_tokens"] == 13
    assert body.endswith("data: [DONE]\n\n")


async def test_a_session_key_goes_on_in_the_same_thread(codex):
    first, second = Server([delta("ok"), done()]), Server([delta("BANANA"), done()])
    _, client = codex(first, second)
    messages = [{"role": "user", "content": "Remember BANANA"}]
    await ask(client, messages, prompt_cache_key="k")
    messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Which word?"}]
    await ask(client, messages, prompt_cache_key="k")
    assert second.params("thread/resume")["threadId"] == "T"
    assert second.params("turn/start")["input"][0]["text"] == "Which word?"


async def test_images_reach_codex_and_web_links_are_refused(codex):
    server = Server([delta("Red"), done()])
    _, client = codex(server)

    def message(url):
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]

    assert (await ask(client, message(PNG))).status_code == 200
    assert {"type": "image", "url": PNG} in server.params("turn/start")["input"]
    assert (await ask(client, message("https://example.com/a.png"))).status_code == 400


@pytest.mark.parametrize(
    ("step", "status", "code"),
    [
        ([done("failed", {"message": "x", "codexErrorInfo": "usageLimitExceeded"})], 429, "usage_limit"),
        ([note("item/started", item={"type": "commandExecution", "id": "s"})], 502, "forbidden_ability"),
    ],
)
async def test_failures_end_the_program(codex, step, status, code):
    server = Server(step)
    _, client = codex(server)
    response = await ask(client, [{"role": "user", "content": "x"}])
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert server.killed


def test_model_names_choose_the_cli():
    config = ServerConfig(models={"fast": "codex/gpt-6-luna", "sonnet": "claude-sonnet-5-5"})
    assert config.route("fast") == ("codex", "gpt-6-luna")
    assert config.route("gpt-6-sol") == ("codex", "gpt-6-sol")
    assert config.route("codex") == ("codex", "gpt-6.1-sol")
    assert config.route("sonnet") == ("claude", "claude-sonnet-5-5")
