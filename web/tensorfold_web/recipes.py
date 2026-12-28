
from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from threading import Event
from urllib.parse import urlsplit

import httpx

from . import bench, httpread

KINDS = {"chat": "Chat front ends", "agent": "Coding agents", "assistant": "Personal agents", "sdk": "Code"}
CHECK_LABELS = {
    "models": "The model is listed at /v1/models",
    "chat_stream": "A streamed chat reply (OpenAI chat completions)",
    "tool_call": "A tool call comes back as tool_calls",
    "anthropic": "A streamed reply through Anthropic Messages (/v1/messages)",
    "anthropic_tools": "A tool call through Anthropic Messages (tool_use)",
    "responses": "A reply through the Responses API (/v1/responses)",
    "context": "The served window holds the tool's prompts",
}
WEATHER_TOOL = {"name": "get_weather", "description": "Current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


@dataclass
class Ctx:
    """What a recipe is written for: the address as the tool sees it, the key, the model."""

    base: str                       # without /v1
    key: str                        # "local" when the engine needs none
    model: str
    docker_base: str = ""           # the same engine as a container on this machine reaches it
    window: int | None = None       # the context window the engine serves now, when it says
    away: bool = False              # written for a tool on another computer, through TensorFold Web's address


@dataclass
class Recipe:
    id: str
    name: str
    kind: str
    protocol: str                   # "openai", "anthropic" or "responses"
    note: str
    checks: tuple[str, ...]
    checked: dict | None = None     # {"date", "machine", "how"} once checked with the real tool, or {"not": why}
    extra: dict = field(default_factory=dict)

    def snippet(self, c: Ctx) -> str:
        return SNIPPETS[self.id](c)

    def to_dict(self, c: Ctx) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "protocol": self.protocol, "note": self.note,
                "snippet": self.snippet(c), "checks": [{"id": k, "label": CHECK_LABELS[k]} for k in self.checks],
                "checked": self.checked, "min_context": self.extra.get("min_context"),
                "form": FORMS.get(self.id, ""), "where_note": (AWAY_NOTES if c.away else HERE_NOTES).get(self.id),
                **({"compose": True} if self.id == "open-webui" and not c.away else {})}


def _sh(value: str) -> str:
    """A value pasted into a shell, quoted: a model's name comes from the engine, which may not be TensorFold Web's."""

    return shlex.quote(value)


def _yaml(value: str) -> str:
    """A YAML scalar: plain when it reads the same, quoted otherwise."""

    plain = re.fullmatch(r"[A-Za-z][A-Za-z0-9._/:@ ()+-]*", value)
    reserved = value.lower() in {"true", "false", "null", "yes", "no", "on", "off", "y", "n"}
    return value if plain and not reserved and ": " not in value \
        and not value.endswith((" ", ":")) else json.dumps(value)


def _port(base: str) -> str:
    """The engine's port and plain path for comments that name them: rebuilt from the parsed address, never pasted."""

    parts = urlsplit(base)
    path = parts.path.rstrip("/") if re.fullmatch(r"[A-Za-z0-9._~/-]*", parts.path) else ""
    return f"{parts.port or (443 if parts.scheme == 'https' else 80)}{path}"


def _env(value: str) -> str:
    """A single-line .env or UI scalar: plain for safe tokens, JSON-quoted otherwise."""

    return value if re.fullmatch(r"[A-Za-z0-9._/:@+-]+", value) else json.dumps(value)


def _key_line(c: Ctx, line: str) -> str:
    return line if c.key != "local" else ""


SNIPPETS = {
    "open-webui": lambda c: (
        "# Open WebUI in a container on that computer, using this AI through TensorFold Web\n"
        "docker run -d --name tensorfold-open-webui -p 3000:8080 \\\n"
        f"  -e {_sh('OPENAI_API_BASE_URL=' + c.base + '/v1')} -e {_sh('OPENAI_API_KEY=' + c.key)} \\\n"
        "  -e ENABLE_OLLAMA_API=false -v tensorfold-open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main\n"
        "# then http://localhost:3000 on that computer") if c.away else (
        "# Open WebUI in a container on this machine, using the engine (compose file: Download below)\n"
        f"docker run -d --name tensorfold-open-webui --network host -e PORT=3000 \\\n"
        f"  -e {_sh('OPENAI_API_BASE_URL=' + c.base + '/v1')} -e {_sh('OPENAI_API_KEY=' + c.key)} \\\n"
        "  -e ENABLE_OLLAMA_API=false -v tensorfold-open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main\n"
        "# then http://localhost:3000; on a Mac, use -p 3000:8080 and http://host.docker.internal:"
        f"{_port(c.base)}/v1 instead of --network host"),
    "librechat": lambda c: (
        "# librechat.yaml, in the custom endpoints\nendpoints:\n  custom:\n    - name: \"TensorFold\"\n"
        f"      apiKey: {json.dumps(c.key)}\n      baseURL: {json.dumps((c.docker_base or c.base) + '/v1')}\n"
        f"      models:\n        default: [{json.dumps(c.model)}]\n        fetch: true\n"
        "      titleConvo: true\n      titleModel: \"current_model\"\n      modelDisplayLabel: \"TensorFold\""),
    "anythingllm": lambda c: (
        "# AnythingLLM: Settings > LLM Preference > Generic OpenAI, or in its .env\nLLM_PROVIDER=generic-openai\n"
        f"GENERIC_OPEN_AI_BASE_PATH={_env((c.docker_base or c.base) + '/v1')}\n"
        f"GENERIC_OPEN_AI_MODEL_PREF={_env(c.model)}\n"
        f"GENERIC_OPEN_AI_API_KEY={_env(c.key)}\nGENERIC_OPEN_AI_MODEL_TOKEN_LIMIT={c.window or 16384}\n"
        "GENERIC_OPEN_AI_MAX_TOKENS=4096\n"
        "DISABLE_TELEMETRY=true\n# then set the workspace's chat mode to Chat: new workspaces start in agent mode"),
    "jan": lambda c: (
        "Jan: Settings > Model Providers > Add provider (OpenAI-compatible)\n"
        f"Base URL   {_env(c.base + '/v1')}\nAPI key    {_env(c.key)}\nModel      {_env(c.model)}  (or Refresh to list it)"),
    "claude-code": lambda c: (
        f"export ANTHROPIC_BASE_URL={_sh(c.base)}\nexport ANTHROPIC_AUTH_TOKEN={_sh(c.key)}\n"
        f"export ANTHROPIC_MODEL={_sh(c.model)}\n"
        "export ANTHROPIC_SMALL_FAST_MODEL=$ANTHROPIC_MODEL\nexport CLAUDE_CODE_ATTRIBUTION_HEADER=0\n"
        "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192   # its default asks 32k reply tokens on top of a 16k-token prompt\n"
        f"export CLAUDE_CODE_MAX_CONTEXT_TOKENS={c.window or 65536}  # the engine's window, for a model Claude Code "
        "does not know\n"
        "claude"),
    "opencode": lambda c: json.dumps(
        {"$schema": "https://opencode.ai/config.json",
         "provider": {"tensorfold": {"npm": "@ai-sdk/openai-compatible", "name": "TensorFold",
                                     "options": {"baseURL": f"{c.base}/v1", **({"apiKey": c.key} if c.key != "local" else {})},
                                     "models": {c.model: {"name": f"{c.model} (local)"}}}},
         "model": f"tensorfold/{c.model}"}, indent=2),
    "codex": lambda c: (
        f"# ~/.codex/config.toml\nmodel = {json.dumps(c.model)}\nmodel_provider = \"tensorfold\"\n\n"
        f"[model_providers.tensorfold]\nname = \"TensorFold\"\nbase_url = {json.dumps(c.base + '/v1')}\n"
        "wire_api = \"responses\"" + ("\nenv_key = \"TENSORFOLD_API_KEY\"   # export TENSORFOLD_API_KEY first: Connect shows "
                                       "its value (it is not written in this file)" if c.key != "local" else "")),
    "cline": lambda c: (
        "Cline (VS Code): Settings > API Provider: OpenAI Compatible\n"
        f"Base URL         {_env(c.base + '/v1')}\nAPI Key          {_env(c.key)}\nModel ID         {_env(c.model)}\n"
        f"Context Window   {c.window or 65536}   (Model Configuration)"),
    "pi": lambda c: json.dumps(
        {"$schema": "https://pi.dev/schemas/models.schema.json",
         "providers": {"tensorfold": {"baseUrl": f"{c.base}/v1", "api": "openai-completions", "apiKey": c.key,
                                      "models": [{"id": c.model, "name": f"{c.model} (TensorFold)",
                                                  "contextWindow": c.window or 65536, "maxTokens": 8192}]}}},
        indent=2),
    "omp": lambda c: (
        "# ~/.omp/agent/models.yml\nproviders:\n  tensorfold:\n"
        f"    baseUrl: {_yaml(c.base + '/v1')}\n    api: openai-completions\n    apiKey: {_yaml(c.key)}\n    models:\n"
        f"      - id: {_yaml(c.model)}\n        name: {_yaml(c.model + ' (TensorFold)')}\n"
        f"        contextWindow: {c.window or 65536}\n        maxTokens: 8192\n\n"
        f"# ~/.omp/agent/config.yml\nmodelRoles:\n  default: {_yaml('tensorfold/' + c.model)}"),
    "openfox": lambda c: json.dumps(
        {"providers": [{"id": "tensorfold", "name": "TensorFold", "url": f"{c.base}/v1", "backend": "vllm",
                        "apiKey": c.key, "isLocal": not c.away,
                        "models": [{"id": c.model, "contextWindow": c.window or 65536}], "isActive": True}],
         "defaultModelSelection": f"tensorfold/{c.model}"}, indent=2),
    "cursor": lambda c: (
        "# Cursor cannot use this AI, here or from another computer.\n"
        "# Cursor sends every request from its own servers (Cursor's cloud), even with\n"
        "# Override OpenAI Base URL: they cannot reach an AI on a private network.\n"
        "# It would take a public HTTPS address for this machine, which opens the AI to the internet.\n"
        "# For the same work in an editor, take Cline (VS Code), or a coding agent in the terminal."),
    "openclaw": lambda c: (
        "// ~/.openclaw/openclaw.json (JSON5), merged with what is there\n{\n"
        f"  agents: {{ defaults: {{ model: {{ primary: {json.dumps('tensorfold/' + c.model)} }} }} }},\n"
        "  models: {\n    providers: {\n      tensorfold: {\n"
        f"        baseUrl: {json.dumps(c.base + '/v1')},\n        apiKey: {json.dumps(c.key)},\n"
        "        api: \"openai-completions\",\n"
        f"        models: [{{ id: {json.dumps(c.model)}, name: {json.dumps(c.model + ' (TensorFold)')}, "
        f"contextWindow: {c.window or 65536}, maxTokens: 8192 }}]\n"
        "      }\n    }\n  }\n}\n// then: openclaw agent --local -m \"Hello\", or its gateway as usual"),
    "hermes": lambda c: (
        "# ~/.hermes/config.yaml\nmodel:\n"
        f"  default: {_yaml(c.model)}\n  provider: custom\n  base_url: {_yaml(c.base + '/v1')}\n"
        f"  api_key: {'' if c.key == 'local' else _yaml(c.key)}\n  context_length: {c.window or 65536}\n"
        "# then: hermes   (or hermes -z \"a one-shot task\")"),
    "python": lambda c: (
        "from openai import OpenAI\n"
        f"client = OpenAI(base_url={json.dumps(c.base + '/v1')}, api_key={json.dumps(c.key)})\n"
        f"r = client.chat.completions.create(model={json.dumps(c.model)},\n"
        "    messages=[{\"role\": \"user\", \"content\": \"Hello\"}])\nprint(r.choices[0].message.content)"),
}

# what kind of thing each tool is, said on its card: where it runs decides the address it is given
FORMS = {"open-webui": "web app in a container", "librechat": "web app in containers",
         "anythingllm": "desktop app or container", "jan": "desktop app", "cline": "VS Code extension",
         "pi": "command line", "omp": "command line", "openfox": "web app", "cursor": "editor",
         "openclaw": "command line and gateway", "hermes": "command line and gateway",
         "claude-code": "command line", "opencode": "command line", "codex": "command line", "python": "library"}
# Containers use the local host address; other devices use Web's relay address and its token.
HERE_NOTES = {
    "librechat": "Local containers need host.docker.internal, network access enabled below and the engine key.",
    "anythingllm": "Use host.docker.internal for local containers or this computer's address for the desktop app.",
}
AWAY_NOTES = {
    "librechat": "Its containers on that computer reach TensorFold Web's address directly.",
    "anythingllm": "The desktop app or a container on that computer, with the same lines.",
}

RECIPES = [
    Recipe("open-webui", "Open WebUI", "chat", "openai",
           "Connect this container chat app through its OpenAI provider.",
           ("models", "chat_stream"),
           checked={"date": "2026-10-10", "machine": "DGX Spark node 1 (GX10)",
                    "how": "the compose file from this page, an account, the model listed and a chat answered through "
                           "Open WebUI's API"}),
    Recipe("librechat", "LibreChat", "chat", "openai",
           "Configure a custom endpoint in librechat.yaml.", ("models", "chat_stream"),
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "LibreChat 0.8.7 and MongoDB in throwaway containers on the host network, this endpoint "
                           "block as is: TensorFold and the model listed, a reply streamed with its thinking folded, "
                           "the title written; removed afterwards (the owner's LibreChat on node 1 untouched)"}),
    Recipe("anythingllm", "AnythingLLM", "chat", "openai",
           "Use Generic OpenAI with workspace mode Chat; turn thinking off in Settings to hide it.",
           ("models", "chat_stream"),
           checked={"date": "2026-10-10", "machine": "DGX Spark node 1 (GX10)",
                    "how": "AnythingLLM in a container (host network), a workspace in chat mode, a reply streamed from "
                           "Nemotron"}),
    Recipe("jan", "Jan", "chat", "openai",
           "Use an OpenAI provider; match system prompts and thinking for replies comparable to Web Chat.",
           ("models", "chat_stream"),
           checked={"date": "2026-10-12", "machine": "Windows PC through node 2's TensorFold Web (GX10), TensorFold 1.0.7",
                    "how": "Jan on Windows with the relay's address and key: the model listed and replies streamed; "
                           "its requests captured and replayed, the same reply token for token as the same request "
                           "sent from here"}),
    Recipe("claude-code", "Claude Code", "agent", "anthropic",
           "Use the Anthropic endpoint with a 32K+ window; the snippet disables attribution headers for prompt reuse.",
           ("context", "anthropic", "anthropic_tools"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "claude -p (Claude Code 2.1.296), Nemotron with a 65,536-token window: it wrote the file "
                           "asked, 6 s; with the default 16,384 the engine refuses its prompt. Claude Code now warns "
                           "about a model it does not know: CLAUDE_CODE_MAX_CONTEXT_TOKENS gives it the window"}),
    Recipe("opencode", "OpenCode", "agent", "openai", "Add this provider to opencode.json and use a 32K+ window.",
           ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "opencode run 1.19.0 with this provider block, Nemotron with a 65,536-token window: it "
                           "wrote the file asked through its write tool, 15 s (also on the Mac mini M6, 10 Oct)"}),
    Recipe("codex", "Codex CLI", "agent", "responses",
           "Use the Responses endpoint with TensorFold 1.0.9+ and a 32K+ window.",
           ("context", "responses"), extra={"min_context": 32768, "codex_shape": True},
           checked={"not": "Codex itself not run here; its own request (stateless, include "
                           "reasoning.encrypted_content) is answered by TensorFold 1.0.9 on node 2 (13 Oct), where "
                           "1.0.2 to 1.0.7 refused it with a 400"}),
    Recipe("pi", "Pi", "agent", "openai",
           "Add this provider to ~/.pi/agent/models.json and select it with pi --model tensorfold/<the model>.", ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "pi 1.1.0 -p with this provider, Nemotron with a 65,536-token window: it wrote the file "
                           "asked, 3 s"}),
    Recipe("omp", "OMP (Oh My Pi)", "agent", "openai",
           "Configure this provider and default model role for OMP on Bun with a 32K+ window.",
           ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "omp 18.10.3 -p with this provider, Nemotron with a 65,536-token window: it wrote the "
                           "file asked, 5 s"}),
    Recipe("openfox", "OpenFox", "agent", "openai",
           "Set this provider as the default model; switch from Planner mode to allow edits.", ("models", "chat_stream", "tool_call", "context"),
           extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "OpenFox 2.0.161 with this config: a session planned the task asked (7.6k tokens of its "
                           "prompt, 97 tokens a second)"}),
    Recipe("cline", "Cline", "agent", "openai",
           "Choose OpenAI Compatible in Cline with a 32K+ window.",
           ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"not": "an editor extension (VS Code); no editor session on these machines"}),
    Recipe("cursor", "Cursor", "agent", "openai",
           "Cursor cannot reach a private engine because its requests originate on its own servers.", (),
           checked={"not": "Cursor's requests leave from its own servers, which cannot reach this machine"}),
    Recipe("openclaw", "OpenClaw", "assistant", "openai",
           "Set this provider as the primary model in ~/.openclaw/openclaw.json with a 32K+ window.",
           ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "openclaw 2026.10.2, agent --local with this provider, Nemotron with a 65,536-token "
                           "window: it wrote the file asked, 25 s"}),
    Recipe("hermes", "Hermes Agent", "assistant", "openai",
           "Set this custom endpoint in ~/.hermes/config.yaml with a 32K+ window.",
           ("models", "chat_stream", "tool_call", "context"), extra={"min_context": 32768},
           checked={"date": "2026-10-12", "machine": "DGX Spark node 2 (GX10), TensorFold 1.0.7",
                    "how": "hermes -z with this endpoint, Nemotron with a 65,536-token window: it wrote the file "
                           "asked and ran it to check, 17 s"}),
    Recipe("python", "Python", "sdk", "openai", "Point the official OpenAI Python client at this endpoint.", ("models", "chat_stream")),
]


def compose(c: Ctx) -> str:

    return (
        "# Open WebUI for the TensorFold engine on this machine (Linux; on a Mac see the note at the end).\n"
        "# Its own names, so it never starts on another Open WebUI's data (which it would migrate).\n"
        "name: tensorfold-open-webui\n"
        "services:\n  open-webui:\n    image: ghcr.io/open-webui/open-webui:main\n"
        "    container_name: tensorfold-open-webui\n"
        "    network_mode: host\n    restart: unless-stopped\n    environment:\n      PORT: \"3000\"\n"
        f"      OPENAI_API_BASE_URL: {json.dumps(c.base + '/v1')}\n"
        # the key stays out of a file that may be shared: compose reads it from the shell that starts it
        + ("      OPENAI_API_KEY: \"${TENSORFOLD_API_KEY:?export TENSORFOLD_API_KEY first: Connect shows it}\"\n"
           if c.key != "local" else "      OPENAI_API_KEY: \"local\"\n") +
        "      ENABLE_OLLAMA_API: \"false\"\n      WEBUI_AUTH: \"true\"\n    volumes:\n      - data:/app/backend/data\n"
        "volumes:\n  data:\n    name: tensorfold-open-webui\n\n"
        + ("# export TENSORFOLD_API_KEY=<the key Connect shows>, then docker compose up -d; then http://localhost:3000\n"
           "# (the first account made is the admin).\n" if c.key != "local" else
           "# docker compose up -d, then http://localhost:3000 (the first account made is the admin).\n") +
        "# On a Mac (Docker Desktop has no host networking): drop network_mode, add ports: [\"3000:8080\"], drop PORT,\n"
        f"# and use http://host.docker.internal:{_port(c.base)}/v1 as OPENAI_API_BASE_URL.\n")


# -- the checks: the calls a tool makes ------------------------------------------------------------------------------

def _headers(key: str, anthropic: bool = False) -> dict:
    if anthropic:
        return {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    return {"Authorization": f"Bearer {key}"} if key and key != "local" else {}


def _stream_text(r: httpx.Response) -> tuple[str, list[str]]:
    """The text and the event types of an SSE stream, OpenAI's or Anthropic's."""

    text, kinds = "", []
    for line in r.iter_lines():
        if line.startswith("event:"):
            kinds.append(line[6:].strip())
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            msg = json.loads(data)
        except ValueError:
            continue
        if not isinstance(msg, dict):                   # a keep-alive number or list is no event of the reply
            continue
        for ch in msg.get("choices") or []:
            d = ch.get("delta") or {}
            text += (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
        if msg.get("type") == "content_block_delta":
            d = msg.get("delta") or {}
            text += d.get("text") or d.get("thinking") or ""
    return text, kinds


def _weather_call(check: str, name: object, arguments: object, t0: float) -> dict:
    """OpenAI sends a JSON string, while Anthropic sends the input object directly."""

    if name != WEATHER_TOOL["name"]:
        return _out(check, False, f"expected get_weather, got {name}"[:160], t0)
    payload = arguments
    if check == "tool_call":
        if not isinstance(arguments, str):
            return _out(check, False, "get_weather arguments must be a JSON string", t0)
        try:
            payload = json.loads(arguments)
        except (ValueError, RecursionError):
            return _out(check, False, "could not parse get_weather arguments as JSON", t0)
    if not isinstance(payload, dict) or not isinstance(payload.get("city"), str):
        return _out(check, False, "get_weather requires an object with a city string", t0)
    detail = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return _out(check, True, f"get_weather({detail})"[:160], t0)


def run_check(check: str, c: Ctx, client: httpx.Client, extra: dict | None = None) -> dict:
    """One check, as the tool would make it; passed or failed, with the reason in words."""

    t0 = time.perf_counter()
    base = c.base.rstrip("/")
    try:
        if check == "models":
            r = client.get(base + "/v1/models", headers=_headers(c.key))
            if r.status_code == 401:
                return _out(check, False, "the engine wants a key this recipe does not give", t0)
            r.raise_for_status()
            ids = [m["id"] for m in _rows(r.json()) if isinstance(m.get("id"), str)]
            ok = c.model in ids
            return _out(check, ok, f"lists {', '.join(ids) or 'nothing'}" if not ok else f"{c.model} is listed", t0)
        if check == "context":
            need = int((extra or {}).get("min_context", 16384))
            r = client.get(base + "/v1/models", headers=_headers(c.key))
            r.raise_for_status()
            window = _window(client, base, c, r.json())
            if not window:
                return _out(check, True, "the engine does not say its window; not checked", t0, skipped=True)
            ok = int(window) >= need
            return _out(check, ok, f"{int(window):,} tokens served" + ("" if ok else f"; this tool needs {need:,} or more: "
                        "set Longest conversation in Settings"), t0)
        if check == "chat_stream":
            body = {"model": c.model, "stream": True, "max_tokens": 256,
                    "messages": [{"role": "user", "content": "Reply with the word ready."}]}
            reply = bench.stream_once(client, base + "/v1/chat/completions", _headers(c.key), body, Event())
            if reply.error:
                return _out(check, False, reply.error[:200], t0)
            text = reply.text + reply.reasoning
            return _out(check, bool(text.strip()), f"{len(text)} characters streamed" if text else "an empty reply", t0)
        if check == "tool_call":
            body = {"model": c.model, "max_tokens": 1024, "tool_choice": "auto",
                    "tools": [{"type": "function", "function": WEATHER_TOOL}],
                    "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]}
            r = client.post(base + "/v1/chat/completions", json=body, headers=_headers(c.key))
            if r.status_code != 200:
                return _out(check, False, f"{r.status_code}: {r.text[:160]}", t0)
            msg = (r.json().get("choices") or [{}])[0].get("message") or {}
            calls = msg.get("tool_calls") or []
            if not calls:
                return _out(check, False, "the reply named no tool: " + (msg.get("content") or "")[:120], t0)
            fn = calls[0].get("function") or {}
            return _weather_call(check, fn.get("name"), fn.get("arguments"), t0)
        if check == "anthropic":
            body = {"model": c.model, "max_tokens": 256, "stream": True,
                    "messages": [{"role": "user", "content": "Reply with the word ready."}]}
            with client.stream("POST", base + "/v1/messages", json=body, headers=_headers(c.key, anthropic=True)) as r:
                if r.status_code != 200:                 # at most 4 KB and 10 s of it: an error that trickles ends here
                    return _out(check, False, f"{r.status_code}: {httpread.error_text(r)[:160]}", t0)
                text, kinds = _stream_text(r)
            ok = "message_start" in kinds and "message_stop" in kinds and bool(text.strip())
            return _out(check, ok, f"{len(text)} characters, events {', '.join(dict.fromkeys(kinds))}"[:200], t0)
        if check == "anthropic_tools":
            body = {"model": c.model, "max_tokens": 1024,
                    "tools": [{"name": WEATHER_TOOL["name"], "description": WEATHER_TOOL["description"],
                               "input_schema": WEATHER_TOOL["parameters"]}],
                    "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]}
            r = client.post(base + "/v1/messages", json=body, headers=_headers(c.key, anthropic=True))
            if r.status_code != 200:
                return _out(check, False, f"{r.status_code}: {r.text[:160]}", t0)
            uses = [b for b in r.json().get("content", []) if b.get("type") == "tool_use"]
            if not uses:
                return _out(check, False, "no tool_use block in the reply", t0)
            return _weather_call(check, uses[0].get("name"), uses[0].get("input"), t0)
        if check == "responses":
            body = {"model": c.model, "input": "Reply with the word ready.", "max_output_tokens": 256,
                    # as Codex asks (0.162): stateless, with the reasoning carried back encrypted
                    **({"store": False, "include": ["reasoning.encrypted_content"]}
                       if (extra or {}).get("codex_shape") else {})}
            r = client.post(base + "/v1/responses", json=body, headers=_headers(c.key))
            if r.status_code != 200:
                return _out(check, False, f"{r.status_code}: {r.text[:160]}", t0)
            d = r.json()
            # A failed or interrupted response can still contain partial output.
            status = d.get("status")
            if status != "completed":
                error, incomplete = d.get("error"), d.get("incomplete_details")
                reason = None
                if status == "failed" and isinstance(error, dict):
                    reason = error.get("code")
                elif status == "incomplete" and isinstance(incomplete, dict):
                    reason = incomplete.get("reason")
                detail = f"response {status}" if status else "missing status in response"
                return _out(check, False, (f"{detail} ({reason})" if reason else detail)[:200], t0)
            text = d.get("output_text") or "".join(
                p.get("text", "") for o in d.get("output", []) for p in (o.get("content") or []) if isinstance(p, dict))
            if not text.strip():
                return _out(check, False, "no output text", t0)
            return _out(check, True, f"{len(text)} characters", t0)
    except httpx.HTTPError as exc:
        return _out(check, False, f"nothing answers: {exc}"[:200], t0)
    except ValueError as exc:
        return _out(check, False, f"not the expected JSON: {exc}"[:200], t0)
    except (AttributeError, KeyError, IndexError, TypeError) as exc:     # a list or text where an object belongs
        return _out(check, False, f"not the expected JSON: {type(exc).__name__}: {exc}"[:200], t0)
    return _out(check, False, "unknown check", t0)


def _out(check: str, ok: bool, detail: str, t0: float, *, skipped: bool = False) -> dict:

    return {"id": check, "label": CHECK_LABELS.get(check, check), "ok": bool(ok), "skipped": skipped, "detail": detail,
            "seconds": round(time.perf_counter() - t0, 2)}


def _rows(models: object) -> list[dict]:
    """The model rows of a /v1/models reply: none for `"data": null`, as an engine serving no model may answer."""

    rows = models.get("data") if isinstance(models, dict) else None
    return [m for m in rows if isinstance(m, dict)] if isinstance(rows, list) else []


def _window(client: httpx.Client, base: str, c: Ctx, models: dict) -> int | None:
    """The window the engine serves ``c.model`` with: its /v1/models row, else what /tokenize says."""

    row = next((m for m in _rows(models) if m.get("id") == c.model), {})
    window = row.get("context_length") or row.get("max_model_len")
    if not window:
        t = client.post(base + "/tokenize", json={"model": c.model, "prompt": ""}, headers=_headers(c.key))
        body = t.json() if t.status_code == 200 else {}
        if not isinstance(body, dict):
            raise ValueError("tokenize response must be an object")
        window = body.get("max_model_len")
    if window is None:
        return None
    try:
        value = int(window)
        if isinstance(window, bool) or value <= 0 or isinstance(window, float) and window != value:
            raise ValueError("invalid window")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("served window must be a positive integer") from exc
    return value


def served_window(c: Ctx) -> int | None:
    """The engine's window now, for the recipes and the page; None when it does not say or cannot be reached."""

    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            r = client.get(c.base + "/v1/models", headers=_headers(c.key))
            r.raise_for_status()
            return _window(client, c.base, c, r.json())
    except (httpx.HTTPError, ValueError):
        return None


def test(recipe: Recipe, c: Ctx) -> dict:
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(120.0, connect=5.0)) as client:
        results = [run_check(k, c, client, recipe.extra) for k in recipe.checks]
    return {"recipe": recipe.id, "ok": all(r["ok"] for r in results), "checks": results, "at": time.time()}
