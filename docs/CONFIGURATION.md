# Nakama-kun Configuration Manual

Nakama-kun manages settings using `pydantic-settings`. Config values are resolved from the environment, `.env` files, JSON configs, or YAML files.

---

## 1. Environment Variables and Settings Classes

### A. AI Integration Configuration (`AISettings`)
Declared in [config.py](../src/nakama_kun/ai/config.py):
- **`LLM_PROVIDER`** (string, default: `openrouter`): `openrouter`, `openai`, `anthropic`, `gemini`, `ollama`, `vllm`, `lmstudio`, `agentledger` or `agentledger-anthropic`.
- **`LLM_MODEL`** (string): Model identifier. Defaults to `openai/gpt-5` for `openrouter` only; required for every other provider.
- **`LLM_BASE_URL`** (string, optional): Endpoint override. Required for `agentledger` and `agentledger-anthropic`. For `agentledger-anthropic` give the root without `/v1`: the SDK appends `/v1/messages`.
- **`LLM_API_KEY`** (SecretStr): Key for the LLM provider. Not needed for `ollama`, `vllm`, `lmstudio`, `agentledger` or `agentledger-anthropic`. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are never used.
- **`LLM_TIMEOUT_S`** (float, default: `60`): Seconds the provider may stay silent before a request fails. The client then tries it twice more. Raise it for a local model on a CPU, which can need minutes before its first token.
- **`LLM_SUPPORTS_TOOLS`** (boolean, optional): Whether the model can call tools. Overrides the built-in table, mainly for local models.
- **`AGENTLEDGER_CREDENTIAL`** (SecretStr): Sent as the `x-agentledger-credential` header, only by providers `agentledger` and `agentledger-anthropic`. The same two label each request of a task with `x-agentledger-session` (a random task id) and `x-agentledger-user` (a keyed hash of who started it), see [SECURITY.md](SECURITY.md#gateway-labels).
- **`NAKAMA_USER_LABEL_KEY`** (SecretStr, optional): Key of the hash in `x-agentledger-user`. Set a long random value once and keep it, so that a user keeps the same label when the credential changes. Without it the hash is keyed with `AGENTLEDGER_CREDENTIAL`. Required with a [credential issuer](#g-task-credentials-from-an-issuer-credentialissuersettings).
- **`HF_TOKEN`** (string, optional): Hugging Face token for downloading local models.

`anthropic` and `agentledger-anthropic` use the Anthropic Messages API; every other provider uses the OpenAI chat completions API. `gemini` goes through [Google's OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai). There is deliberately no native Gemini backend, because it would bypass the AgentLedger gateway.

A request with tools is refused with `CapabilityError`, before anything is sent, only for a model known to have no tool calling (for example `gemma3` or `llama2` on `ollama`, or `o1-mini`). Unlisted models are assumed to support tools.

The LLM settings cover the chat model only. Voice transcription and remote embeddings each need their own key (`VOICE_OPENAI_API_KEY`, `RAG_EMBEDDING_API_KEY`).

#### Upgrading from the OpenRouter-only settings

The old names are no longer read. Rename them in your environment and `.env`:

| Old | New |
| --- | --- |
| `OPENROUTER_API_KEY` | `LLM_API_KEY` |
| `OPENROUTER_MODEL` | `LLM_MODEL` |
| `OPENROUTER_BASE_URL` | `LLM_BASE_URL` |
| `OPENROUTER_API_KEY` or `OPENAI_API_KEY`, borrowed for Whisper | `VOICE_OPENAI_API_KEY` |
| `OPENROUTER_API_KEY`, borrowed for embeddings | `RAG_EMBEDDING_API_KEY` |
| `OPENROUTER_BASE_URL`, borrowed for `openrouter` embeddings | `RAG_EMBEDDING_BASE_URL` |

### B. RAG System Configuration (`RAGSettings`)
Declared in [rag.py](../src/nakama_kun/config/rag.py):
- **`RAG_ENABLED`** (boolean, default: `True`): Toggles RAG indexing and search.
- **`RAG_DB_PATH`** (string, default: `.rag`): Directory of persistent vector store data.
- **`RAG_EMBEDDING_PROVIDER`** (string, default: `local`): `local` (BGE-M3 or ONNX fallback), `openai` or `openrouter`.
- **`RAG_EMBEDDING_MODEL`** (string, default: `text-embedding-3-small`): OpenAI embedding path.
- **`RAG_EMBEDDING_API_KEY`** (string): Required for `openai` or `openrouter` embeddings. No other key is used; without it a warning is logged and the local BGE-M3 provider is used.
- **`RAG_EMBEDDING_BASE_URL`** (string, optional): Embedding endpoint. Defaults to `https://api.openai.com/v1` for `openai` and `https://openrouter.ai/api/v1` for `openrouter`. The LLM settings are never read.
- **`RAG_CHUNK_SIZE_LINES`** / **`RAG_CHUNK_OVERLAP_LINES`**: Legacy metrics (replaced by character bounds 800-1200 / 100-200 overlap).

### C. Experience Memory Configuration (`MemorySettings`)
Declared in [memory.py](../src/nakama_kun/config/memory.py):
- **`MEMORY_ENABLED`** (boolean, default: `True`): Toggles local experience collection.
- **`MEMORY_DB_PATH`** (string, default: `nakama_memory.db`): Path to the SQLite experience database.
- **`MEMORY_VECTOR_DB_PATH`** (string, default: `.nakama_memory_vectors`): Path to semantic memory vectors database.

### D. Model Context Protocol (MCP) Configuration (`MCPSettings`)
Declared in [mcp.py](../src/nakama_kun/config/mcp.py):
- **`MCP_CONFIG_PATH`** (string, default: `mcp_config.json`): Persistent server definition file.
- **`MCP_SERVERS_JSON`** (string, optional): Stringified JSON specifying baseline servers.
- **`MCP_CALL_TIMEOUT_S`** (float > 0, default: `120`): Longest an MCP request (tool call or `list_tools`) may wait for its server, with or without a task budget. On expiry the call is cancelled and the tool returns an error; the session stays open. Under a task budget the effective bound is `min(MCP_CALL_TIMEOUT_S, remaining budget)`.

In `mcp_config.json`, `MCP_SERVERS_JSON` and `mcp.yaml` a server has either `command` (stdio) or `url` (Streamable HTTP), with optional fixed `headers`. `"gateway": true` sends the AgentLedger credential and task labels instead, and is accepted only for a `url` with the origin of `NAKAMA_TOOLS_URL`. Redirects are not followed.

#### Remote core tools (agent)
Declared in [tools.py](../src/nakama_kun/config/tools.py). Both are read from the process environment only, never from a `.env` file. The security side is in [SECURITY.md](SECURITY.md#remote-core-tools).
- **`NAKAMA_TOOLS_URL`** (string, optional): The gateway's MCP route to the tool server, for example `http://server:4000/proxy/mcp/nakama_tools/mcp`. When set, `read_file`, `write_file`, `list_files`, `search_files` and `run_command` run on that server and never in this process, `search_vector_store` is not offered, and MCP servers without `"gateway": true` are off. Needs `AGENTLEDGER_CREDENTIAL`.
- **`NAKAMA_TOOLS_CALL_TIMEOUT_S`** (float > 0, default: `900`): Longest one remote tool call may take, including the time the gateway holds it for approval.

#### Tool server (`nakama-tools`)
`nakama-tools`, or `python -m nakama_kun.tool_server`, serves the five core tools at `/mcp` and a health check at `GET /healthz`. Declared in [tool_server/config.py](../src/nakama_kun/tool_server/config.py), process environment only. An invalid value stops the start.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `NAKAMA_TOOLS_WORKSPACE` | required | Absolute path of the workspace. |
| `NAKAMA_TOOLS_TOKEN_FILE` | required | File with the token that every request except `GET /healthz` must carry as `Authorization: Bearer <token>`: at least 32 visible ASCII characters. The gateway holds the same token. |
| `NAKAMA_TOOLS_HOST`, `NAKAMA_TOOLS_PORT` | `127.0.0.1`, `8765` | Listen address. |
| `NAKAMA_TOOLS_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*` | Accepted `Host` headers. Only the port may be `*`. |
| `NAKAMA_TOOLS_APPROVALS` | `deny` | Commands that need approval: `deny` refuses them, `gateway` runs them because the gateway has approved the call. |
| `NAKAMA_TOOLS_BROKER_URL`, `NAKAMA_TOOLS_BROKER_TOKEN_FILE` | unset | Secrets broker and the file with its token. Set both or neither. |
| `NAKAMA_TOOLS_SECRET_NAMES` | empty | Comma-separated secrets put into the environment of every command. Needs the broker. |

### E. Telegram Configuration (`TelegramSettings`)
Declared in [telegram.py](../src/nakama_kun/config/telegram.py):
- **`TELEGRAM_BOT_TOKEN`** (SecretStr, required for Telegram mode): Bot API token.
- **`TELEGRAM_ALLOWED_CHAT_IDS`** (integer list, default: empty): Chats (private chats, groups, supergroups) the bot answers in.
- **`TELEGRAM_ALLOWED_USER_IDS`** (integer list, default: empty): Senders allowed to issue commands.

Both lists accept a comma-separated value (`1001,-1002003`) or a JSON list (`[1001, -1002003]`).

**Authorization rule.** Every command, plain-text message and callback query is served only when the chat ID is in `TELEGRAM_ALLOWED_CHAT_IDS` **and** the sender's user ID is in `TELEGRAM_ALLOWED_USER_IDS`. Being a member of an allowed group is not enough. It fails closed:
- either list empty or unset denies every request;
- an update with no chat or no sender is denied;
- an unparseable list makes the settings invalid, and the bot then denies every request.

In a private chat the chat ID equals your user ID, so add it to both lists. Denied users get a generic "Access Denied" reply. The log records only the update number and a reason (for example, `sender not allowlisted`), never message text, usernames or IDs.

**Migration from chat-only authorization.** Earlier versions checked `TELEGRAM_ALLOWED_CHAT_IDS` alone. After upgrading, the bot denies everyone until `TELEGRAM_ALLOWED_USER_IDS` is set. Before restarting:
1. Find the numeric user ID of each operator (for example, from a bot that echoes `from.id`).
2. Add those IDs to `TELEGRAM_ALLOWED_USER_IDS`, and keep your existing `TELEGRAM_ALLOWED_CHAT_IDS`.
3. Restart. If you cannot provision the user list yet, leave Telegram mode off. Do not go back to chat-only authorization.

Earlier versions also rejected a plain comma-separated `TELEGRAM_ALLOWED_CHAT_IDS`; that format now works, and JSON lists still do.

### F. Voice Configuration (`VoiceSettings`)
Declared in [voice.py](../src/nakama_kun/config/voice.py):
- **`VOICE_ENABLED`** (boolean, default: `False`): Toggles the voice interface.
- **`VOICE_OPENAI_API_KEY`** (SecretStr, required for transcription): Key for Whisper speech-to-text. No other key is used, not even `OPENAI_API_KEY`, because the endpoint is configurable.
- **`VOICE_OPENAI_API_BASE`** (string, default: `https://api.openai.com/v1`): Transcription endpoint.
- **`VOICE_WHISPER_MODEL`** (string, default: `whisper-1`): Transcription model.
- **`VOICE_ELEVENLABS_API_KEY`** (SecretStr, required for speech output): ElevenLabs key.
- **`VOICE_ELEVENLABS_API_BASE`** (string, default: `https://api.elevenlabs.io/v1`): Speech synthesis endpoint.
- **`VOICE_ELEVENLABS_VOICE_ID`** / **`VOICE_ELEVENLABS_MODEL_ID`**: ElevenLabs voice and model.
- **`VOICE_AUDIO_DEVICE_INDEX`** (integer, optional): Microphone device index.

### G. Task credentials from an issuer (`CredentialIssuerSettings`)
Declared in [task_credential.py](../src/nakama_kun/ai/task_credential.py). Used only by the providers `agentledger` and `agentledger-anthropic`; see [SECURITY.md](SECURITY.md#task-credentials) for the design.
- **`NAKAMA_CREDENTIAL_ISSUER_URL`** (string, optional): Root of the credential issuer, for example `http://issuer:8770`. When set, each task gets its own short-lived credential and `AGENTLEDGER_CREDENTIAL` is not used, not even as a fallback. A task does not start when the issuer cannot be reached.
- **`NAKAMA_CREDENTIAL_ISSUER_TOKEN`** or **`NAKAMA_CREDENTIAL_ISSUER_TOKEN_FILE`** (required with the URL): The agent's token for the issuer. The file wins when both are set.

`NAKAMA_USER_LABEL_KEY` is also required with the URL.

### H. Credential issuer (`IssuerSettings`)
A separate process: `python -m nakama_kun.credential_issuer`. Declared in [config.py](../src/nakama_kun/credential_issuer/config.py). It reads only its process environment, never `.env`. Run it as another user or in another container than the agent, and never give the agent its management key.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NAKAMA_ISSUER_GATEWAY_URL` | required | Root of the AgentLedger management API, for example `http://server:4001`. |
| `NAKAMA_ISSUER_MANAGEMENT_KEY` or `_FILE` | required | Key that may issue and revoke credentials. Prefer a tenant credential with the role `tenant_admin` over the platform key. |
| `NAKAMA_ISSUER_TOKEN` or `_FILE` | required | Token the agent must send; at least 32 characters. |
| `NAKAMA_ISSUER_AGENT_ID` | required | Gateway agent that owns the credentials. Registered on first use. |
| `NAKAMA_ISSUER_MODELS` | required | Models a task may use: comma-separated names or patterns with `*` and `?`. |
| `NAKAMA_ISSUER_TOOLS` | required | Tools a task may use, in the same format. |
| `NAKAMA_ISSUER_LEDGER_FILE` | required | Append-only JSON lines record of leases. Keep it on a persistent volume. |
| `NAKAMA_ISSUER_PROVIDERS` | `openai` | `openai`, `anthropic` or both. Use `anthropic` for `agentledger-anthropic`. |
| `NAKAMA_ISSUER_MCP` | `false` | Also issue a second credential per task, for MCP only. |
| `NAKAMA_ISSUER_TTL_SECS` | `2100` | Lifetime of a credential, 60 to 86400. Keep it above `NAKAMA_TASK_MAX_SECONDS`. |
| `NAKAMA_ISSUER_LEASE_SECS` | `120` | A task without a heartbeat for this long loses its credential. |
| `NAKAMA_ISSUER_MAX_LEASES` | `20` | Open leases at one time; more are refused. |
| `NAKAMA_ISSUER_HOST`, `NAKAMA_ISSUER_PORT` | `127.0.0.1`, `8770` | Listen address. It speaks plain HTTP: keep it on a private network. |

Run one issuer process per ledger file.

### I. Gateway approval bot (`ApproverSettings`)
**Not part of the 0.5.0 release.** The code and its offline tests are kept for a later one. It has never run with a real bot.

A separate process: `python -m nakama_kun.telegram.approver`. Declared in [approver.py](../src/nakama_kun/config/approver.py). It needs its own bot, because Telegram gives each update to one poller only and the agent must not hold this bot's token. Keep these values out of the agent's `.env`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NAKAMA_APPROVER_BOT_TOKEN` or `_FILE` | required | Token of the approval bot. |
| `NAKAMA_APPROVER_GATEWAY_URL` | required | Root of the AgentLedger management API. |
| `NAKAMA_APPROVER_OPERATOR_KEY` or `_FILE` | required | Key that may decide held calls: a tenant credential with the role `tenant_admin`. |
| `NAKAMA_APPROVER_CHAT_IDS` | required | Chats that see held calls. |
| `NAKAMA_APPROVER_USER_IDS` | required | People who may decide. Both the chat and the person must be listed. |
| `NAKAMA_APPROVER_AUDIT_FILE` | required | Append-only JSON lines record of who decided what. |
| `NAKAMA_APPROVER_POLL_SECS` | `3` | Pause between two polls, 1 to 60. |

### J. Answer guard

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NAKAMA_ANSWER_LINK_HOSTS` | empty | Extra host names, separated by commas, that links in answers may carry data to (query, fragment). Exact names, no wildcards. Images are removed whatever the host. See [Answer guard](SECURITY.md#answer-guard). |

---

## 2. Configuration Profiles & Examples

### A. Environment Profile Configuration Example (`.env`)
Create a `.env` file in the workspace root or parent directories. [`.env.example`](../.env.example) lists every setting:
```bash
# AI Provider
LLM_PROVIDER=openrouter
LLM_API_KEY=your-llm-api-key
LLM_MODEL=anthropic/claude-3.5-sonnet

# RAG Configuration
RAG_ENABLED=true
RAG_DB_PATH=.rag
RAG_EMBEDDING_PROVIDER=local

# Memory Configuration
MEMORY_ENABLED=true
MEMORY_DB_PATH=nakama_memory.db

# Telegram (both lists are required; empty denies everyone)
TELEGRAM_BOT_TOKEN=your-telegram-bot-token
TELEGRAM_ALLOWED_CHAT_IDS=1001,-1002003
TELEGRAM_ALLOWED_USER_IDS=1001
```

### B. Standard Claude MCP Configuration Example (`mcp_config.json`)
Configure stdio subprocess parameters:
```json
{
  "mcpServers": {
    "postgres": {
      "command": "python3",
      "args": ["-m", "nakama_kun.mcp.servers.postgres"],
      "env": {
        "DATABASE_URL": "postgresql://postgres:secret@localhost:5432/nakama"
      }
    },
    "filesystem": {
      "command": "python3",
      "args": ["-m", "nakama_kun.mcp.servers.filesystem"]
    }
  }
}
```

### C. YAML Merging Overlays (`mcp.yaml`)
You can add `mcp.yaml` to dynamically override, filter, or enable servers defined in `mcp_config.json`:
```yaml
servers:
  postgres:
    enabled: true
    env:
      DATABASE_URL: "postgresql://developer:pass@127.0.0.1:5432/prod"
  browser:
    enabled: false
```
If `mcp.yaml` exists, it takes precedence and filters out disabled server configurations.
