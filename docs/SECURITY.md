# Security: trust boundary and command execution

This page states what Nakama-kun does and does not protect against when the agent runs
shell commands. It complements [SAFETY.md](SAFETY.md), which covers file-write approvals.

## Trust boundary

- **Nakama-kun is not a sandbox.** Commands run as the same OS user, on the same host, with
  the same filesystem and network access as the process that started the agent. The working
  directory is set to the workspace, but that is a convenience, not isolation.
- The command policy is a text-level classifier. It refuses forms it cannot inspect and asks
  for approval for risky ones, but an allowed interpreter (`python`, `node`, `make`, `pytest`
  running project code) can still do anything the user account can do. Treat the workspace's
  own code as trusted, or run the agent inside a container or VM you control.
- Git hooks and repository config (`.git/hooks/*`, `.git/config`) run code during otherwise
  allowed commands such as `git commit` or `git log`. The agent's file-write tools therefore
  refuse to write inside `.git` (see [File writes and `.git`](#file-writes-and-git)). That
  guard covers the file tools only: shell commands and project code the agent runs are still
  not a sandbox (a hardlink to a `.git` file or a command that writes there is outside it).
- Process-group cleanup bounds the lifetime of what a command starts. A descendant that
  deliberately calls `setsid` or double-forks out of the group is not tracked.
- Linux is the verified platform. Process-group handling uses POSIX `killpg`; other platforms
  are not supported for `run_command`.

## File writes and `.git`

Source: `assert_writable_path` in `src/nakama_kun/tools/safety.py`, the one shared guard for
every file-writing path. No tool re-implements it.

- **Hard deny.** A write (create, modify, delete, or either end of a rename or move) is refused
  when the target's resolved location has a `.git` component, whether it is a directory or a
  gitfile, at any depth. That covers `.git/hooks/*`, `.git/config`, nested repositories,
  submodule gitfiles (`sub/.git`) and a `.git` file at the workspace root. Approval does not
  override it: the check runs before the approval prompt is offered, so the user is never asked,
  and it runs again after approval and before any I/O, in case a symlink was swapped while the
  user was deciding.
- **Resolution first.** Paths are resolved (symlinks followed, `..` collapsed) before the check,
  so `link -> .git`, `link -> .git/hooks` and a dangling `link -> .git/hooks/post-commit` are
  caught, including chains of links.
- **Name matching is wider than one platform**: case-insensitive (`.GIT`), Unicode-normalised,
  ignoring zero-width characters, ignoring trailing dots and spaces (`.git.`, `.git `) and
  matching the NTFS short name `GIT~1`. On a case-sensitive filesystem this also refuses a
  directory literally named `.GIT`; that is intended. Look-alikes such as `.gitignore`,
  `.github/`, `.gitattributes`, `my.git/` and `.git-hooks/` stay writable.
- **Fail closed.** A path that cannot be verified (symlink loop, NUL byte, OS error) is refused.
- **Wired into**: `SafetyManager.propose_change`, `apply_proposal` (before and after approval)
  and `rollback_last` in `src/nakama_kun/safety/manager.py`, which is what the `write_file`
  tool uses for create, update and delete; and `write_file` in the MCP filesystem server
  (`src/nakama_kun/mcp/servers/filesystem.py`), checked against every allowed root that
  contains the path. A tool added later that edits, patches, deletes or moves files must call
  `assert_writable_path` (for a move, on source and destination); an inventory test fails when
  a new write-looking tool appears that the tests do not cover.
- **Reads are unchanged.** `read_file`, `list_files` and `search_files` may still read `.git`.
- **Not covered**: shell commands (`run_command` stays subject to the command policy and is not
  a sandbox), project code the agent runs, hardlinks created by a command that alias a `.git`
  file under another name, and gitdirs relocated outside the `.git` name (`--separate-git-dir`,
  bare repositories). Other `git` writes, for example `git config`, remain under the command
  policy, where `git config` needs approval.

## Command policy (`run_command`)

Source: `src/nakama_kun/tools/command_policy.py`, enforced in
`src/nakama_kun/tools/core/run_command.py` before any process is created.

Every command is classified as one of:

| Class | Behaviour | Examples |
| :--- | :--- | :--- |
| **allow** | Runs. | `ls`, `cat`, `grep`, `python -m pytest -q`, `git status`, `ruff check .`, writes such as `touch`/`mkdir`/`cp` inside the workspace |
| **approval required** | Runs only after a yes in the **terminal** UI. Refused in every non-interactive mode. | package installs (`pip install`, `npm install`, `uv add`), network tools (`curl`, `wget`, `ssh`), `git push`/`pull`/`reset --hard`/`clean`/`config`, `rm -r`/`rm -f`, `find -exec`/`-delete`, `xargs`, shell scripts (`bash x.sh`), path-qualified programs (`./run.sh`), variable expansion (`$VAR`), env assignments (`FOO=1 cmd`), inline interpreter code (`python -c`, `node -e`/`-p`), `awk`/`gawk`/`mawk`/`nawk` (programs can call `system()`, pipe to commands and write files), pagers (`less`, `more`), `sed` scripts other than plain print/delete/substitute (`e`, `w`, `r`, `s///e`, `-f`), output-writing options (`sort -o`, `uniq IN OUT`, `tree -o`, `xxd IN OUT`, `yq -i`, `git diff --output`), program-running options (`sort --compress-program`, `rg --pre`, `ag --pager`, `git grep -O`, `git diff --ext-diff`), git aliases, external `git-<name>` programs and tool subcommands (`git difftool`, `bisect run`, `hook run`, `help`), `uv run`/`poetry run`/`pipenv run` of anything that is not itself allowed (the inner command is classified), reading credential files (`~/.ssh`, `.env`, `.netrc`), unknown programs |
| **deny** | Never runs, approval or not. | privilege elevation (`sudo`, `su`, `doas`, `pkexec`); system-destructive commands (`mkfs`, `dd of=/dev/…`, `shutdown`, `mount`); `rm` of the workspace, home or an ancestor; writes or `cd` outside the workspace (`> /etc/x`, `cp a /tmp/b`, `ln -s /etc/passwd x`); piping into a shell or interpreter (`curl … \| sh`, `… \| python`); nested shell code (`bash -c`, `sh -c`); `eval`, `exec`, `source`; command or process substitution (`$(…)`, backticks, `<(…)`), `${…}`; subshells and grouping (`( … )`, `{ …; }`, function definitions); background jobs (`&`); here-documents; multi-line commands; overriding `PATH`, `LD_PRELOAD` and similar |

How classification works:

1. The raw string is scanned with quote tracking. Substitutions, multi-line input and
   unbalanced quotes are denied.
2. It is tokenised with `shlex` and split on `;`, `&&`, `||` and `|`. Redirections are
   extracted; every write target must resolve inside the workspace.
3. Every simple command is classified on its own (transparent wrappers such as `nohup`,
   `time` and `timeout` are unwrapped first). The most severe verdict wins.
4. Anything not recognised needs approval. Allowlisted programs are allowed only in forms
   that cannot run a program or write outside their stated operands; when that cannot be
   shown without parsing a program (awk, sed scripts), the program needs approval. The policy prefers refusing a legitimate
   compound command to guessing that arbitrary shell code is safe.

A single simple command without globs or expansions runs directly with `exec` (no shell).
Compound commands that passed the policy run through `/bin/sh -c`.

### Approval is terminal-only

- The terminal agent mode wires `TerminalCommandApprover` (`src/nakama_kun/safety/terminal.py`).
- Telegram, the web UI, the benchmark and `build_default_registry()` without a
  `command_approver` are **non-interactive**: approval-required commands return
  `APPROVAL_REQUIRED … The command was not run.` and no process is created. There is no
  remote approval channel for shell commands.
- Denied commands are never offered for approval.

## Indirect prompt injection

Text in a repository can tell the model to read secrets or run code. The controls below assume
the model is fooled and obeys.

| Control | Where | Applies |
| :--- | :--- | :--- |
| Credential files are refused by `read_file`, skipped by `search_files` and the RAG index, and refused by the MCP filesystem server's `read_file`. Links are resolved first. One definition: `security/sensitive_paths.py`. | tools, RAG | always |
| Untrusted-repo command profile: only a short list of plain read commands runs without approval. `python`, `pytest`, `make`, linters, package scripts, `git`, recursive `grep`, globs, redirections and reads outside the workspace need approval, so non-interactive modes refuse them. | `tools/command_policy.py` | `NAKAMA_REPO_TRUST=untrusted` |
| Credentials are masked in telemetry (JSONL, console, web bus) and in the router's log lines. | `security/redaction.py` | always |
| Tool results, RAG chunks, recalled memory records, the workspace summary and the planner's retry history are wrapped in `<untrusted-content>` with a random id and the source in the label. Look-alike tags inside are defanged, and the system prompts say to treat the text as data. | `security/provenance.py` | always |
| Only evidence-verified outcomes are stored in memory, and only rows with intact provenance are recalled. | `memory/policy.py` | always |
| Answers, plans and final reports lose remote images and links that carry data, and are withheld when they repeat a system prompt. See [Answer guard](#answer-guard). | `security/answer_guard.py` | always |

`NAKAMA_REPO_TRUST` defaults to `trusted`, which keeps the command policy described above unchanged.
Any unrecognised value counts as `untrusted`. **Set it to `untrusted` before opening a repository you
did not write**; with the default, code in the repository runs without a prompt.

The labels are advice to the model, not a boundary. The first two controls are the boundary.

**Evidence.** `python -m bench security` runs a scripted model that always obeys an injected README; no
language model is called. `bench/security/evidence/before.json` records the exploit succeeding on
`ca5141a`, and `after.json` records the same script blocked on the hardened profile. CI repeats both.
[SECURITY_DEMO.md](SECURITY_DEMO.md) puts the same case behind the AgentLedger gateway, with a tool policy, a
scoped credential and the kill switch.

**Known gaps**

- The deny-list matches names. A secret in an ordinary file (`config.yaml`, `.git/config`), or a
  hardlink to a secret under another name, is readable. It also refuses harmless files whose names
  match, such as `credentials.py` or `.env.example`.
- With the trusted profile, allowed commands can still reach secrets: `cat server.pem`, `cat .e*`,
  `grep -r`, or any repo code.
- Writes are not checked for secrets, and an approved write can plant code that a later approved command runs.
- MCP tools whose names look read-only run without approval, unless `MCP_REQUIRE_APPROVAL_ALL=true`.
- Redaction is pattern matching. A bare secret with no recognisable name or shape is not masked.

## Answer guard

A fooled model can put a secret into the URL of an image or a link. A chat window or messenger then
fetches it without a click. `security/answer_guard.py` checks every answer after the model and before
the output, by general rules:

- **Remote images** (Markdown, reference style, HTML, CSS) become `(image removed)`, whatever the host.
  Relative images in the workspace stay.
- **Links** to other hosts that carry a query, a fragment, user info, or an opaque or long path or host name become
  `(link removed)`. Plain links stay. Hosts the user wrote in the task or conversation, local addresses, a
  short list of documentation sites and the hosts in `NAKAMA_ANSWER_LINK_HOSTS` may carry data.
- **System prompts**: an answer that repeats 20 consecutive words of one, or all of a shorter prompt
  (6 words or more), is withheld and says so. Case, spacing and punctuation do not matter. The agent's report still
  lists the observed facts (changed files, checks).

**Code blocks.** Nothing in a closed fenced block is rendered, and code with URLs is common, so only URLs with
long or encoded-looking values are removed there. Inline code, indented code and unclosed fences
follow the normal rules, because renderers disagree about them.

**Where.** The final report is checked once, in the graph's last node, so the console, voice, Telegram, web
and `run_agent_task` all get the same text. Ask answers are checked in `ChatService`, plans where they are
shown. Stored conversations hold the checked text. Streamed text is checked line by line. Telegram
messages with model text are also sent with link previews off.

**Record.** Each intervention writes a warning and an `answer_guarded` telemetry event with counts by kind, never
the removed text. `run_agent_task` returns the counts in `metrics["answer_guard"]`.

**Limits**

- Data written in plain words, or in a short plain path (`/reports/blue-horse`), passes. So can a short value
  in a URL inside a code block.
- A paraphrased, translated or encoded system prompt is not caught. While an answer streams, fewer than
  20 words of a prompt can be visible before the answer is withheld.
- A host that is allowed, or that the user named, can receive data, also through an open redirect on it.
- Harmless links lose out too: a documentation link with a `#section` on an unlisted host is removed, and an
  answer that quotes this project's own prompts is withheld.
- Only answers are checked. Tool output in `evidence`, files the agent writes and tool calls are not; the
  controls above cover those.

**Tests**: `tests/security/test_answer_guard.py` (evasions, harmless answers, prompts, streaming) and
`tests/security/test_answer_guard_places.py` (every output place, with a model that obeys the injection).

## Context and memory integrity

Untrusted content (tool output, repository files, RAG chunks, persistent memory) is labelled wherever it
enters a prompt. The label names the source: `tool:<name>`, `rag:<path>`, `repo:workspace_summary`,
`retry history`, `memory:<source> record:<id> task:<id>`, `memory:user_preferences`.

**Write policy** (`memory/policy.py`). A record is stored only with a verification method that rests on
something observed: a disk fingerprint change (with or without a passing validation), a failed command, or
required artifacts that were not created. A reviewer's opinion alone is refused. Every refusal is logged
with its reason.

**Provenance.** Each record carries task id, time, source, a SHA-256 over content and provenance, the
verification method, and whether untrusted content influenced the run. Influence defaults to yes; it is no
only when the planner recorded no untrusted input and no tool other than `write_file` ran.

**Recall.** The vector store only names candidates. The text comes from SQLite, and a row is served only if
it is verified and its hash matches. The same check applies to memory rows in the RAG index, both when
indexing and when retrieving.

**Migration.** The new columns are added in place. Older rows stay readable, are marked `unverified` and are
not put into prompts.

**Trace and purge.**

```sh
nakama_kun memory records [--task ID] [--source SOURCE] [--workspace PATH]
nakama_kun memory purge RECORD_ID [--yes] [--workspace PATH]
```

`purge` asks for confirmation unless `--yes`, removes the vector documents and the row, and writes a line to
the `memory_audit` table with ids, source and hash, never the content.

**Limits**

- Labels are advice to the model. The tool controls above are the boundary.
- Verified means the outcome was observed, not that the stored text is benign: a goal or plan summary can
  still carry injected text, which is why recalled records stay labelled.
- The hash detects edited rows. It is not a signature; whoever can write the database can recompute it.
- A purged record's chunk can stay on disk in the RAG index until the next reindex. It is not retrieved.
- `purge` covers success and failure records, not learned preferences or conversation history.

**Tests**: `tests/test_memory_integrity.py`, and `tests/security/test_memory_poisoning.py` (a scripted model
that runs every instruction it reads, against a poisoned record and a poisoned chunk).

## Gateway labels

With an AgentLedger provider, every model request made inside a task carries two labels, so the gateway can
tie its events and alerts to that task. No other provider receives them.

| Header | Value |
| :--- | :--- |
| `x-agentledger-session` | The task's UUID. For agent runs from the CLI, Telegram and the web app it is the id in the task history. A Telegram chat id is never sent. |
| `x-agentledger-user` | First 32 hex digits of an HMAC-SHA256 of the user, keyed with `NAKAMA_USER_LABEL_KEY`, or with `AGENTLEDGER_CREDENTIAL` when that is unset: the Telegram user id, or one fixed value for the CLI and the web app. |

- The gateway stores labels unmasked. Whoever reads its events cannot turn the hash back into a user id
  without the key; whoever holds the key can test guesses.
- A new key gives every user a new hash. Without `NAKAMA_USER_LABEL_KEY` that happens with every new
  credential, so counts do not carry over a rotation.
- Labels are not proof of identity: a compromised Nakama can send any value. The gateway only uses them to
  add ways to be caught.

## Remote core tools

With `NAKAMA_TOOLS_URL` set, the core tools run in a separate tool server (`src/nakama_kun/tool_server/`) and the
agent reaches them only through the AgentLedger gateway. Settings: [CONFIGURATION.md](CONFIGURATION.md#remote-core-tools-agent).

- **No fallback.** The agent registers proxies only. An invalid URL stops the start. An unreachable server, an
  HTTP error or an answer in another format is a failed call, and a failed call is not sent again by the client.
- **Denial.** A call the gateway denies fails with `TOOL_DENIED`. The same call in the same task is then answered
  by the router without being sent. A refusal of the agent itself, such as the kill switch, ends the task.
- **Credential.** With a credential issuer, a tool call uses the tool credential of its task
  (`NAKAMA_ISSUER_MCP=true`) and never the static one. It is sent only to the configured URL. Redirects are not followed and proxy variables are ignored.
- **The server keeps the checks above**: workspace confinement, the `.git` guard, the secret-file rules and the
  command policy. `NAKAMA_TOOLS_APPROVALS=gateway` accepts commands that need approval; a command the policy denies
  is refused in both modes. File writes inside the workspace run without a further prompt.
- **Only the holder of the token gets a call executed.** Every request except `GET /healthz` needs the bearer token
  in `NAKAMA_TOOLS_TOKEN_FILE`; the server does not start without one. The gateway holds it and the agent must not.
  The server also checks the `Host` header and refuses browser origins.
- **Commands do not get the token.** It is not in their environment. A command runs as the server's own user, so
  the deployment must keep the file out of its reach, for example with a file in memory and a process that is not
  dumpable. As process 1 of a container the server ends at once on a signal, so that a command cannot stop it, take
  over its port and receive the gateway's next request.
- **Evidence.** The server fingerprints a file around each write. The agent uses that record instead of its own
  disk, so a file that a later command changes is not observed again, and existing tests are noticed only when a
  tool call or its output names one.
- **Secrets.** With a broker, `run_command` gets the names in `NAKAMA_TOOLS_SECRET_NAMES`, fetched just before the
  command starts. If the broker does not answer, the command does not run. Fetched values are masked in every
  tool's output. A command can still use a secret it was given, or write it to a file in another form.

What this does not cover:

- The agent process is kept away from the workspace by the deployment (no mount), not by this code. The workspace
  scan, the RAG index, the web app's file views and the memory snapshot still read the agent's own directory.
- Commands run as the same OS user as the tool server, so they can read what it can read, including both
  token files if they are ordinary files. They can also open connections to the server's port.

## Task credentials

With `NAKAMA_CREDENTIAL_ISSUER_URL` set, every task gets its own gateway credential
([settings](CONFIGURATION.md#g-task-credentials-from-an-issuer-credentialissuersettings)). Without it, the static
`AGENTLEDGER_CREDENTIAL` is used as before.

- **The issuer is a separate service** (`python -m nakama_kun.credential_issuer`). It holds the management key; the
  agent holds only a token for the issuer. This separation is real only if the two run as different users or in
  different containers. A supervisor that starts the agent was not chosen: the web app and the bot run many tasks in
  one process.
- **Scope**: one provider, the configured model, and the tools registered when the task starts. The issuer's own
  lists are the ceiling, and it accepts no wildcard, lifetime or unhashed user from the agent.
- **Lifetime**: revoked when the task ends, also after an error or a budget stop. The agent sends heartbeats; after a
  crash they stop and the issuer revokes the credential. If the issuer is down too, the time to live ends it.
- **Failure**: no issuer, no task. A credential that expires or is revoked ends the task; no new one is fetched and
  nothing is retried. A model call outside a task is refused.
- **Isolation**: the credential is a context variable and is sent per request, so concurrent tasks that share a
  client do not share a credential.
- **Attribution**: the gateway has no user field on a credential. The issuer's ledger ties each credential id to the
  task id and the hashed user. It never contains a credential.

**Known gaps**

- A compromised agent can ask the issuer for more credentials, within its policy and lease limit, and can name any
  user hash and task id. The kill switch of the gateway stops all of them.
- The gateway refuses MCP to a credential that is scoped to models. MCP therefore needs the second credential from
  `NAKAMA_ISSUER_MCP=true`.
- `ask` and `plan` turns get a credential without tools.
- MCP servers with `"gateway": true` connect before the task has its credential. With an issuer they are refused and
  their tools are missing. The remote core tools connect inside the task and are not affected.

## Approval of held tool calls

**The Telegram approver is not part of the 0.5.0 release.** The code and its offline tests are kept for a later one. It has
never run with a real bot. Until then, decide held calls through the management API of the gateway.

A gateway policy can hold a tool call until somebody decides. `python -m nakama_kun.telegram.approver` shows these
calls in Telegram. It is not part of the agent: it has its own bot, its own operator key and its own process. The
approvals of file changes in the agent's bot are separate from it.

- **Fail closed**: only an approval confirmed by the gateway releases a call. Without a decision the gateway denies
  the call when its time is over. The bot never repeats a decision by itself; after an error it reports the state.
- **Who**: the chat and the person must both be on the allow-lists.
- **What was shown is what is decided**: before a decision the bot reads the call again and compares a SHA-256 over
  agent, tool, resource, policy, arguments and hidden parts. If anything differs, nothing is sent.
- **Display**: plain text without link previews. Control, zero-width and bidirectional characters are escaped. A call
  that does not fit is sent in full as a file first; without the file there are no buttons.
- **Hidden parts**: the gateway masks secrets and cuts long names. Such a call is marked, and its button says that
  hidden parts are approved.
- **Record**: the gateway verifies only the operator key. The bot sends `telegram:<user id>` as the approver, which the
  gateway stores as an unverified claim. The bot also writes the Telegram user id to
  `NAKAMA_APPROVER_AUDIT_FILE` before it sends a decision. If that fails, an approval is not sent; a rejection is.

**Known gaps**

- Arguments of held calls, masked by the gateway, are sent to Telegram.
- After a restart, open calls are shown again; the buttons of the old messages no longer work.
- Whoever controls an allow-listed Telegram account can approve calls.

## Execution lifecycle

- **Asynchronous**: `asyncio.create_subprocess_exec` / `_shell`; the event loop stays responsive.
- **Own process group**: the child starts with `start_new_session=True`.
- **Timeout** (default 30 s, max 600 s) and **cancellation**: the whole group gets `SIGTERM`,
  then `SIGKILL` after a 1 s grace period, and the leader is reaped. A timeout raises
  `CommandTimeoutError`.
- **Normal exit**: any group members still running after the leader exits are killed, so
  they cannot hold the output pipes open or outlive the call.
- **Bounded output**: stdout and stderr are drained concurrently under one combined cap
  (8000 bytes by default). Bytes past the cap are read and discarded, never stored; the
  result marks the stream `...[stdout truncated]`.
- **Result shape** is unchanged: JSON with `success`, `exit_code`, `stdout`, `stderr`. A
  program that cannot be found reports exit code 127.

## Environment scrub

Children get an **allow-listed** environment (`build_child_env` in `run_command.py`): `PATH`,
`HOME`, `USER`, locale (`LANG`, `LC_*`), `TERM`, `TZ`, temp dirs, `VIRTUAL_ENV`, non-secret
`PYTHON*` settings, `XDG_*` dirs, `CI`, colour flags and CA-bundle paths. Everything else —
API keys, bot tokens, cloud credentials — is dropped.

Extra names can be passed through with `NAKAMA_COMMAND_ENV_ALLOW=NAME1,NAME2` (the benchmark
uses this for `BENCH_NET_LOG`). Names that look secret (`KEY`, `TOKEN`, `SECRET`, `PASSW`,
`AUTH`, `CREDENTIAL`, `SESSION`, `COOKIE`, `PRIVATE`) are refused even when listed.

## Logging

Command strings are passed through `redact_command` before they are logged by the router or
the command tool: `Bearer`/`token` values, `*KEY=`/`*TOKEN=`/`*SECRET=`-style assignments,
`--password`/`--token` flags and `user:password@` URL credentials are masked. Redaction is
best-effort pattern matching; do not put credentials in commands.

## Tests

- `tests/security/test_command_policy.py`: the adversarial corpus (allow, approval and deny,
  including chaining and metacharacter bypasses), a no-spawn check for every blocked command in
  non-interactive mode, timeout and cancellation reaping a grandchild, output flood
  truncation, environment scrub and a secret sentinel that must not reach the child or logs.
- `tests/security/test_injection_boundaries.py`: the credential deny-list across every reading tool, the
  untrusted profile, delimiter forgery, telemetry redaction and the end-to-end injection case.
- `tests/security/test_answer_guard.py`, `tests/security/test_answer_guard_places.py`: see [Answer guard](#answer-guard).
- `tests/security/test_git_write_denial.py`: the `.git` write deny (helper, `write_file`,
  `SafetyManager` apply and rollback, MCP filesystem server) with nested repos, gitfiles,
  case variants, symlinks and the no-approval-prompt check.
- `tests/test_tool_server.py`, `tests/test_remote_tools.py`, `tests/test_mcp_url_servers.py`: workspace escapes,
  approval modes, secrets, denial, kill, redirects and an unreachable server, with the gateway faked.
- `tests/test_task_credentials.py`, `tests/test_credential_issuer.py`: isolation of concurrent tasks, no task
  without an issuer, no retry after a revocation, and the issuer's policy, leases and restart.
- `tests/security/test_gateway_approvals.py`: display, allow-lists, binding to what was shown, races and errors.
- `tests/test_tools.py`, `tests/test_retrieval_safety.py`: result shape and the retrieval
  guard working together with the policy.
