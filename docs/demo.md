# Demo recording

[`demo.gif`](demo.gif), shown at the top of the [README](../README.md), is one real run of Nakama-kun in Agent Mode. The task was to fix a failing test in a two-file project.

| | |
| --- | --- |
| Date | 2026-12-28 |
| Code | commit `38c81f9` |
| Model | Claude Sonnet 5.6 (`claude-sonnet-5-6`) |
| Attempts | 1 agent run made, 1 succeeded; this is that run |
| Result | `cart.py` fixed, 4 of 4 tests passed (checked again with `pytest` after the run) |
| Cost of the run | 23 model calls; no provider API key or paid API |

One run is one example, not a success rate. For measured results see the [benchmark](../bench/README.md).

## How the model was connected

A small local adapter, not part of this repository, served an OpenAI-compatible endpoint on `127.0.0.1` and passed each request to the `claude` command line tool on a subscription login. That tool ran with its own tools switched off, so every file read, edit and command was made by Nakama-kun. The adapter hands over each reply in one piece, also when Nakama-kun asks for a stream. `claude-cli-sonnet` on screen is the name the adapter gives the model.

## The command

```sh
LLM_PROVIDER=openai \
LLM_BASE_URL=http://127.0.0.1:8765/v1 \
LLM_MODEL=claude-cli-sonnet \
LLM_API_KEY="$ADAPTER_TOKEN" \
LLM_TIMEOUT_S=200 \
RAG_ENABLED=false \
MEMORY_ENABLED=false \
PROMPT_TOOLKIT_NO_CPR=1 \
nakama_kun wakeup
```

`ADAPTER_TOKEN` is a random token the adapter made for this run. RAG and memory were off, so that no embedding model had to be downloaded. Then: **CLI**, **Agent Mode**, and this task:

```text
test_cart.py has a failing test. Fix the bug in cart.py, then run pytest to confirm.
```

The run had an empty home directory and no `.env` file, with the project in `/tmp/demo/cart`.

## The project before the run

`cart.py`:

```python
"""Price calculation for a small shopping cart."""


def subtotal(items):
    """Sum price times quantity over all items."""
    return sum(item["price"] * item["qty"] for item in items)


def total(items, discount_percent=0):
    """Subtotal minus a percentage discount, rounded to cents."""
    return round(subtotal(items) - discount_percent, 2)
```

`test_cart.py`:

```python
from cart import subtotal, total

ITEMS = [{"price": 40.0, "qty": 2}, {"price": 20.0, "qty": 1}]


def test_subtotal():
    assert subtotal(ITEMS) == 100.0


def test_total_without_discount():
    assert total(ITEMS) == 100.0


def test_total_applies_percentage_discount():
    assert total(ITEMS, discount_percent=10) == 90.0


def test_discount_on_larger_order():
    items = [{"price": 250.0, "qty": 2}]
    assert total(items, discount_percent=10) == 450.0
```

## Recording and trimming

- Recorded with `asciinema` in a 112 by 40 terminal and rendered with `agg` 1.9.0. A script typed the menu choices, the task and the `y` that approves the file change.
- Waiting time is cut. The recording up to the report took 194 seconds; the GIF plays it in 18 seconds and then holds the report for 9. Only timestamps were changed, never what was written to the screen, so the elapsed clock on screen jumps.
- The recording ends when the next `Task:` prompt appears. The script had pressed `y` a second time at the approval: it shows once at the bottom of the screen, and it reached that last prompt after the run, which is cut off.

## Transcript

Copied from the recorded screen. The dashboard redraws in place, so these are its key screens in order.

### Start

```text
╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                        __                            __                                      │
│                           ____  ____ _/ /______ _____ ___  ____ _   / /____  ______                          │
│                          / __ \/ __ `/ //_/ __ `/ __ `__ \/ __ `/  / //_/ / / / __ \                         │
│                         / / / / /_/ / ,< / /_/ / / / / / / /_/ /  / ,< / /_/ / / / /                         │
│                        /_/ /_/\__,_/_/|_|\__,_/_/ /_/ /_/\__,_/  /_/|_|\__,_/_/ /_/                          │
│                                                                                                              │
│                                                                                                              │
╰───────────────────────────── Phase 5 · Planning Agent  |  nakama_kun    v0.4.0 ──────────────────────────────╯

╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                 Choose Mode                                                  │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
?  CLI
╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                               Choose CLI Mode                                                │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
?  Agent Mode

╭───────────────────────────────────────────────── Agent Mode ─────────────────────────────────────────────────╮
│                                            nakama_kun Agent Mode                                             │
│                                Describe your task, or type 'exit' to return.                                 │
╰─────────────────────────────────────────────────── v0.4.0 ───────────────────────────────────────────────────╯
[12/28/26 19:32:55] INFO     Processing request of type ListToolsRequest                           server.py:727
[12/28/26 19:32:57] INFO     Processing request of type ListToolsRequest                           server.py:727
[12/28/26 19:33:00] INFO     Processing request of type ListToolsRequest                           server.py:727
[12/28/26 19:33:01] INFO     Processing request of type ListToolsRequest                           server.py:727
Tools available: browser_extract_content, browser_open, browser_search, github_create_issue, github_get_issue,
github_list_prs, github_search_repo, list_directory, list_files, mcp_filesystem_read_file,
mcp_filesystem_search_files, mcp_filesystem_write_file, postgres_describe_table, postgres_list_tables,
postgres_query, read_file, run_command, search_files, search_vector_store, write_file

? Task: test_cart.py has a failing test. Fix the bug in cart.py, then run pytest to confirm.
```

### The proposed change

In the recording this prompt is on screen only for a moment before the live dashboard draws over it. It was answered with `y`.

```text
╭──────────────────────────────────── ⚠️ Proposed Change: UPDATE 'cart.py' ────────────────────────────────────╮
│                                                                                                              │
│  --- a/cart.py                                                                                               │
│  +++ b/cart.py                                                                                               │
│  @@ -8,4 +8,4 @@                                                                                             │
│                                                                                                              │
│   def total(items, discount_percent=0):                                                                      │
│       """Subtotal minus a percentage discount, rounded to cents."""                                          │
│  -    return round(subtotal(items) - discount_percent, 2)                                                    │
│  +    return round(subtotal(items) * (1 - discount_percent / 100), 2)                                        │
│                                                                                                              │
│                                                                                                              │
╰──────────────────────────────────────── Path: /tmp/demo/cart/cart.py ────────────────────────────────────────╯
? Do you approve applying this change? (y/N)
```

### The dashboard just before the report

```text
╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│               nakama_kun  ◈  Thread: ded5fa63…  ◈  Model: claude-cli-sonnet  ◈  Elapsed: 02:43               │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭────────────── Workflow Execution Graph ──────────────╮╭────────────────── Evidence Summary ──────────────────╮
│ ✓   Supervisor                          done         ││ Files Examined:          2                           │
│ ○   Planner                             pending      ││ Files Modified:          1                           │
│ ✓   Retriever                           done         ││ Total IO Touch:          2                           │
│ ✓   Coder                               done         ││ Recent Files:            cart.py  test_cart.py       │
│ ✓   Tester                              done         ││                                                      │
│ ○   Security                            pending      ││                                                      │
│ ✓   Verifier                            done         ││                                                      │
│ ✓   Reviewer                            done         ││                                                      │
│ ○   Final Response                      pending      ││                                                      │
│  ▸ Previous: Reviewer   Current: Idle   Iterations:  ││                                                      │
│ 17                                                   │╰──────────────────────────────────────────────────────╯
╰──────────────────────────────────────────────────────╯╭───────────────── Execution Timeline ─────────────────╮
╭──────────────── Active Agent Monitor ────────────────╮│ [19:33:12] Telemetry initialized — task starting     │
│ Active Subroutine:     Supervisor                    ││ [19:33:54] ✓ Tool: read_file                         │
│ Current Process:       Thinking...                   ││ [19:33:54] ✓ Tool: read_file                         │
│ Objective:             test_cart.py has a failing    ││ [19:33:54] ✓ Tool: write_file                        │
│                        test. Fix the bug in cart.py, ││ [19:33:54] ✓ Tool: run_command                       │
│                        then run pytest to conf…      ││ [19:33:54] ✓ run_command                             │
│ Elapsed:               02:43                         ││ [19:34:20] ✓ Tool: run_command                       │
│ Agent Calls:           17                            ││ [19:34:20] ✓ Tool: run_command                       │
╰──────────────────────────────────────────────────────╯│ [19:34:20] ✓ run_command                             │
╭────────────── Telemetry Event Monitor ───────────────╮│ [19:35:17] ✓ Tool: run_command                       │
│ ╭─────────────────── Retrieval ────────────────────╮ ││ [19:35:17] ✓ Tool: run_command                       │
│ │ Query Latency:                                 - │ ││ [19:35:17] ✓ run_command                             │
│ │ Chunks Retrieved:                              - │ ││                                                      │
│ │ Chunks Reranked:                               - │ ││                                                      │
│ │ Tokens:                                        - │ ││                                                      │
│ ╰──────────────────────────────────────────────────╯ ││                                                      │
│ ╭────────────────────── MCP ───────────────────────╮ ││                                                      │
│ │ Connected Servers:                             - │ ││                                                      │
╰──────────────────────────────────────────────────────╯╰──────────────────────────────────────────────────────╯
╭──────────────────────────────── Debug Trace (set NAKAMA_VERBOSE=1 to expand) ────────────────────────────────╮
│ [19:35:46] [REQ:ded5fa] [SupervisorAgent] Scheduling and managing task execution...                          │
│ [19:35:56] [REQ:ded5fa]                                                                                      │
│ LLM Completion                                                                                               │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

### The report

```text
nakama_kun:
Model: claude-cli-sonnet

Outcome: completed

 • Changed files (verified on disk): cart.py (overwritten)
 • Latest test run: passed (exit code 0; 4 collected: 4 passed, 0 failed, 0 errors, 0 skipped)

Model commentary (not verified; the facts above take precedence)

The agent finished the task: it overwrote cart.py, and the latest test run passed with all 4 collected tests
succeeding (exit code 0, no failures, errors or skips). That meets your goal of fixing the bug and confirming
the fix with pytest.

The available facts don't say what the bug was or how the code changed. Because cart.py was overwritten as a
whole file, it's worth reviewing the diff to check that the change is limited to the fix. No plan was proposed
beforehand, and the run took 10 tool executions.

? Task:
```
