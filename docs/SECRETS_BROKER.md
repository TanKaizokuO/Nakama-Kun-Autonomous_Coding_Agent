# Secrets broker

The broker keeps credentials out of the model context and the agent process. A tool asks for named secrets, gets them for one run, and removes them from the output before anyone else sees it.

## Run

```sh
python -m nakama_kun.secrets_broker
```

| Variable | Default | Meaning |
|---|---|---|
| `NAKAMA_BROKER_TOKEN_FILE` | required | Bearer token: at least 32 printable ASCII characters, no spaces |
| `NAKAMA_BROKER_SECRETS_DIR` | required | One regular file per secret, named like the secret |
| `NAKAMA_BROKER_POLICY_FILE` | unset | Policy JSON. Unset, unreadable or invalid allows nothing |
| `NAKAMA_BROKER_HOST` | `127.0.0.1` | Listen address. In a container, set the address on the `secrets` network |
| `NAKAMA_BROKER_PORT` | `8766` | Listen port |

The broker does not start without a usable token and secrets directory. It speaks plain HTTP, so it belongs only on a private network.

## Policy

```json
{"tools": {"run_command": ["NPM_TOKEN"]}}
```

The file is read on every request, so removing a permission needs no restart. Any error anywhere in it, including an unknown top-level key or a duplicate key, voids the whole file. There are no wildcards.

## Secrets

- Names match `^[A-Z][A-Z0-9_]{0,63}$`.
- Values are UTF-8 without NUL, at most 32 KiB, with at least 8 characters besides surrounding whitespace. Shorter values cannot be redacted safely, so the broker does not serve them.
- One trailing newline is removed.
- Symlinks are refused. A Kubernetes secret volume presents files as symlinks and so does not work as it is.

## Interface

`POST /v1/secrets` with `Authorization: Bearer <token>`:

```json
{"tool": "run_command", "names": ["NPM_TOKEN"]}
```

| Status | Meaning |
|---|---|
| 200 | `{"secrets": {"NPM_TOKEN": "..."}}` |
| 400 | Malformed request |
| 401 | Bad token |
| 403 | At least one name is not allowed for the tool. Nothing is returned |
| 404 | At least one allowed name has no usable value. Nothing is returned; the log says why |
| 413 | Request body over 16 KiB |
| 500 | Unexpected error |

Every response carries `Cache-Control: no-store`. There are no documentation endpoints and no access log. The broker logs the tool, the names and the decision, never a value.

## Client

`SecretsClient` in `nakama_kun.secrets_broker` raises `SecretsUnavailable` on any failure; the run must then not happen. It does not follow redirects and ignores proxy settings from the environment.

`redact(text)` replaces every value this client has fetched, including older values of rotated secrets, in these forms: as written (also with `\n` or `\r\n` line ends), base64 standard and URL-safe (also inside a longer encoded string, where a few characters at each edge can remain), percent-encoded, and JSON-escaped. Overlapping matches are masked as one.

Not caught: hex, compression, encryption and any other encoding; line-wrapped base64; double encoding; a value that is split, truncated, reordered or interleaved with other text, including single lines of a multi-line secret. Redact the whole output before truncating or chunking it.

## What it protects against

- The model or a prompt injection asking to see a credential: the agent process never holds one.
- A tool asking for a secret the policy does not give it.
- Values reaching logs, traces or the conversation by being printed plainly or in the forms above.

## What it does not protect against

- A command running with a secret in its environment can use it, write it to a file in the workspace, or transform it so that redaction misses it. What stops it leaving is the sandbox without network access, not the broker.
- Redaction is a safeguard against accidents, not against a command that means to evade it.
- The token is shared. Anyone who has it can name any tool, so it must be readable only by the tool server, never by a sandbox.
- Traffic is not encrypted, and secret files are stored as they are. Protect the network and the host.
- Values stay in the memory of the broker and of the tool server.
