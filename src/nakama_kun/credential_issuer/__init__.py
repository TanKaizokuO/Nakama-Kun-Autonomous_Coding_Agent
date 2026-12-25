"""The credential issuer: one short-lived gateway credential per agent task.

A small HTTP service that runs apart from the agent (``python -m
nakama_kun.credential_issuer``) and is the only Nakama process with the gateway's
management key. The agent asks it for a lease when a task starts, sends heartbeats
while the task runs and ends the lease afterwards. A lease without heartbeats, for
example after a crash, is ended by the issuer.

A service, not a supervisor that starts the agent: the web app and the Telegram bot
run many tasks in one long-lived process, and a parent with the key would share the
user, the container and so the ``/proc`` of the agent.

What a compromised agent can get here is bounded by the issuer's own policy: only
listed models and tools, for a fixed time, in a limited number of leases.
"""
