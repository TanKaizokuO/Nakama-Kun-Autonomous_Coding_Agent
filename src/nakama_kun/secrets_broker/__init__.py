"""Secrets broker: hands a tool a named secret for the duration of one run.

Only the client is exported here, so importing it does not load the server.
"""

from nakama_kun.secrets_broker.client import SecretsClient, SecretsUnavailable

__all__ = ["SecretsClient", "SecretsUnavailable"]
