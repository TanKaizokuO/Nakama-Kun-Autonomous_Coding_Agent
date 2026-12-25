"""Read a secret that is given either directly or as the path of a file."""

from pathlib import Path

from pydantic import SecretStr


def resolve_secret(value: SecretStr | None, file: str | None, name: str) -> SecretStr:
    """The secret called *name* in error messages; the file wins when both are set.

    Raises ValueError when there is none, so a caller never runs with an empty secret.
    """
    if file:
        try:
            text = Path(file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"cannot read {name}_FILE: {type(error).__name__}") from None
    else:
        text = value.get_secret_value().strip() if value else ""
    if not text:
        raise ValueError(f"{name} or {name}_FILE is required and must not be empty")
    return SecretStr(text)
