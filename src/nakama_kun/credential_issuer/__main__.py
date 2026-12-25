"""``python -m nakama_kun.credential_issuer``"""

import sys

import uvicorn
from pydantic import ValidationError

from nakama_kun.credential_issuer.app import create_app
from nakama_kun.credential_issuer.config import IssuerSettings


def main() -> None:
    try:
        settings = IssuerSettings()  # type: ignore[call-arg]  # read from the environment
        app = create_app(settings)
    except ValidationError as error:
        # Names and reasons only: the default text repeats the values.
        problems = [f"{item['loc'][0]}: {item['msg']}" for item in error.errors()]
        sys.exit("credential issuer: " + "; ".join(problems))
    except ValueError as error:
        sys.exit(f"credential issuer: {error}")
    uvicorn.run(app, host=settings.host, port=settings.port, access_log=False)


if __name__ == "__main__":
    main()
