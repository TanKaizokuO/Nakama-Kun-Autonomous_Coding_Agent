from __future__ import annotations

from openai import AsyncOpenAI

from nakama_kun.ai.exceptions import APIKeyNotFoundError
from nakama_kun.config.voice import VoiceSettings
from nakama_kun.voice.interfaces import BaseSpeechToText


class WhisperSTT(BaseSpeechToText):
    """Whisper Speech-to-Text transcriber using AsyncOpenAI."""

    def __init__(self, settings: VoiceSettings) -> None:
        self.settings = settings

    async def transcribe(self, file_path: str) -> str:
        """Transcribe audio file to text."""
        # 1. Resolve API key. No fallback to other keys: the endpoint is configurable,
        # so a key issued for another service could be sent to the wrong host.
        api_key = self.settings.voice_openai_api_key
        if not api_key:
            raise APIKeyNotFoundError("Transcription needs its own key: set VOICE_OPENAI_API_KEY.")

        # 2. Call OpenAI transcription API
        client = AsyncOpenAI(
            api_key=api_key.get_secret_value(),
            base_url=self.settings.voice_openai_api_base,
        )
        
        with open(file_path, "rb") as audio_file:
            response = await client.audio.transcriptions.create(
                model=self.settings.voice_whisper_model,
                file=audio_file,
            )
        
        return response.text
