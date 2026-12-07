import os
import sys
import time
import asyncio
import numpy as np
import sherpa_onnx
from dotenv import load_dotenv
from typing import AsyncGenerator
from loguru import logger

# Pipecat Core Frames & Processors
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.pipeline.runner import PipelineRunner
from pipecat.utils.time import time_now_iso8601

# Audio & VAD
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams

# STT (Parakeet via Sherpa-ONNX)
from pipecat.services.stt_service import SegmentedSTTService

# LLM & Context (OmniRoute / OpenAI)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_mute.base_user_mute_strategy import BaseUserMuteStrategy
from pipecat.services.openai.llm import OpenAILLMService

# TTS (Kokoro)
from pipecat.services.kokoro.tts import KokoroTTSService

load_dotenv()

# --- 1. Set Up Comprehensive File Logging ---
LOG_FILE = "voice_bot.log"
logger.remove()

logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
)

logger.add(
    LOG_FILE,
    level="DEBUG",
    rotation="20 MB",
    retention="3 days",
    enqueue=True,
    backtrace=True,
    diagnose=True,
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
)

logger.info(f"Logging initialized. All detailed logs writing to '{LOG_FILE}'.")

# --- Model Paths ---
PARAKEET_MODEL = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx"
PARAKEET_TOKENS = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/tokens.txt"

KOKORO_MODEL = "/home/nitya/.cache/pipecat/kokoro-onnx/kokoro-v1.0.onnx"
KOKORO_VOICES = "/home/nitya/.cache/pipecat/kokoro-onnx/voices-v1.0.bin"


# --- 2. Echo Prevention: Mute User While Bot Is Speaking ---
class MuteWhileBotSpeaking(BaseUserMuteStrategy):
    """Prevents speaker audio from leaking into the microphone and triggering self-interruption."""
    def __init__(self):
        super().__init__()
        self._bot_speaking = False

    async def process_frame(self, frame: Frame) -> bool:
        await super().process_frame(frame)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            logger.debug("[Echo Guard] Bot started speaking -> Muting mic input")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            logger.debug("[Echo Guard] Bot stopped speaking -> Un-muting mic input")
        return self._bot_speaking


# --- 3. Custom Parakeet STT Service ---
class SherpaParakeetSTTService(SegmentedSTTService):
    def __init__(self, model_path: str, tokens_path: str, **kwargs):
        super().__init__(sample_rate=16000, **kwargs)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
        )

    @property
    def wants_wav_segments(self) -> bool:
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not audio:
            return

        t0 = time.time()
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        audio_duration = len(samples) / 16000.0

        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        self._recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        elapsed = time.time() - t0

        logger.info(f"Parakeet transcribed {audio_duration:.2f}s in {elapsed:.3f}s: '{text}'")

        if text:
            print(f"\n[You]: {text}")
            yield TranscriptionFrame(text=text, user_id=self._user_id, timestamp=time_now_iso8601())


async def main():
    logger.info("Starting Voice Bot with Echo & Self-Interruption Protection...")

    # 1. Audio Transport
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
        )
    )

    # 2. Silero VAD
    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(stop_secs=0.6)
        )
    )

    # 3. Parakeet STT
    stt = SherpaParakeetSTTService(PARAKEET_MODEL, PARAKEET_TOKENS)

    # 4. Context & LLM with Echo-Prevention Mute Strategy
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a friendly, concise voice assistant. "
                    "Always reply in 1 or 2 short sentences. "
                    "Never use markdown, lists, bullet points, asterisks, or emojis."
                ),
            }
        ]
    )

    user_params = LLMUserAggregatorParams(
        user_mute_strategies=[MuteWhileBotSpeaking()]
    )
    context_aggregator = LLMContextAggregatorPair(context, user_params=user_params)

    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )

    # 5. Kokoro TTS
    tts = KokoroTTSService(
        model_path=KOKORO_MODEL,
        voices_path=KOKORO_VOICES,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    # 6. Pipeline Conveyor Belt
    pipeline = Pipeline([
        transport.input(),
        vad,
        stt,
        context_aggregator.user(),
        llm,
        tts,
        transport.output(),
        context_aggregator.assistant(),
    ])

    task = PipelineTask(pipeline)
    runner = PipelineRunner()

    print("\n" + "=" * 60)
    print(">>> VOICE BOT IS LIVE (With Anti-Echo Protection) <<<")
    print(">>> Speak into your mic (e.g. 'Hello, who are you?')")
    print(">>> Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    try:
        await runner.run(task)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Clean shutdown initiated.")


if __name__ == "__main__":
    asyncio.run(main())
