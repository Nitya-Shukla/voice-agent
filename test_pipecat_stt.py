import asyncio
import numpy as np
import sherpa_onnx
from typing import AsyncGenerator

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.pipeline.runner import PipelineRunner
from pipecat.utils.time import time_now_iso8601

# Paths to your local Parakeet ONNX model
MODEL_PATH = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx"
TOKENS_PATH = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/tokens.txt"


# 1. Custom STT Service wrapping Sherpa-ONNX Parakeet
class SherpaParakeetSTTService(SegmentedSTTService):
    def __init__(self, model_path: str, tokens_path: str, **kwargs):
        super().__init__(sample_rate=16000, **kwargs)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=4,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
        )

    @property
    def wants_wav_segments(self) -> bool:
        # False = we receive raw 16-bit PCM bytes directly, not a WAV file header
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not audio:
            return
        # Convert raw 16-bit PCM integer samples to normalized float32 (-1.0 to 1.0)
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0

        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        self._recognizer.decode_stream(stream)
        text = stream.result.text.strip()

        if text:
            # Emit a TranscriptionFrame downstream!
            yield TranscriptionFrame(text=text, user_id=self._user_id, timestamp=time_now_iso8601())


# 2. Simple processor to print transcriptions as they arrive
class TranscriptPrinter(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            print(f"\n[Transcribed User]: {frame.text}\n")

        await self.push_frame(frame, direction)


async def main():
    print("1. Setting up Microphone Transport (16 kHz)...")
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
        )
    )

    print("2. Initializing Silero VAD...")
    # stop_secs=0.6 means 600ms of silence signals 'user is done talking'
    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(stop_secs=0.6)
        )
    )

    print("3. Initializing Parakeet STT...")
    stt = SherpaParakeetSTTService(MODEL_PATH, TOKENS_PATH)

    printer = TranscriptPrinter()

    print("4. Building Input Pipeline...")
    pipeline = Pipeline([
        transport.input(),  # Captures mic audio
        vad,                # Emits speech start/stop frames
        stt,                # Transcribes buffered speech
        printer,            # Prints text
    ])

    task = PipelineTask(pipeline)
    runner = PipelineRunner()

    print("\n>>> Pipeline running! Speak into your microphone (Press Ctrl+C to stop)... <<<\n")
    try:
        await runner.run(task)
    except (asyncio.CancelledError, KeyboardInterrupt):
        print("\nStopping...")


if __name__ == "__main__":
    asyncio.run(main())
