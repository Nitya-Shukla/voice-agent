import asyncio
from pipecat.frames.frames import TTSSpeakFrame, EndFrame
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.pipeline.runner import PipelineRunner

MODEL_PATH = "/home/nitya/.cache/pipecat/kokoro-onnx/kokoro-v1.0.onnx"
VOICES_PATH = "/home/nitya/.cache/pipecat/kokoro-onnx/voices-v1.0.bin"

async def main():
    print("1. Initializing Local Audio Transport (Speaker output)...")
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
        )
    )

    print("2. Initializing Kokoro TTS Service...")
    tts = KokoroTTSService(
        model_path=MODEL_PATH,
        voices_path=VOICES_PATH,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    print("3. Building the Output Pipeline...")
    pipeline = Pipeline([
        tts,
        transport.output(),
    ])

    task = PipelineTask(pipeline)

    print("4. Queueing TTSSpeakFrame...")
    # TTSSpeakFrame tells Pipecat to speak the entire message and wait for playback to complete!
    await task.queue_frames([
        TTSSpeakFrame(text="Hello! I am now speaking to you live through the Pipecat pipeline."),
        EndFrame(),
    ])

    print("5. Running pipeline...")
    runner = PipelineRunner()
    await runner.run(task)
    print("Done!")

if __name__ == "__main__":
    asyncio.run(main())