import asyncio
from pipecat.frames.frames import Frame, TextFrame, EndFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineWorker
from pipecat.pipeline.runner import PipelineRunner

class ShoutProcessor(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame):
            loud_text = frame.text.upper()
            print(f"[ShoutProcessor] Transforming '{frame.text}' -> '{loud_text}'")
            await self.push_frame(TextFrame(text=loud_text), direction)

        else:
            await self.push_frame(frame, direction)


class PrinterProcessor(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame):
            print(f"[PrinterProcessor]  Final Output: {frame.text}")

        await self.push_frame(frame, direction)

async def main():
    shouter = ShoutProcessor()
    printer = PrinterProcessor()

    pipeline = Pipeline([shouter, printer])

    task = PipelineWorker(pipeline)

    await task.queue_frames([
        TextFrame(text="hello pipecat"),
        TextFrame(text="frames are awesome"),
        EndFrame(),
    ])

    runner = PipelineRunner()
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())