import time 
import soundfile as sf
from kokoro_onnx import Kokoro

MODEL_PATH = "/home/nitya/.cache/pipecat/kokoro-onnx/kokoro-v1.0.onnx"
VOICES_PATH = "/home/nitya/.cache/pipecat/kokoro-onnx/voices-v1.0.bin"

print("Loading Kokoro ONNX model into memory...")
start_init = time.time()
kokoro = Kokoro(MODEL_PATH, VOICES_PATH)
print(f"Model loaded in {time.time() - start_init:.2f} seconds.")

text = "Hello! I am your new voice assistant powered by Kokoro, Parakeet, and Pipecat."
voice = "af_heart"
speed = 1.0

print(f"\nSynthesizing speech with voice '{voice}'...")
start_infer = time.time()

samples, sample_rate = kokoro.create(
    text=text,
    voice=voice,
    speed=speed,
    lang="en-us"
)

infer_time = time.time() - start_infer
audio_duration = len(samples) / sample_rate

print(f"Generated {audio_duration:.2f}s of audio in {infer_time:.2f}s!")
print(f"Real-Time Factor (RTF): {infer_time / audio_duration:.3f} (Lower than 1.0 means faster than real-time)")

output_file = "my_first_kokoro.wav"
sf.write(output_file, samples, sample_rate)
print(f"Saved audio to {output_file}")

  