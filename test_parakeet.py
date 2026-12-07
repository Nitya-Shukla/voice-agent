import time 
import soundfile as sf
import soxr
import sherpa_onnx

MODEL_PATH = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx"
TOKENS_PATH = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/tokens.txt"

print("Loading Parakeet ONNX model...")
start_init = time.time()

recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
    model=MODEL_PATH,
    tokens=TOKENS_PATH,
    num_threads=4,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="greedy_search",
)
print(f"Model loaded in {time.time() - start_init:.2f}s")

audio, sample_rate = sf.read("my_first_kokoro.wav", dtype="float32")
print(f"\nLoaded audio: {len(audio)/sample_rate:.2f}s at {sample_rate} Hz")


if sample_rate != 16000:
    print(f"Resampling {sample_rate} Hz -> 16000 Hz...")
    audio = soxr.resample(audio, sample_rate, 16000)
    sample_rate = 16000


start_infer = time.time()
stream = recognizer.create_stream()
stream.accept_waveform(sample_rate, audio)
recognizer.decode_stream(stream)
text = stream.result.text
infer_time = time.time() - start_infer
print(f"\nTranscription: '{text}'")
print(f"Transcribed in {infer_time:.3f}s!")