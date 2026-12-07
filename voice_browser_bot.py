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

# LLM, Context & Tools
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_mute.base_user_mute_strategy import BaseUserMuteStrategy
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

# TTS (Kokoro)
from pipecat.services.kokoro.tts import KokoroTTSService

# Automation modules
import sheet_sync
from recruiter_finder import RecruiterFinder
from email_enricher import EmailEnricher
from sheet_formatter import format_google_sheet

load_dotenv()

# --- 1. Set Up Non-Blocking Telemetry Logging ---
LOG_FILE = "voice_browser_bot.log"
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

# --- Model Paths ---
PARAKEET_MODEL = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx"
PARAKEET_TOKENS = "/home/nitya/.cache/pipecat/sherpa-parakeet/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/tokens.txt"

KOKORO_MODEL = "/home/nitya/.cache/pipecat/kokoro-onnx/kokoro-v1.0.onnx"
KOKORO_VOICES = "/home/nitya/.cache/pipecat/kokoro-onnx/voices-v1.0.bin"

# Global browser finder and email enricher instances
finder = RecruiterFinder(headless=False)
enricher = EmailEnricher()


# --- 2. Echo Prevention Guard ---
class MuteWhileBotSpeaking(BaseUserMuteStrategy):
    """Mutes mic while bot speaks to prevent self-interruption."""
    def __init__(self):
        super().__init__()
        self._bot_speaking = False

    async def process_frame(self, frame: Frame) -> bool:
        await super().process_frame(frame)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            logger.debug("[Echo Guard] Bot speaking -> Mic muted")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            logger.debug("[Echo Guard] Bot stopped -> Mic unmuted")
        return self._bot_speaking


# --- 3. Parakeet STT (Sherpa-ONNX, capped at 2 CPU threads) ---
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

        logger.info(f"STT ({audio_duration:.2f}s in {elapsed:.3f}s): '{text}'")

        if text:
            print(f"\n[You]: {text}")
            yield TranscriptionFrame(text=text, user_id=self._user_id, timestamp=time_now_iso8601())


# --- 4. Browser Automation Tool Handlers ---

async def handle_list_companies(params: FunctionCallParams):
    """Retrieves list of companies from Google Sheet."""
    logger.info("Executing tool: list_companies")
    try:
        companies = await sheet_sync.get_companies()
        names = [c["name"] for c in companies]
        logger.info(f"Retrieved companies: {names}")
        await params.result_callback({
            "status": "success",
            "companies": names,
            "total": len(names),
        })
    except Exception as e:
        logger.error(f"Error listing companies: {e}")
        await params.result_callback({"status": "error", "message": str(e)})


async def handle_find_recruiters(params: FunctionCallParams):
    """Automates headed browser to find recruiters on LinkedIn and syncs to sheet."""
    company_name = params.arguments.get("company_name", "").strip()
    logger.info(f"Executing tool: find_recruiters for '{company_name}'")

    try:
        # Find matching company LinkedIn from Google Sheet
        companies = await sheet_sync.get_companies()
        target = None
        for c in companies:
            if c["name"].lower() == company_name.lower():
                target = c
                break

        if not target:
            # Fallback to fuzzy match
            for c in companies:
                if company_name.lower() in c["name"].lower() or c["name"].lower() in company_name.lower():
                    target = c
                    break

        if not target:
            await params.result_callback({
                "status": "not_found",
                "message": f"Company '{company_name}' was not found in the Google Sheet.",
            })
            return

        # Execute browser automation
        results = await finder.find_recruiters(
            company_name=target["name"],
            company_linkedin=target["linkedin"],
            max_to_add=2,
            auto_sync_sheet=True,
        )

        if not results:
            await params.result_callback({
                "status": "success",
                "message": f"Searched LinkedIn for {target['name']}, but no new recruiters or engineers were found beyond those already recorded.",
                "found_count": 0,
            })
        else:
            descriptions = [f"{r['people']} ({r['role']})" for r in results]
            categories = list(set(r.get("category", "Recruiter") for r in results))
            cat_desc = "recruiter(s)" if "Recruiter" in categories and len(categories) == 1 else "engineer(s)/contact(s)"
            await params.result_callback({
                "status": "success",
                "company": target["name"],
                "new_contacts": descriptions,
                "found_count": len(results),
                "message": f"Found and added {len(results)} {cat_desc} for {target['name']}: {', '.join(descriptions)}. Updated your Google Sheet.",
            })

    except Exception as e:
        logger.error(f"Error finding recruiters: {e}")
        await params.result_callback({"status": "error", "message": str(e)})


async def handle_enrich_missing_emails(params: FunctionCallParams):
    """Finds and verifies emails for contacts whose email is missing in the Google Sheet."""
    logger.info("Executing tool: enrich_missing_emails")
    try:
        results = await enricher.enrich_missing_emails(max_contacts=3)
        if not results:
            await params.result_callback({
                "status": "success",
                "message": "All contacts in your sheet already have emails, or no new emails could be verified.",
            })
        else:
            synced_count = sum(1 for r in results if r.get("synced"))
            summary = [f"{r['people']} at {r['company']} ({r['email']})" for r in results]

            if synced_count == len(results):
                msg = f"Found and verified {len(results)} email(s): {', '.join(summary)}. Updated your Google Sheet."
            elif synced_count > 0:
                msg = f"Found and verified {len(results)} email(s). Updated {synced_count} row(s) in your Google Sheet."
            else:
                msg = f"Found and verified {len(results)} email(s): {', '.join(summary)}. However, your Google Sheet webhook returned 'unknown_action'. Please deploy the updated Apps Script code so changes can be written."

            await params.result_callback({
                "status": "success",
                "enriched_count": len(results),
                "synced_count": synced_count,
                "results": summary,
                "message": msg,
            })
    except Exception as e:
        logger.error(f"Error enriching missing emails: {e}")
        await params.result_callback({"status": "error", "message": str(e)})


async def handle_format_sheet(params: FunctionCallParams):
    """Formats and groups all rows in the Google Sheet by company without repeating company names."""
    logger.info("Executing tool: format_sheet")
    try:
        res = await format_google_sheet()
        await params.result_callback(res)
    except Exception as e:
        logger.error(f"Error formatting sheet: {e}")
        await params.result_callback({"status": "error", "message": str(e)})


# --- 5. Main Application ---

async def main():
    logger.info("Starting Voice Bot with Real-Time Browser Automation...")

    # Audio Transport
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
        )
    )

    # VAD & STT
    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(stop_secs=0.6)
        )
    )
    stt = SherpaParakeetSTTService(PARAKEET_MODEL, PARAKEET_TOKENS)

    # Tool Schemas for LLM
    tools = [
        FunctionSchema(
            name="list_companies",
            description="Returns the names of all companies tracked in the user's Google Sheet.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="find_recruiters",
            description="Opens the visible browser, searches LinkedIn for recruiters (or falls back to AI engineers, full stack engineers, or backend engineers if recruiters are unavailable) at a specific company, extracts their details, and adds them to the Google Sheet.",
            properties={
                "company_name": {
                    "type": "string",
                    "description": "Name of the company, e.g. Flexiple, DwellFi",
                }
            },
            required=["company_name"],
        ),
        FunctionSchema(
            name="enrich_missing_emails",
            description="Finds and verifies professional corporate emails for contacts in the Google Sheet whose email is missing or 'Not Found', and updates the sheet.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="format_sheet",
            description="Reorganizes and formats the Google Sheet so all rows are neatly grouped under their company, with the company name shown only on the first row.",
            properties={},
            required=[],
        ),
    ]

    # Context & System Prompt
    system_prompt = (
        "You are an intelligent voice assistant that can control a live web browser and update the user's Google Sheet.\n"
        "When the user asks about tracked companies, use the list_companies tool.\n"
        "When the user asks to find or scrape recruiters for a company (e.g. 'find recruiters for DwellFi'), use the find_recruiters tool.\n"
        "When the user asks to find, enrich, or verify missing emails (e.g. 'find missing emails' or 'verify emails'), use the enrich_missing_emails tool.\n"
        "When the user asks to format, clean up, or organize the Google Sheet (e.g. 'format the sheet' or 'clean the layout'), use the format_sheet tool.\n"
        "Always reply in 1 or 2 concise, conversational spoken sentences. Never use markdown, bullet points, asterisks, or URLs."
    )

    context = LLMContext(
        messages=[{"role": "system", "content": system_prompt}],
        tools=tools,
    )

    user_params = LLMUserAggregatorParams(
        user_mute_strategies=[MuteWhileBotSpeaking()]
    )
    context_aggregator = LLMContextAggregatorPair(context, user_params=user_params)

    # LLM Service with Tool Registration
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("OPENAI_MODEL", "combo/smart-fallback"),
    )

    # Register tool handlers with 180s allowance and immunity to interruptions
    llm.register_function("list_companies", handle_list_companies, timeout_secs=15.0)
    llm.register_function(
        "find_recruiters",
        handle_find_recruiters,
        cancel_on_interruption=False,
        timeout_secs=180.0,
    )
    llm.register_function(
        "enrich_missing_emails",
        handle_enrich_missing_emails,
        cancel_on_interruption=False,
        timeout_secs=90.0,
    )
    llm.register_function(
        "format_sheet",
        handle_format_sheet,
        cancel_on_interruption=False,
        timeout_secs=30.0,
    )

    # Kokoro TTS
    tts = KokoroTTSService(
        model_path=KOKORO_MODEL,
        voices_path=KOKORO_VOICES,
        settings=KokoroTTSService.Settings(voice="af_heart"),
    )

    # Pipeline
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

    print("\n" + "=" * 65)
    print(">>> VOICE BOT WITH LIVE BROWSER AUTOMATION IS READY <<<")
    print("Commands you can speak into your microphone:")
    print("  • 'What companies are in my sheet?'")
    print("  • 'Find recruiters for Flexiple'")
    print("  • 'Find recruiters for DwellFi'")
    print("  • 'Find missing emails'")
    print("  • 'Format my sheet'")
    print("=" * 65 + "\n")

    try:
        await runner.run(task)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Shutdown initiated.")
    finally:
        await finder.close()


if __name__ == "__main__":
    asyncio.run(main())
