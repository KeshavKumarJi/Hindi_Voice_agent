import os
import sys
import asyncio
from voice_agent.config import (
    logger,
    SARVAM_API_KEY,
    SARVAM_SPEAKER,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL_NAME,
    INPUT_DEVICE_INDEX,
    OUTPUT_DEVICE_INDEX,
)
from voice_agent.monkeypatches import apply_monkeypatches
from voice_agent.models import GLOBAL_SESSION_STATE
from voice_agent.fsm import VoiceAgentFSM
from voice_agent.processors import (
    FSMContextProcessor,
    InterruptionHandlerProcessor,
    LLMContextTrimmerProcessor,
)
from voice_agent.metrics import PipelineMetricsTracker
from voice_agent.services import CustomSarvamSTTService

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    LLMContext,
)
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.frames.frames import TTSSpeakFrame

async def main():
    """
    Main asynchronous initialization loop for the Pipecat Low-Latency Voice Agent.
    """
    # Apply diagnostics monkeypatches
    apply_monkeypatches()

    llm_model_name = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
    logger.info("Initializing Low-Latency Hindi/Hinglish Voice Agent Pipeline...")
    logger.info("Direct Local System Audio active (Microphone In -> Speaker Out).")
    logger.info(f"Using Direct Groq LLM API (Model: {llm_model_name})")
    logger.info("Silero VAD stop_secs configured to: 0.5s")
    logger.info(f"Sarvam STT model: saaras:v3 (hi-IN) | TTS model: bulbul:v3 (hi-IN) | Speaker: {SARVAM_SPEAKER}")

    if not SARVAM_API_KEY:
        logger.warning(
            "SARVAM_API_KEY environment variable is not set. "
            "Please configure SARVAM_API_KEY in your .env file."
        )

    # -------------------------------------------------------------------------
    # 1. Local Silero VAD (Voice Activity Detection) Configuration
    # -------------------------------------------------------------------------
    vad_params = VADParams(
        stop_secs=0.5,       # 500ms silence threshold for turn detection (safer for speech gaps)
        start_secs=0.25,     # 250ms start threshold to filter out quick transients/sharp noises
        confidence=0.5,      # Standard confidence threshold to ensure voice is captured
        min_volume=0.0,      # Disable floor noise filter to capture all speech levels
    )
    vad_analyzer = SileroVADAnalyzer(params=vad_params)

    # -------------------------------------------------------------------------
    # 2. Local Audio Transport (Direct System Microphone & Speaker Audio)
    # -------------------------------------------------------------------------
    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=vad_analyzer,
            input_device_index=INPUT_DEVICE_INDEX,
            output_device_index=OUTPUT_DEVICE_INDEX,
        )
    )

    # -------------------------------------------------------------------------
    # 3. Sarvam AI STT Service (saaras:v3)
    # -------------------------------------------------------------------------
    stt_service = CustomSarvamSTTService(
        api_key=SARVAM_API_KEY,
        settings=SarvamSTTService.Settings(
            model="saaras:v3",
            language="hi-IN",
        ),
    )

    # -------------------------------------------------------------------------
    # 4. LLM Service (Direct Groq / OpenRouter Routing)
    # -------------------------------------------------------------------------
    phone_number = "+919999999999"
    existing_profile = GLOBAL_SESSION_STATE.get(phone_number)
    fsm = VoiceAgentFSM(phone_number=phone_number, existing_profile=existing_profile)

    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

    def mask_key(key: str) -> str:
        if not key:
            return "MISSING"
        if len(key) <= 8:
            return "PRESENT (Too short to mask)"
        return f"{key[:4]}...{key[-4:]}"

    logger.info("🔑 [LLM ROUTING DIAGNOSTIC STARTUP LOG]:")
    logger.info(f"  • GROQ_API_KEY presence: {mask_key(GROQ_API_KEY)}")
    logger.info(f"  • OPENROUTER_API_KEY presence: {mask_key(OPENROUTER_API_KEY)}")

    # Custom OpenRouter LLM Service to pin provider to Groq and log it (Business Constraint)
    class OpenRouterGroqLLMService(OpenAILLMService):
        async def get_chat_completions(self, context):
            stream = await super().get_chat_completions(context)
            async def logged_stream():
                logged_provider = False
                async for chunk in stream:
                    if not logged_provider:
                        provider = getattr(chunk, "provider", None) or (chunk.model_extra.get("provider") if chunk.model_extra else None)
                        if provider:
                            logger.info(f"🧠 [OPENROUTER PROVIDER]: Response served by provider: {provider}")
                            logged_provider = True
                    yield chunk
            return logged_stream()

    # Instantiate OpenRouter with explicitly pinned Groq routing to prevent slow fallback latency
    llm_service = OpenRouterGroqLLMService(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        settings=OpenAILLMService.Settings(
            model=OPENROUTER_MODEL_NAME,
            max_tokens=35,
            extra={
                "extra_body": {
                    "provider": {
                        "order": ["Groq"],
                        "allow_fallbacks": False
                    }
                }
            }
        ),
    )
    logger.info(f"⚡ Using OpenRouter LLM Service ({OPENROUTER_MODEL_NAME}) with pinned Groq provider.")

    INITIAL_GREETING_TEXT = "नमस्ते, मैं अनन्या, विष्णु वेंचर्स से कॉल कर रही हूँ। आपका नाम क्या है?"

    # Context Aggregator Pair configured for ultra-low latency turn completion (200ms)
    state_str = (
        f"STATE: Name={fsm.data.user_name or 'Unknown'}, "
        f"BHK={fsm.data.bhk_preference or 'None'}, "
        f"Budget={fsm.data.budget_range or 'None'}, "
        f"Booking={fsm.data.visit_day or 'None'} {fsm.data.visit_time or 'None'}"
    )
    context = LLMContext(
        messages=[
            {"role": "system", "content": f"{fsm.get_active_micro_prompt()}\n{state_str}"},
        ]
    )
    user_aggregator_params = LLMUserAggregatorParams(
        audio_idle_timeout=0.2,      # Trigger LLM inference 200ms after user silence
        user_turn_stop_timeout=0.3,  # Fast 300ms turn-stop threshold (reduces 2-second silence lag)
    )
    context_aggregator = LLMContextAggregatorPair(context, user_params=user_aggregator_params)

    # -------------------------------------------------------------------------
    # 5. Sarvam AI TTS Service (bulbul:v3)
    # -------------------------------------------------------------------------
    tts_service = SarvamTTSService(
        api_key=SARVAM_API_KEY,
        settings=SarvamTTSService.Settings(
            model="bulbul:v3",
            voice=SARVAM_SPEAKER,
            language="hi-IN",
            pace=1.1,
        ),
        text_aggregation_mode=TextAggregationMode.SENTENCE,
    )

    # Interruption handler, FSM processor, context trimmer & pipeline metrics tracker instances
    interruption_handler = InterruptionHandlerProcessor()
    fsm_processor = FSMContextProcessor(fsm, context)
    context_trimmer = LLMContextTrimmerProcessor(context, max_turns=3)
    metrics_tracker = PipelineMetricsTracker(default_llm_model=llm_model_name)

    # -------------------------------------------------------------------------
    # 6. Pipeline Topology Assembly
    # -------------------------------------------------------------------------
    pipeline = Pipeline(
        [
            transport.input(),                 # Audio input stream from microphone
            stt_service,                       # Sarvam saaras:v3 STT
            interruption_handler,              # Barge-in InterruptionFrame processor
            fsm_processor,                     # FSM State Machine & Dynamic Micro-Prompt Injector (~80 tokens)
            context_aggregator.user(),         # Aggregates transcribed speech into LLM context
            context_trimmer,                   # Sliding window context trimmer (System Prompt + last 3 turns)
            llm_service,                       # Groq / OpenRouter LLM inference
            tts_service,                       # Sarvam bulbul:v3 TTS
            metrics_tracker,                   # Latency, Token consumption & Context Window stats tracker
            transport.output(),                # Audio output stream to speaker
            context_aggregator.assistant(),    # Aggregates generated response into LLM context
        ]
    )

    # -------------------------------------------------------------------------
    # 7. Pipeline Task & Execution Loop
    # -------------------------------------------------------------------------
    pipeline_params = PipelineParams(
        allow_interruptions=True,              # Native Pipecat interruption handling
        enable_metrics=True,                   # Latency and frame metrics collection
        enable_usage_metrics=True,             # Token and character usage metrics collection
    )

    task = PipelineTask(
        pipeline,
        params=pipeline_params,
        idle_timeout_secs=None,                # Disable automatic shutdown after idle silence
    )
    fsm_processor.set_task(task)

    runner = PipelineRunner()
    logger.info("Pipeline initialized successfully.")

    async def send_initial_greeting():
        await asyncio.sleep(2.0)
        logger.info("📢 [ANANYA VISHNU VENTURES GREETING]: Speaking STATE 0 call start out loud...")
        await task.queue_frame(
            TTSSpeakFrame(INITIAL_GREETING_TEXT)
        )

    def handle_greeting_done(task):
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"❌ [UNHANDLED EXCEPTION in send_initial_greeting task]: {e}", exc_info=True)

    t = asyncio.create_task(send_initial_greeting())
    t.add_done_callback(handle_greeting_done)

    try:
        await runner.run(task)
    except asyncio.CancelledError:
        logger.info("Pipeline task cancelled gracefully.")
    except Exception as e:
        logger.error(f"Pipeline runtime error: {e}", exc_info=True)
    finally:
        logger.info("Pipeline runner shut down completed.")
