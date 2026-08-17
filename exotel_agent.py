import asyncio
import os
import sys
import logging
import json
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from dotenv import load_dotenv

# Pipecat framework core imports (Pipecat 1.7.0 API layout)
try:
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    from pipecat.frames.frames import (
        Frame,
        EndFrame,
        InterruptionFrame,
        TextFrame,
        UserStartedSpeakingFrame,
        UserStoppedSpeakingFrame,
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        TTSStoppedFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
        StartFrame,
        TranscriptionFrame,
        InputAudioRawFrame,
        OutputAudioRawFrame,
        AudioRawFrame,
        TTSSpeakFrame,
        MetricsFrame,
    )

    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
        LLMContext,
    )

    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams
    from pipecat.processors.audio.vad_processor import VADProcessor

    from pipecat.services.sarvam.stt import SarvamSTTService
    from pipecat.services.sarvam.tts import SarvamTTSService
    from pipecat.services.openai.llm import OpenAILLMService
    from pipecat.services.tts_service import TextAggregationMode

    from pipecat.serializers.exotel import ExotelFrameSerializer
    from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport, FastAPIWebsocketParams
except ImportError as e:
    logging.error(
        f"Failed to import required Pipecat modules: {e}\n"
        "Please ensure pipecat-ai is installed: pip install 'pipecat-ai[sarvam,openai]'"
    )
    sys.exit(1)

# Imports from voice_agent package
from voice_agent.config import (
    logger,
    SARVAM_API_KEY,
    SARVAM_SPEAKER,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL_NAME,
    WEBSOCKET_HOST,
    WEBSOCKET_PORT,
)
from voice_agent.models import GLOBAL_SESSION_STATE
from voice_agent.fsm import VoiceAgentFSM
from voice_agent.processors import (
    FSMContextProcessor,
    InterruptionHandlerProcessor,
    LLMContextTrimmerProcessor,
)
from voice_agent.metrics import PipelineMetricsTracker
from voice_agent.services import CustomSarvamSTTService

load_dotenv()

# =============================================================================
# FASTAPI APP & EXOTEL WEBSOCKET ROUTE
# =============================================================================

app = FastAPI(title="Pipecat Hindi Exotel Voice Agent")

@app.websocket("/ws/audio")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("☎️ [EXOTEL CONNECTION]: WebSocket connection accepted. Waiting for start event...")

    try:
        stream_sid = None
        call_sid = None
        
        # Exotel sends a 'connected' event first, followed by the 'start' event
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            event_type = data.get("event")
            logger.info(f"Received Exotel event: '{event_type}'")
            
            if event_type == "start":
                stream_sid = data.get("stream_sid") or data.get("streamSid")
                start_obj = data.get("start", {})
                call_sid = start_obj.get("call_sid") or start_obj.get("callSid") or data.get("call_sid") or data.get("callSid")
                logger.info(f"📞 [EXOTEL CALL STARTED]: Stream SID: {stream_sid}, Call SID: {call_sid}")
                break
            elif event_type == "connected":
                logger.info("☎️ Exotel WebSocket channel connected.")
            else:
                logger.warning(f"Unexpected initial event: '{event_type}'")
                
        if not stream_sid:
            logger.warning("No stream_sid found in start event, using fallback.")
            stream_sid = "fallback_stream_sid"
        if not call_sid:
            logger.warning("No call_sid found in start event, using fallback.")
            call_sid = "fallback_call_sid"
    except Exception as e:
        logger.error(f"Error receiving start event: {e}")
        await websocket.close()
        return

    # Configuration values matching agent.py
    INITIAL_GREETING_TEXT = "नमस्ते, मैं अनन्या, विष्णु वेंचर्स से कॉल कर रही हूँ। आपका नाम क्या है?"

    # Set up VAD
    vad_params = VADParams(
        stop_secs=0.5,
        start_secs=0.1,
        confidence=0.5,
        min_volume=0.0,
    )
    vad_analyzer = SileroVADAnalyzer(params=vad_params)
    vad_processor = VADProcessor(vad_analyzer=vad_analyzer)

    # Set up Exotel Serializer and Transport
    serializer = ExotelFrameSerializer(
        stream_sid=stream_sid,
        call_sid=call_sid,
        params=ExotelFrameSerializer.InputParams(
            exotel_sample_rate=8000,
            sample_rate=16000
        )
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
            allowed_origins=[]
        )
    )

    # Sarvam STT Service (saaras:v3)
    stt_service = CustomSarvamSTTService(
        api_key=SARVAM_API_KEY,
        settings=SarvamSTTService.Settings(
            model="saaras:v3",
            language="hi-IN",
        ),
    )

    # Voice Agent FSM & Property Matching Engine
    existing_profile = GLOBAL_SESSION_STATE.get(call_sid)
    fsm = VoiceAgentFSM(phone_number=call_sid, existing_profile=existing_profile)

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

    if GROQ_API_KEY:
        from pipecat.services.groq.llm import GroqLLMService
        llm_service = GroqLLMService(
            api_key=GROQ_API_KEY,
            settings=GroqLLMService.Settings(
                model=GROQ_MODEL_NAME,
                max_tokens=35,
            ),
        )
        logger.info(f"⚡ Using Groq LLM Service ({GROQ_MODEL_NAME})")
    else:
        llm_service = OpenAILLMService(
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            settings=OpenAILLMService.Settings(
                model=OPENROUTER_MODEL_NAME,
                max_tokens=35,
            ),
        )
        logger.info(f"⚡ Using OpenRouter LLM Service ({OPENROUTER_MODEL_NAME}) as fallback.")

    # LLM Context Aggregator Pair (fast 200ms response timeout)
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
        audio_idle_timeout=0.2,
        user_turn_stop_timeout=0.3,
    )
    context_aggregator = LLMContextAggregatorPair(context, user_params=user_aggregator_params)

    # Sarvam TTS Service (bulbul:v3)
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

    interruption_handler = InterruptionHandlerProcessor()
    fsm_processor = FSMContextProcessor(fsm, context)
    context_trimmer = LLMContextTrimmerProcessor(context, max_turns=3)
    metrics_tracker = PipelineMetricsTracker(default_llm_model=GROQ_MODEL_NAME)

    # Pipeline Topology: User Audio -> VAD -> STT -> Interruption -> FSM -> User Context -> Context Trimmer -> LLM -> TTS -> Metrics -> Output
    pipeline = Pipeline(
        [
            transport.input(),                 # Audio input stream from Exotel WebSocket
            vad_processor,                     # Voice Activity Detection
            stt_service,                       # Sarvam STT (saaras:v3)
            interruption_handler,              # Interruption/Log processor
            fsm_processor,                     # FSM State Machine + Micro-Prompt Injector (~80 tokens)
            context_aggregator.user(),         # User text context aggregator
            context_trimmer,                   # Sliding window context trimmer (System Prompt + last 3 turns)
            llm_service,                       # Groq LLM (max_tokens=35)
            tts_service,                       # Sarvam TTS (bulbul:v3)
            metrics_tracker,                   # Latency & usage logger
            transport.output(),                # Audio output stream to Exotel WebSocket
            context_aggregator.assistant(),    # Assistant text context aggregator
        ]
    )

    pipeline_params = PipelineParams(
        allow_interruptions=True,
        enable_metrics=True,
        enable_usage_metrics=True,
    )

    task = PipelineTask(
        pipeline,
        params=pipeline_params,
        idle_timeout_secs=None,
    )

    runner = PipelineRunner()

    async def send_initial_greeting():
        await asyncio.sleep(2.0)
        logger.info("📢 [ANANYA VISHNU VENTURES GREETING]: Queuing initial greeting...")
        await task.queue_frame(TTSSpeakFrame(INITIAL_GREETING_TEXT))

    asyncio.create_task(send_initial_greeting())

    try:
        await runner.run(task)
    except WebSocketDisconnect:
        logger.info("☎️ [EXOTEL DISCONNECT]: Client WebSocket disconnected.")
    except Exception as e:
        logger.error(f"Error in running Exotel pipeline runner: {e}", exc_info=True)
    finally:
        logger.info("☎️ [CALL CLOSED]: Exotel stream session completed.")


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting Exotel Voice Agent WebSocket Server on {WEBSOCKET_HOST}:{WEBSOCKET_PORT}...")
    uvicorn.run(app, host=WEBSOCKET_HOST, port=WEBSOCKET_PORT)
