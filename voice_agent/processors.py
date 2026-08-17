import asyncio
from typing import Optional
from voice_agent.config import logger
from voice_agent.models import CallStep, GLOBAL_SESSION_STATE
from voice_agent.fsm import VoiceAgentFSM, normalize_phonetics
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_response_universal import LLMContext
from pipecat.frames.frames import (
    Frame,
    EndFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TTSStoppedFrame,
    TTSSpeakFrame,
    TextFrame,
    InputAudioRawFrame,
)

class FSMContextProcessor(FrameProcessor):
    """
    Intercepts TranscriptionFrame, updates VoiceAgentFSM, and injects active micro-prompt (~40 tokens) into LLMContext.
    Includes silence detection, re-prompt nudges, and timeout hangups.
    """
    def __init__(self, fsm: VoiceAgentFSM, context: LLMContext):
        super().__init__()
        self.fsm = fsm
        self.context = context
        self._task: Optional[PipelineTask] = None
        
        # Idle/Silence Timeout parameters and state tracking
        self._is_bot_speaking: bool = False
        self._nudge_count: int = 0
        self._hanging_up: bool = False
        self._silence_limit_secs: float = 8.0  # User silence threshold
        self._max_nudges: int = 2
        self._timer_task: Optional[asyncio.Task] = None

        # VAD downstream guard tracking
        self._user_speaking: bool = False
        self._speech_started_timestamp: Optional[float] = None
        self._has_valid_transcription: bool = False

    def set_task(self, task: PipelineTask):
        self._task = task

    def _start_timer(self):
        self._cancel_timer()
        if not self._is_bot_speaking and not self._hanging_up:
            def handle_done(task):
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.error(f"❌ [UNHANDLED EXCEPTION in silence timer task]: {e}", exc_info=True)

            self._timer_task = asyncio.create_task(self._timer_expiry_loop())
            self._timer_task.add_done_callback(handle_done)
            logger.info("⏳ [SILENCE TIMER]: Started user silence timer for 8s.")

    def _cancel_timer(self):
        if self._timer_task:
            self._timer_task.cancel()
            self._timer_task = None
            logger.info("⏳ [SILENCE TIMER]: Cancelled user silence timer.")

    async def _timer_expiry_loop(self):
        try:
            await asyncio.sleep(self._silence_limit_secs)
            await self._handle_silence_timeout()
        except asyncio.CancelledError:
            pass

    async def _handle_silence_timeout(self):
        logger.info(f"⏳ [SILENCE TIMEOUT] User silent for {self._silence_limit_secs}s. Nudge count: {self._nudge_count}/{self._max_nudges}")
        if self._nudge_count < self._max_nudges:
            self._nudge_count += 1
            
            # Select state-appropriate reprompt in Hindi
            reprompt = "क्या आप वहाँ हैं?"
            if self.fsm.step == CallStep.GREETING_AND_NAME:
                reprompt = "क्या आप सुन पा रहे हैं? आपका नाम क्या है?"
            elif self.fsm.step == CallStep.ASK_INTEREST:
                reprompt = "क्या आप हैदराबाद में फ्लैट देख रहे हैं?"
            elif self.fsm.step == CallStep.FLEXIBLE_SITE_VISIT:
                reprompt = "क्या आप साइट विजिट के लिए कोई दिन या समय बताना चाहेंगे?"
            elif self.fsm.step == CallStep.FINAL_RECONFIRMATION:
                reprompt = "क्या ये डिटेल्स सही हैं?"
            elif self.fsm.step == CallStep.OFFER_ACCOUNT_CREATION:
                reprompt = "क्या हम आपके लिए एक फ्री अकाउंट बना सकते हैं?"
            
            logger.info(f"🤖 [SILENCE NUDGE]: Queueing nudge: '{reprompt}'")
            self._is_bot_speaking = True
            if self._task:
                await self._task.queue_frame(TTSSpeakFrame(reprompt))
            else:
                logger.warning("FSMContextProcessor task not set; falling back to push_frame downstream.")
                await self.push_frame(TTSSpeakFrame(reprompt), FrameDirection.DOWNSTREAM)
        else:
            logger.info("🛑 [SILENCE LIMIT REACHED]: Max nudges reached. Gracefully ending the call...")
            self._hanging_up = True
            goodbye_msg = "चूँकि आपकी तरफ से कोई जवाब नहीं मिल रहा है, इसलिए मैं यह कॉल यहीं समाप्त कर रही हूँ। आपका दिन शुभ हो!"
            self._is_bot_speaking = True
            if self._task:
                await self._task.queue_frame(TTSSpeakFrame(goodbye_msg))
            else:
                logger.warning("FSMContextProcessor task not set; falling back to push_frame downstream.")
                await self.push_frame(TTSSpeakFrame(goodbye_msg), FrameDirection.DOWNSTREAM)

    async def cleanup(self):
        self._cancel_timer()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # Manage silence detection timers and states
        if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            self._user_speaking = True
            self._speech_started_timestamp = asyncio.get_event_loop().time()
            self._has_valid_transcription = False
            self._nudge_count = 0
            self._cancel_timer()
            
        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            self._user_speaking = False
            if not self._has_valid_transcription:
                logger.info("⚠️ [FALSE VAD TRIGGER]: noise detected (stopped), no valid transcript, resuming silence timer")
                self._start_timer()
            self._has_valid_transcription = False
            
        elif isinstance(frame, TranscriptionFrame):
            if frame.text:
                frame.text = normalize_phonetics(frame.text)
            # Parse metrics
            text_clean = frame.text.strip() if frame.text else ""
            is_empty_or_near_empty = (not text_clean) or (len(text_clean) <= 2 and not text_clean.isalnum())
            
            audio_dur = 0.0
            if isinstance(frame.result, dict):
                data = frame.result.get("data", {})
                if isinstance(data, dict):
                    metrics = data.get("metrics", {})
                    if isinstance(metrics, dict):
                        audio_dur = float(metrics.get("audio_duration", 0.0))
            
            is_valid = True
            reason = ""
            if is_empty_or_near_empty:
                is_valid = False
                reason = "empty or near-empty text"
            elif audio_dur > 0.0 and audio_dur < 0.4:
                is_valid = False
                reason = f"audio duration too short ({audio_dur:.2f}s < 0.4s)"
                
            if not is_valid:
                logger.info(f"⚠️ [FALSE VAD TRIGGER]: noise detected ({reason}), no valid transcript, resuming silence timer")
                self._nudge_count = 0
                self._has_valid_transcription = False
                self._start_timer()
                # Do not propagate the false positive frame downstream
                return
            else:
                self._has_valid_transcription = True
                self._nudge_count = 0
                self._cancel_timer()

        elif isinstance(frame, (BotStartedSpeakingFrame, TTSSpeakFrame)):
            self._is_bot_speaking = True
            self._cancel_timer()
            
        elif isinstance(frame, (BotStoppedSpeakingFrame, TTSStoppedFrame)):
            self._is_bot_speaking = False
            if self._hanging_up:
                logger.info("🛑 [SILENCE TIMEOUT]: Speech finished, hanging up call by pushing EndFrame downstream.")
                await self.push_frame(EndFrame(), FrameDirection.DOWNSTREAM)
                await super().process_frame(frame, direction)
                return
            else:
                self._start_timer()

        await super().process_frame(frame, direction)
        
        if isinstance(frame, TranscriptionFrame) and frame.text and frame.text.strip():
            user_text = frame.text.strip()

            # 1. Deterministic Fast-Path response check
            fast_path = self.fsm.get_fast_path_response(user_text, self.fsm.step)
            if fast_path:
                response_text, next_step = fast_path
                self.fsm.step = next_step
                
                # Fetch history and limit to last 10 messages (5 turns)
                messages = self.context.get_messages() if hasattr(self.context, "get_messages") else getattr(self.context, "messages", [])
                non_sys = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]
                if len(non_sys) > 10:
                    non_sys = non_sys[-10:]
                
                # Append user query to context history (assistant text is appended by TTS/aggregator downstream)
                non_sys.append({"role": "user", "content": user_text})
                
                # Dynamic system rules with structured state injection
                micro_prompt = self.fsm.get_active_micro_prompt()
                state_str = (
                     f"STATE: Name={self.fsm.data.user_name or 'Unknown'}, "
                     f"BHK={self.fsm.data.bhk_preference or 'None'}, "
                     f"Budget={self.fsm.data.budget_range or 'None'}, "
                     f"Booking={self.fsm.data.visit_day or 'None'} {self.fsm.data.visit_time or 'None'}"
                )
                new_sys = {"role": "system", "content": f"{micro_prompt}\n{state_str}"}
                
                if hasattr(self.context, "set_messages"):
                     self.context.set_messages([new_sys] + non_sys)
                else:
                     self.context.messages[:] = [new_sys] + non_sys
                
                # Update global in-memory session map
                GLOBAL_SESSION_STATE[self.fsm.data.phone_number] = self.fsm.data
                
                logger.info(f"⚡ [FAST-PATH TRIGGERED] Step: {self.fsm.step.name} -> response: {response_text}")
                
                # Push direct text frame downstream to TTS, bypassing LLM completion
                await self.push_frame(TextFrame(response_text), direction)
                return  # Block the TranscriptionFrame from going downstream to prevent LLM execution
                
            # 2. General LLM Pipeline Execution (Complex / Ambiguous Turns)
            intent, slots = self.fsm.extract_slots_and_intent(user_text)
            self.fsm.transition(user_text, intent, slots)
            
            # Update global in-memory session map
            GLOBAL_SESSION_STATE[self.fsm.data.phone_number] = self.fsm.data

            micro_prompt = self.fsm.get_active_micro_prompt()
            state_str = (
                f"STATE: Name={self.fsm.data.user_name or 'Unknown'}, "
                f"BHK={self.fsm.data.bhk_preference or 'None'}, "
                f"Budget={self.fsm.data.budget_range or 'None'}, "
                f"Booking={self.fsm.data.visit_day or 'None'} {self.fsm.data.visit_time or 'None'}"
                )
            new_sys = {"role": "system", "content": f"{micro_prompt}\n{state_str}"}

            messages = self.context.get_messages() if hasattr(self.context, "get_messages") else getattr(self.context, "messages", [])
            non_sys = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]
            
            # Limit history to last 10 messages (5 turns)
            if len(non_sys) > 10:
                non_sys = non_sys[-10:]
                
            if hasattr(self.context, "set_messages"):
                self.context.set_messages([new_sys] + non_sys)
            else:
                self.context.messages[:] = [new_sys] + non_sys

            logger.info(f"⚡ [DYNAMIC MICRO-PROMPT INJECTED] Active Step: {self.fsm.step.name} (~80 tokens)")

        await self.push_frame(frame, direction)


class InterruptionHandlerProcessor(FrameProcessor):
    """
    Custom FrameProcessor to capture speech activity and log transcripts/metrics.
    """
    def __init__(self):
        super().__init__()
        self._audio_frame_count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            self._audio_frame_count += 1
            if self._audio_frame_count % 100 == 0:
                import math
                import struct
                audio_data = frame.audio
                count = len(audio_data) // 2
                if count > 0:
                    shorts = struct.unpack(f"{count}h", audio_data)
                    sum_squares = sum(s * s for s in shorts)
                    rms = math.sqrt(sum_squares / count)
                    logger.info(f"🔊 [AUDIO STREAM METRIC]: Processed {self._audio_frame_count} frames. Mic Volume (RMS): {rms:.2f}")

        if isinstance(frame, TranscriptionFrame):
            logger.info(f"🎙️ [USER SPEECH DETECTED]: '{frame.text}'")
        elif isinstance(frame, TextFrame):
            logger.info(f"🤖 [AGENT RESPONSE]: '{frame.text}'")
        elif isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            logger.info("⚡ [VAD METRIC]: User started speaking")
        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            logger.info("🛑 [VAD METRIC]: Silence threshold reached (User stopped speaking)")

        await self.push_frame(frame, direction)


class LLMContextTrimmerProcessor(FrameProcessor):
    """
    Sliding Window Context Trimmer Processor for Pipecat LLMContext.
    Trims conversation messages to keep System Prompt + last N turn pairs (e.g. 4 turns).
    """
    def __init__(self, context: LLMContext, max_turns: int = 4):
        super().__init__()
        self._context = context
        self._max_turns = max_turns

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # Whenever frames pass to LLM, enforce sliding window trimming on context.messages
        if self._context:
            messages = self._context.get_messages() if hasattr(self._context, "get_messages") else getattr(self._context, "messages", [])
            system_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
            convo_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]

            max_convo_msgs = self._max_turns * 2  # 1 turn = 1 user + 1 assistant message
            if len(convo_msgs) > max_convo_msgs:
                original_count = len(messages)
                new_messages = system_msgs + convo_msgs[-max_convo_msgs:]
                if hasattr(self._context, "set_messages"):
                    self._context.set_messages(new_messages)
                else:
                    self._context.messages[:] = new_messages
                logger.info(
                    f"✂️ [SLIDING WINDOW TRIMMER]: Trimmed context from {original_count} to {len(new_messages)} messages "
                    f"(System Prompt + last {self._max_turns} turn pairs)."
                )

        await self.push_frame(frame, direction)
