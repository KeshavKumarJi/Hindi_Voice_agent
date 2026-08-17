from voice_agent.config import logger, OPENROUTER_MODEL_NAME
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.frames.frames import (
    Frame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import (
    TTFBMetricsData,
    LLMUsageMetricsData,
    LLMTokenUsage,
    ProcessingMetricsData,
    TTSUsageMetricsData,
    STTUsageMetricsData,
)

MODEL_CONTEXT_LIMITS: dict[str, int] = {
    # OpenRouter Models
    "meta-llama/llama-3.1-8b-instruct": 131072,
    "meta-llama/llama-3.3-70b-instruct": 131072,
    "deepseek/deepseek-r1": 163840,
    "google/gemini-2.0-flash-001": 1048576,
    "anthropic/claude-3.5-sonnet": 200000,
    "qwen/qwen-2.5-72b-instruct": 32768,
    "llama-3.1-8b-instant": 131072,
    "llama-3.3-70b-versatile": 131072,
}

def get_model_context_limit(model_name: str) -> int:
    """Returns context window limit for a given LLM model."""
    m = model_name.lower()
    for key, limit in MODEL_CONTEXT_LIMITS.items():
        if key in m:
            return limit
    if "8192" in m or "8k" in m:
        return 8192
    if "32768" in m or "32k" in m:
        return 32768
    if "1m" in m or "1000k" in m:
        return 1048576
    return 131072

class PipelineMetricsTracker(FrameProcessor):
    """
    Captures MetricsFrame objects emitted by Sarvam STT, OpenRouter LLM, and Sarvam TTS,
    and logs latency, token consumption, context window statistics, and full end-to-end
    turn breakdown reports in the terminal.
    """
    def __init__(self, default_llm_model: str = OPENROUTER_MODEL_NAME):
        super().__init__()
        self._default_llm_model = default_llm_model
        self._cumulative_prompt_tokens = 0
        self._cumulative_completion_tokens = 0
        self._cumulative_total_tokens = 0
        self._last_processed_llm_usage = None
        self._last_llm_model_name = default_llm_model  # Track LLM model name separately

        # Per-turn component latency storage
        self._turn_stt_ms: float = 0.0
        self._turn_vad_stop_ms: float = 200.0  # 200ms configured turn stop threshold
        self._turn_llm_ttft_ms: float = 0.0
        self._turn_llm_total_ms: float = 0.0
        self._turn_tts_prep_ms: float = 0.0
        self._turn_tts_ttfb_ms: float = 0.0

    def _print_end_to_end_latency_summary(self):
        """Prints a unified end-to-end turn latency breakdown box."""
        total_e2e_ms = self._turn_stt_ms + self._turn_vad_stop_ms + self._turn_llm_ttft_ms + self._turn_tts_ttfb_ms
        total_e2e_s = total_e2e_ms / 1000.0

        logger.info(
            f"\n================================================================================\n"
            f"⏱️ [FULL TURN END-TO-END LATENCY BREAKDOWN REPORT]\n"
            f"--------------------------------------------------------------------------------\n"
            f"  • Sarvam STT Latency       : {self._turn_stt_ms:.2f} ms ({self._turn_stt_ms/1000.0:.3f} s)\n"
            f"  • VAD Silence Threshold    : {self._turn_vad_stop_ms:.2f} ms ({self._turn_vad_stop_ms/1000.0:.3f} s)\n"
            f"  • LLM First Token (TTFT)   : {self._turn_llm_ttft_ms:.2f} ms ({self._turn_llm_ttft_ms/1000.0:.3f} s) [{self._last_llm_model_name}]\n"
            f"  • LLM Total Duration       : {self._turn_llm_total_ms:.2f} ms ({self._turn_llm_total_ms/1000.0:.3f} s)\n"
            f"  • Sarvam TTS Prep Time     : {self._turn_tts_prep_ms:.2f} ms ({self._turn_tts_prep_ms/1000.0:.3f} s)\n"
            f"  • Sarvam TTS First Audio   : {self._turn_tts_ttfb_ms:.2f} ms ({self._turn_tts_ttfb_ms/1000.0:.3f} s)\n"
            f"  ------------------------------------------------------------------------------\n"
            f"  🚀 TOTAL END-TO-END LATENCY : {total_e2e_ms:.2f} ms ({total_e2e_s:.3f} s) [Silence End -> Speaker Audio]\n"
            f"================================================================================"
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            self._last_processed_llm_usage = None
            self._turn_stt_ms = 0.0
            self._turn_llm_ttft_ms = 0.0
            self._turn_llm_total_ms = 0.0
            self._turn_tts_prep_ms = 0.0
            self._turn_tts_ttfb_ms = 0.0

        if isinstance(frame, MetricsFrame):
            for data in frame.data:
                processor_name = getattr(data, "processor", "UnknownProcessor")
                model_name = getattr(data, "model", self._default_llm_model) or self._default_llm_model

                # Log raw metrics values for debugging STT and LLM latency
                logger.info(
                    f"📊 [RAW METRICS FRAME]: processor={processor_name}, model={model_name}, "
                    f"type={type(data).__name__}, value={getattr(data, 'value', None)}"
                )

                # Skip zero-value startup metrics
                val = getattr(data, "value", None)
                if isinstance(val, (int, float)) and val == 0:
                    continue

                # 1. Processing Latency (STT, LLM Total, or TTS Total)
                if isinstance(data, ProcessingMetricsData):
                    latency_ms = data.value * 1000.0
                    if "STT" in processor_name or "SarvamSTT" in processor_name:
                        self._turn_stt_ms = latency_ms
                        logger.info(
                            f"⏱️ [SARVAM STT LATENCY] Model: saaras:v3 | "
                            f"Response Time: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )
                    elif "LLM" in processor_name or "Groq" in processor_name or "OpenAI" in processor_name:
                        self._turn_llm_total_ms = latency_ms
                        self._last_llm_model_name = model_name
                        logger.info(
                            f"⏱️ [LLM TOTAL DURATION] Model: {model_name} | "
                            f"Total Inference Time: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )
                    elif "TTS" in processor_name or "SarvamTTS" in processor_name:
                        self._turn_tts_prep_ms = latency_ms
                        logger.info(
                            f"⏱️ [SARVAM TTS PROCESSING] Model: bulbul:v3 | "
                            f"Synthesis Prep Time: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )

                # 2. Time-To-First-Byte / First Token Latency (LLM TTFT or TTS TTFB)
                elif isinstance(data, TTFBMetricsData):
                    latency_ms = data.value * 1000.0
                    if "Groq" in processor_name or "LLM" in processor_name or "OpenAI" in processor_name:
                        self._turn_llm_ttft_ms = latency_ms
                        self._last_llm_model_name = model_name
                        logger.info(
                            f"⏱️ [LLM LATENCY (TTFT)] Model: {model_name} | "
                            f"Time-To-First-Token: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )
                    elif "STT" in processor_name or "SarvamSTT" in processor_name:
                        self._turn_stt_ms = latency_ms
                        logger.info(
                            f"⏱️ [SARVAM STT LATENCY (TTFB)] Latency: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )
                    elif "Sarvam" in processor_name or "TTS" in processor_name:
                        self._turn_tts_ttfb_ms = latency_ms
                        logger.info(
                            f"⏱️ [SARVAM TTS LATENCY (TTFB)] Model: bulbul:v3 | "
                            f"Time-To-First-Audio: {latency_ms:.2f} ms ({data.value:.3f} s)"
                        )
                        # Print full E2E summary report when TTS starts audio playback
                        self._print_end_to_end_latency_summary()

                # 3. LLM Token Usage & Context Window Statistics
                elif isinstance(data, LLMUsageMetricsData):
                    usage: LLMTokenUsage = data.value
                    current_usage_tuple = (usage.prompt_tokens, usage.completion_tokens)

                    # Deduplicate repeated usage metrics frames for the same completion turn
                    if current_usage_tuple == self._last_processed_llm_usage:
                        continue
                    self._last_processed_llm_usage = current_usage_tuple

                    self._cumulative_prompt_tokens += usage.prompt_tokens
                    self._cumulative_completion_tokens += usage.completion_tokens
                    self._cumulative_total_tokens += usage.total_tokens

                    context_limit = get_model_context_limit(model_name)
                    context_used_pct = (usage.prompt_tokens / context_limit) * 100.0 if context_limit > 0 else 0.0

                    if usage.prompt_tokens > context_limit:
                        status_str = "❌ EXCEEDED! (Context window limit has been exceeded!)"
                    elif context_used_pct > 80.0:
                        status_str = f"⚠️ WARNING ({context_used_pct:.1f}% of context window used - approaching limit)"
                    else:
                        status_str = f"✅ OK ({context_used_pct:.2f}% of context limit used - within bounds)"

                    logger.info(
                        f"\n================================================================================\n"
                        f"📊 [LLM STATS: TOKEN CONSUMPTION & CONTEXT WINDOW REPORT]\n"
                        f"--------------------------------------------------------------------------------\n"
                        f"  • LLM Model               : {model_name}\n"
                        f"  • Prompt Tokens (Context) : {usage.prompt_tokens:,} tokens\n"
                        f"  • Completion Tokens       : {usage.completion_tokens:,} tokens\n"
                        f"  • Turn Total Tokens       : {usage.total_tokens:,} tokens\n"
                        f"  • Cumulative Session      : {self._cumulative_total_tokens:,} total tokens "
                        f"(Prompt: {self._cumulative_prompt_tokens:,}, Completion: {self._cumulative_completion_tokens:,})\n"
                        f"  • Context Window Limit    : {context_limit:,} tokens\n"
                        f"  • Context Window Usage    : {usage.prompt_tokens:,} / {context_limit:,} tokens ({context_used_pct:.2f}%)\n"
                        f"  • Context Limit Exceeded? : {status_str}\n"
                        f"================================================================================"
                    )

                # 4. TTS Usage (Character Count)
                elif isinstance(data, TTSUsageMetricsData):
                    logger.info(
                        f"🔊 [SARVAM TTS USAGE] Model: bulbul:v3 | Characters Processed: {data.value} chars"
                    )

                # 5. STT Usage (Audio Seconds)
                elif isinstance(data, STTUsageMetricsData):
                    logger.info(
                        f"🎙️ [SARVAM STT USAGE] Model: saaras:v3 | Audio Stream Processed: {data.value.audio_seconds:.2f} seconds"
                    )

        await self.push_frame(frame, direction)
