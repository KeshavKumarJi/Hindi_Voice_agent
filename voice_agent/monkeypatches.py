import asyncio
import traceback
import signal
from pipecat.workers.runner import WorkerRunner
from voice_agent.config import logger

try:
    original_cancel = WorkerRunner.cancel
    original_sig_cancel = WorkerRunner._sig_cancel
    original_setup_sigint = WorkerRunner._setup_sigint
    original_setup_sigterm = WorkerRunner._setup_sigterm

    async def custom_cancel(self, reason: str | None = None) -> None:
        stack = traceback.format_stack()
        logger.warning(
            f"⚠️ [WorkerRunner.cancel CALLED] reason='{reason}'\n"
            f"Traceback of caller:\n"
            f"{''.join(stack)}"
        )
        await original_cancel(self, reason=reason)

    async def custom_sig_cancel(self) -> None:
        logger.warning(
            f"⚠️ [WorkerRunner._sig_cancel CALLED]\n"
            f"Traceback:\n"
            f"{''.join(traceback.format_stack())}"
        )
        await original_sig_cancel(self)

    def custom_setup_sigint(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            def callback(*args):
                stack = traceback.format_stack()
                logger.warning(
                    f"⚠️ [SIGINT RECEIVED via asyncio loop.add_signal_handler]\n"
                    f"Active tasks at time of signal:\n"
                    f"{chr(10).join(str(t) for t in asyncio.all_tasks())}\n"
                    f"Signal callback traceback:\n"
                    f"{''.join(stack)}"
                )
                self._sig_handler()
            loop.add_signal_handler(signal.SIGINT, callback)
        except NotImplementedError:
            def callback(s, f):
                stack = traceback.format_stack(f)
                logger.warning(
                    f"⚠️ [SIGINT RECEIVED via signal.signal on Windows] signal: {s}\n"
                    f"Interrupted frame stack trace:\n"
                    f"{''.join(stack)}"
                )
                self._sig_handler()
            signal.signal(signal.SIGINT, callback)

    def custom_setup_sigterm(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            def callback(*args):
                stack = traceback.format_stack()
                logger.warning(
                    f"⚠️ [SIGTERM RECEIVED via asyncio loop.add_signal_handler]\n"
                    f"Active tasks at time of signal:\n"
                    f"{chr(10).join(str(t) for t in asyncio.all_tasks())}\n"
                    f"Signal callback traceback:\n"
                    f"{''.join(stack)}"
                )
                self._sig_handler()
            loop.add_signal_handler(signal.SIGTERM, callback)
        except NotImplementedError:
            def callback(s, f):
                stack = traceback.format_stack(f)
                logger.warning(
                    f"⚠️ [SIGTERM RECEIVED via signal.signal on Windows] signal: {s}\n"
                    f"Interrupted frame stack trace:\n"
                    f"{''.join(stack)}"
                )
                self._sig_handler()
            signal.signal(signal.SIGTERM, callback)

    def apply_monkeypatches():
        WorkerRunner.cancel = custom_cancel
        WorkerRunner._sig_cancel = custom_sig_cancel
        WorkerRunner._setup_sigint = custom_setup_sigint
        WorkerRunner._setup_sigterm = custom_setup_sigterm
        logger.info("🔧 [DIAGNOSTICS]: WorkerRunner signal/cancel monkeypatches applied successfully.")

except Exception as diagnostic_err:
    def apply_monkeypatches():
        logger.error(f"Failed to apply WorkerRunner diagnostic monkeypatches: {diagnostic_err}", exc_info=True)
