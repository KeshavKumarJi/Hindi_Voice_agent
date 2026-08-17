from voice_agent.config import logger
from pipecat.services.sarvam.stt import SarvamSTTService

class CustomSarvamSTTService(SarvamSTTService):
    async def _handle_message(self, message):
        await super()._handle_message(message)
        try:
            if message.type == "data":
                await self.stop_ttfb_metrics()
        except Exception as e:
            logger.error(f"Error in CustomSarvamSTTService stop_ttfb_metrics: {e}")
