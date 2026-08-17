import asyncio
from voice_agent.config import logger
from voice_agent.pipeline import main

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Terminated by user signal (KeyboardInterrupt). Exiting...")
