import os
import sys
import logging
from typing import Optional
from dotenv import load_dotenv

# Set up structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("pipecat_hindi_agent")

# Load environment variables (SARVAM_API_KEY, OPENROUTER_API_KEY, etc.)
load_dotenv()

SARVAM_API_KEY: str = os.getenv("SARVAM_API_KEY", "")
SARVAM_SPEAKER: str = os.getenv("SARVAM_SPEAKER", "shubh")
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL_NAME: str = os.getenv("OPENROUTER_MODEL_NAME", "meta-llama/llama-3.1-8b-instruct")
WEBSOCKET_HOST: str = os.getenv("WEBSOCKET_HOST", "0.0.0.0")
WEBSOCKET_PORT: int = int(os.getenv("WEBSOCKET_PORT", "8765"))

INPUT_DEVICE_INDEX: Optional[int] = None
OUTPUT_DEVICE_INDEX: Optional[int] = None

if os.getenv("INPUT_DEVICE_INDEX"):
    try:
        INPUT_DEVICE_INDEX = int(os.getenv("INPUT_DEVICE_INDEX", ""))
    except ValueError:
        pass

if os.getenv("OUTPUT_DEVICE_INDEX"):
    try:
        OUTPUT_DEVICE_INDEX = int(os.getenv("OUTPUT_DEVICE_INDEX", ""))
    except ValueError:
        pass
