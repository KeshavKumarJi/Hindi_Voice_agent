import asyncio
import os
import sys
import websockets
import json
import base64
import time
import pyaudio
import wave
import numpy as np

# Configure stdout for UTF-8 to support Windows console output
if sys.version_info >= (3, 7):
    sys.stdout.reconfigure(encoding='utf-8')

# Audio parameters for Exotel (8kHz 16-bit Mono PCM)
RATE = 8000
CHANNELS = 1
CHUNK_MS = 100
CHUNK_SIZE = int(RATE * CHANNELS * (CHUNK_MS / 1000.0) * 2)  # 1600 bytes
WAV_FILE_PATH = "user_voice.wav"

# Globals for measuring latency
user_speech_end_time = 0.0
bot_response_start_time = 0.0
first_response_received = False

async def receive_messages(ws):
    global first_response_received, bot_response_start_time
    try:
        async for message in ws:
            msg_data = json.loads(message)
            event = msg_data.get("event")
            if event == "media":
                if user_speech_end_time > 0.0 and not first_response_received:
                    first_response_received = True
                    bot_response_start_time = time.time()
                    latency = bot_response_start_time - user_speech_end_time
                    print(f"\n⚡ [LATENCY METRIC]: Bot first response audio received!")
                    print(f"  • User speech finished : {user_speech_end_time:.3f}")
                    print(f"  • Bot response started : {bot_response_start_time:.3f}")
                    print(f"  🚀 CALCULATED E2E LATENCY: {latency*1000.0:.2f} ms ({latency:.3f} s)")
            elif event == "clear":
                print("⚡ [BOT EVENT]: Bot cleared outgoing buffer (Interruption/Barge-in occurred)")
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error in receive loop: {e}")


def get_user_speech_audio() -> bytes:
    """
    Checks if user_voice.wav exists and asks user whether to reuse or re-record.
    """
    use_existing = False
    if os.path.exists(WAV_FILE_PATH):
        print(f"\n📂 Found existing voice recording '{WAV_FILE_PATH}'.")
        print(" [1] Reuse this voice sample")
        print(" [2] Re-record a new voice sample")
        print("-------------------------------------------------------")
        print("Choose option [Default is 1, press ENTER]: ", end="", flush=True)
        ans = input().strip()
        if ans != "2":
            use_existing = True

    if use_existing:
        print(f"Loading existing sample '{WAV_FILE_PATH}'...")
        try:
            with wave.open(WAV_FILE_PATH, 'rb') as wf:
                raw_16k = wf.readframes(wf.getnframes())
                samples = np.frombuffer(raw_16k, dtype=np.int16)
                samples_8k = samples[::2]
                return samples_8k.tobytes()
        except Exception as e:
            print(f"⚠️ Error reading '{WAV_FILE_PATH}': {e}. Re-recording...")

    print("\n=======================================================")
    print("🎤 RECORDING NEW VOICE SAMPLE FOR SIMULATION")
    print("=======================================================")
    print("Please prepare to say a word/name clearly (e.g. 'अमित' or 'रवि').")
    print("Press ENTER to start recording for 3 seconds...")
    input()
    
    p = pyaudio.PyAudio()
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=1024
        )
        print("\n🔴 RECORDING... Speak now into your microphone!")
        frames = []
        for _ in range(0, int(16000 / 1024 * 3)):
            data = stream.read(1024, exception_on_overflow=False)
            frames.append(data)
        print("🛑 Recording finished.")
        stream.stop_stream()
        stream.close()
        
        raw_16k = b"".join(frames)
        
        # Save to WAV file for future runs
        with wave.open(WAV_FILE_PATH, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
            wf.setframerate(16000)
            wf.writeframes(raw_16k)
        print(f"💾 Saved voice sample to '{WAV_FILE_PATH}'")
        
        # Downsample to 8000Hz (take every 2nd sample)
        samples = np.frombuffer(raw_16k, dtype=np.int16)
        samples_8k = samples[::2]
        return samples_8k.tobytes()
        
    except Exception as e:
        print(f"⚠️ Microphone recording failed: {e}")
        print("Generating a simulated vocal speech signal instead...")
        t = np.linspace(0, 3, 3 * 8000, endpoint=False)
        envelope = 0.5 * (1 + np.sin(2 * np.pi * 1.5 * t))
        tone = np.sin(2 * np.pi * 400 * t) * envelope
        tone_16bit = (tone * 32767).astype(np.int16)
        return tone_16bit.tobytes()
    finally:
        p.terminate()


async def run_client():
    uri = "ws://localhost:8765/ws/audio"
    print(f"Connecting to Exotel Voice Agent WebSocket at {uri}...")
    try:
        async with websockets.connect(uri) as ws:
            print("Connected! Sending initial 'start' event...")
            start_event = {
                "event": "start",
                "streamSid": "mock_stream_12345",
                "sequenceNumber": "1",
                "start": {
                    "accountSid": "mock_account_12345",
                    "streamSid": "mock_stream_12345",
                    "callSid": "mock_call_12345",
                    "tracks": ["inbound"],
                    "customParameters": {}
                }
            }
            await ws.send(json.dumps(start_event))

            # Start the background task to listen for bot responses
            receive_task = asyncio.create_task(receive_messages(ws))

            # Let the bot start and play its initial greeting
            print("Waiting for initial greeting from bot...")
            await asyncio.sleep(7.5)

            # Record or generate user speech
            audio_data = get_user_speech_audio()

            print("\nStreaming user speech to the agent...")
            
            # Send audio in 100ms chunks (1600 bytes)
            for i in range(0, len(audio_data), CHUNK_SIZE):
                chunk = audio_data[i:i+CHUNK_SIZE]
                if len(chunk) < CHUNK_SIZE:
                    chunk = chunk + b'\x00' * (CHUNK_SIZE - len(chunk))
                
                payload = base64.b64encode(chunk).decode('ascii')
                media_event = {
                    "event": "media",
                    "streamSid": "mock_stream_12345",
                    "media": {
                        "payload": payload
                    }
                }
                await ws.send(json.dumps(media_event))
                await asyncio.sleep(0.1) # 100ms chunks

            end_send_time = time.time()
            print(f"Finished streaming user speech. Timestamp: {end_send_time:.3f}")
            global user_speech_end_time
            user_speech_end_time = end_send_time

            # Wait for bot response to complete and print calculations
            await asyncio.sleep(6.0)
            receive_task.cancel()

    except Exception as e:
        print(f"Connection error: {e}")

if __name__ == "__main__":
    asyncio.run(run_client())