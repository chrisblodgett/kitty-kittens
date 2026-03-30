import os
import sys
import json
import time
import shutil
import signal
import tempfile
import subprocess
from pathlib import Path
from typing import List, Optional
import torch
print(torch.backends.mps.is_available())
# Vendored deps for source-built kitty runtime
DEPENDENCIES_PATH = os.path.expanduser("~/Python/kitty-kittens/dependencies")
# DEPENDENCIES_PATH = os.path.expanduser("~/.config/kitty/dependencies")
if DEPENDENCIES_PATH not in sys.path:
    sys.path.insert(0, DEPENDENCIES_PATH)
BREW_BIN = "/opt/homebrew/bin"
os.environ["PATH"] = f"{BREW_BIN}:{os.environ.get('PATH', '')}"
import edge_tts
import ollama
# from kitty.boss import Boss

# -------------------------------
# Config
# -------------------------------
DEFAULT_MODEL = "llama3.2"
DEFAULT_VOICE = "en-US-AvaMultilingualNeural"
DEFAULT_RATE = 10

# Full executable paths are more reliable from kitty keybindings
FFPLAY = shutil.which("ffplay") or "/opt/homebrew/bin/ffplay"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
WHISPER = (
    shutil.which("whisper")
    or shutil.which("whisper-cli")
    or "/opt/homebrew/bin/whisper"
)
PYTHON_BIN = (
    shutil.which("python3.14")
    or "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14"
)
MLX_WHISPER = "/Library/Frameworks/Python.framework/Versions/3.14/bin/mlx_whisper"
CONFIG_DIR = Path(os.path.expanduser("~/.config/kitty"))
STATE_DIR = CONFIG_DIR / "chat_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = STATE_DIR / "chat_history.json"

SYSTEM_PROMPT = (
    "You are Chris's concise local terminal assistant running inside kitty on macOS. "
    "Be helpful, conversational, and brief. Prefer short spoken answers. "
    "When answering coding or shell questions, give practical commands or code."
)


# -------------------------------
# Helpers
# -------------------------------
def format_rate(rate: int) -> str:
    return f"+{rate}%" if rate >= 0 else f"{rate}%"


def check_bin(path: str, name: str) -> None:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found. Expected something like {path!r}.")


def load_history() -> List[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(messages: List[dict]) -> None:
    HISTORY_FILE.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def clear_history() -> None:
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()


def trim_history(messages: List[dict], keep_last: int = 12) -> List[dict]:
    # Keep the system prompt plus last N conversational messages
    if not messages:
        return messages
    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]
    return system_msgs[:1] + other_msgs[-keep_last:]


# -------------------------------
# Audio: TTS
# -------------------------------
def speak(text: str, voice: str = DEFAULT_VOICE, rate: int = DEFAULT_RATE) -> None:
    text = text.replace("*", "").replace("#", "").strip()
    if not text:
        return

    check_bin(FFPLAY, "ffplay")

    communicate = edge_tts.Communicate(text, voice, rate=format_rate(rate))
    player = subprocess.Popen(
        [
            FFPLAY,
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-i",
            "pipe:0",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        assert player.stdin is not None
        for chunk in communicate.stream_sync():
            if chunk["type"] == "audio":
                player.stdin.write(chunk["data"])
                player.stdin.flush()
        player.stdin.close()
        player.wait()
    finally:
        if player.poll() is None:
            player.kill()


def ensure_history() -> List[dict]:
    messages = load_history()
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
            m for m in messages if m.get("role") != "system"
        ]
    return trim_history(messages)


# -------------------------------
# LLM
# -------------------------------
def ask_ollama(user_text: str, model: str = DEFAULT_MODEL) -> str:
    messages = ensure_history()
    messages.append({"role": "user", "content": user_text})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": 0.3},
    )

    content = response["message"]["content"].strip()
    messages.append({"role": "assistant", "content": content})
    save_history(trim_history(messages))
    return content


# -------------------------------
# Main UI
# -------------------------------
def print_help() -> None:
    print("Kitten chat ready.")
    print("Modes:")
    print(
        "  voice mode is the default: press Enter to start recording, Enter again to stop"
    )
    print("  /text  -> switch to text mode")
    print("  /voice -> switch back to voice mode")
    print("  /clear -> clear chat memory")
    print("  /show  -> show saved history")
    print("  /quit  -> exit")
    print()


def show_history() -> None:
    messages = load_history()
    for m in messages:
        role = m.get("role", "?")
        print(f"[{role}] {m.get('content', '')}\n")


# -------------------------------
# Audio: Recording
# -------------------------------
def record_audio_until_enter() -> str:
    """
    Start recording immediately.
    Press Enter to stop.
    This is more reliable inside kittens than Ctrl-C.
    """
    check_bin(FFMPEG, "ffmpeg")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp_path = tmp.name
    tmp.close()

    cmd = [
        FFMPEG,
        "-y",
        "-nostdin",
        "-f",
        "avfoundation",
        "-i",
        ":1",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        tmp_path,
    ]

    print("Recording... press Enter to stop.")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    print("Press Enter when you are done speaking.")
    input()  # just hang on input until they press Enter
    print("Stopping recording...")
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)  # wait for ffmpeg to clean up and write the file
    except subprocess.TimeoutExpired:
        proc.kill()

    print(f"Audio recorded to {tmp_path}")
    return tmp_path


def pick_voice(text: str) -> str:
    lowered = text.lower()
    french_markers = (
        " bonjour ",
        " merci ",
        " je ",
        " tu ",
        " vous ",
        " nous ",
        " ça ",
        " c'est ",
        " est-ce ",
        " pourquoi ",
        " comment ",
        "où ",
        " avec ",
        " pour ",
        " les ",
        " des ",
        " une ",
        " un ",
    )
    padded = f" {lowered} "
    if any(marker in padded for marker in french_markers) or any(
        c in lowered for c in "éèàùçêîôûëïüœæ"
    ):
        return "fr-FR-VivienneMultilingualNeural"
    return DEFAULT_VOICE


def transcribe_audio(audio_path: str) -> str:
    """
    Uses whisper CLI if installed.
    Keeps the spoken language instead of forcing English.
    """
    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    out_dir = tempfile.mkdtemp(prefix="whisper_out_")
    print("MLX_WHISPER:", MLX_WHISPER)
    print("FFMPEG:", FFMPEG)
    print("audio_path:", audio_path)
    print("out_dir:", out_dir)
    cmd = [
        MLX_WHISPER,
        audio_path,
        "--model",
        "mlx-community/whisper-small-mlx",
        "--task",
        "transcribe",
        "--output-format",
        "txt",
        "--output-dir",
        out_dir,
    ]

    print("About to run mlx_whisper...")
    result = subprocess.run(
        cmd,
        text=True,
        env=env,
        stdout=None,
        stderr=None,
    )
    print("mlx_whisper finished.")
    print("return code:", result.returncode)
    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or result.stdout or "whisper transcription failed"
        )

    out_path = Path(out_dir)

    txt_files = sorted(out_path.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(
            f"No transcript file found in {out_dir}\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        )

    txt_file = txt_files[0]
    text = txt_file.read_text(encoding="utf-8").strip()
    return text


def ask_ollama(user_text: str, model: str = DEFAULT_MODEL) -> str:
    messages = ensure_history()
    messages.append({"role": "user", "content": user_text})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": 0.3},
    )

    content = response["message"]["content"].strip()
    messages.append({"role": "assistant", "content": content})
    save_history(trim_history(messages))
    return content


def run_voice_turn() -> None:
    wav = record_audio_until_enter()
    # time this call with the accurate timing time proctime
    tick = time.perf_counter()
    heard = transcribe_audio(wav)
    print(f"Transcription took {time.perf_counter() - tick:.2f} seconds.")
    if not heard:
        print("I didn't catch anything.")
        return

    print(f"You said: {heard}")
    answer = ask_ollama(heard)
    print(f"Assistant: {answer}")
    # speak(answer, voice=pick_voice(answer))
    speak(answer)


def chat_loop() -> None:
    print_help()
    mode = "voice"

    while True:
        if mode == "voice":
            try:
                print(
                    "\nVoice mode ready. Press Enter to begin your next turn, or type /text, /clear, /show, /quit."
                )
                command = input("voice> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if command in {"/quit", "/exit"}:
                break
            if command == "/clear":
                clear_history()
                print("History cleared.")
                continue
            if command == "/show":
                show_history()
                continue
            if command == "/text":
                mode = "text"
                continue
            if command == "/voice":
                mode = "voice"
                continue
            if command:
                # If they typed normal text while in voice mode, treat it as a text turn.
                try:
                    answer = ask_ollama(command)
                    print(f"Assistant: {answer}")
                    speak(answer, voice=pick_voice(answer))
                except Exception as e:
                    print(f"Error: {e}")
                continue
            try:
                run_voice_turn()
            except Exception as e:
                print(f"Voice error: {e}")
            continue
        # text mode
        try:
            text = input("chat> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            break
        if text == "/clear":
            clear_history()
            print("History cleared.")
            continue
        if text == "/show":
            show_history()
            continue
        if text == "/voice":
            mode = "voice"
            continue
        if text == "/text":
            mode = "text"
            continue
        try:
            answer = ask_ollama(text)
            print(f"Assistant: {answer}")
            speak(answer, voice=pick_voice(answer))
        except Exception as e:
            print(f"Error: {e}")


# -------------------------------
# Custom kitten entry points
# -------------------------------
def main(args: List[str]) -> str:
    # Drop the kitten filename if kitty passes it through
    if args and os.path.basename(args[0]).endswith(".py"):
        args = args[1:]

    # Quick command mode:
    #   kitten kitten_chat.py hello there
    # Voice mode:
    #   kitten kitten_chat.py --voice
    if args and args[0] == "--voice":
        run_voice_turn()
        return ""

    if args:
        user_text = " ".join(args).strip()
        if user_text:
            answer = ask_ollama(user_text)
            print(f"Assistant: {answer}")
            speak(answer, voice=pick_voice(answer))
            return answer

    # No args: interactive chat loop
    chat_loop()
    return ""


# def handle_result(
#     args: List[str], answer: str, target_window_id: int, boss: Boss
# ) -> None:
#     # debug(f"handle_result answer={answer!r} target_window_id={target_window_id}")
#     if not answer:
#         return
#     try:
#         speak(answer)
#     except Exception as e:
#         print(f"Error speaking answer: {e}")
#         # debug(f"speak failed: {e}")
#
#     w = boss.window_id_map.get(target_window_id)
#     if w is not None:
#         # Paste the assistant reply back into the terminal command line/history area if you want.
#         # Comment this out if you want voice-only replies.
#         w.paste_text(answer)
#

if __name__ == "__main__":
    main(sys.argv[1:])
