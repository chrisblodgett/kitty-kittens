import os
import sys
import subprocess
import tempfile
from typing import List

dependencies_path = os.path.expanduser("~/.config/kitty/dependencies")
sys.path.insert(0, dependencies_path)
FFPLAY = "/opt/homebrew/bin/ffplay"
import edge_tts

DEFAULT_VOICE = "en-US-AvaMultilingualNeural"
DEFAULT_RATE = 10


def format_rate(rate: int) -> str:
    return f"+{rate}%" if rate >= 0 else f"{rate}%"

def speak(text: str, voice: str = DEFAULT_VOICE, rate: int = DEFAULT_RATE) -> None:
    """
    Stream edge_tts audio directly into ffplay for quicker playback.
    Requires ffplay to be installed.
    """
    text = text.replace("*", "").replace("#", "").strip()
    if not text:
        return

    communicate = edge_tts.Communicate(text, voice, rate=format_rate(rate))

    player = subprocess.Popen(
        [
            FFPLAY,
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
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

def parse_args(args: List[str]) -> tuple[str, str, int]:
    """
    Very small argument parser.

    Supported:
      --voice <voice_name>
      --rate <int>
      remaining text becomes the spoken text
    """
    voice = DEFAULT_VOICE
    rate = DEFAULT_RATE
    text_parts: List[str] = []

    i = 0
    while i < len(args):
        arg = args[i]

        if arg == "--voice" and i + 1 < len(args):
            voice = args[i + 1]
            i += 2
        elif arg == "--rate" and i + 1 < len(args):
            try:
                rate = int(args[i + 1])
            except ValueError:
                print(f"Invalid rate: {args[i + 1]!r}")
                sys.exit(1)
            i += 2
        else:
            text_parts.append(arg)
            i += 1

    return " ".join(text_parts).strip(), voice, rate


def repl(voice: str, rate: int) -> None:
    """
    Interactive prompt loop.
    """
    print(f"Say kitten ready. Voice={voice} Rate={format_rate(rate)}")
    print("Type text and press Enter.")
    print("Blank line, 'exit', or 'quit' to stop.\n")

    while True:
        try:
            text = input("say> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text or text.lower() in {"exit", "quit"}:
            break

        try:
            speak(text, voice=voice, rate=rate)
        except Exception as e:
            print(f"Error: {e}")


def main(args: List[str]) -> None:
    if args and os.path.basename(args[0]) in {"say_kitten.py", "mykitten.py"}:
        args = args[1:]
    text, voice, rate = parse_args(args)

    print(f"got args: text={text!r} voice={voice!r} rate={rate}")
    if text:
        speak(text, voice=voice, rate=rate)
    else:
        repl(voice, rate)


if __name__ == "__main__":
    main(sys.argv[1:])
