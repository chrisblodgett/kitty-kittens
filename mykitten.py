import os
import sys
from typing import List

# Add the dependencies directory to the Python path
dependencies_path = os.path.expanduser(
    '/Users/chrisblodgett/.config/kitty/dependencies'
)
sys.path.insert(0, dependencies_path)
import ollama
from kitty.boss import Boss
from kittens.tui.loop import debug
llama3_header = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>"
llama3_mid = "<|eot_id|><|start_header_id|>user<|end_header_id|>"
llama3_end = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"


def give_answers(text: str):
    prompt = f"""{llama3_header}You are a shell terminal assistant for a osx zsh enviornment running in the kitty terminal, 
    that gives answers to a variety of technical and non-technical questions please respond without any preamble . Please keep the answers fairly short about at most 300 characters or less and do not include characters that would have problems in a zsh terminal output environment. 
    {llama3_mid}
    Here is the question\n 
    {text}
    {llama3_end} 
    """
    response = ollama.generate(
        model='llama3.2',
        prompt=prompt,
        options=dict(temperature=0.3),
        raw=True,  # no formatting will be applied to the prompt, specify full templated prompt request to the API
        stream=False,
    )
    return response['response']


def main(args: List[str]) -> str:
    # this is the main entry point of the kitten, it will be executed in
    # the overlay window when the kitten is launched
    print(sys.executable)
    print(sys.version)
    print(os.getcwd())

    answer = give_answers(input('Ollama here: '))

    # whatever this function returns will be available in the
    # handle_result() function
    answer = answer.replace("'", "\\'")
    answer = answer.replace('"', '\\"')
    answer = answer.replace("\r", "\n")  # we dont want this triggering the command
    answer = answer.replace("?", "\\?")
    print(answer)
    return answer


def handle_result(
    args: List[str], answer: str, target_window_id: int, boss: Boss
) -> None:
    debug(f"handle_result got answer: {answer!r}")
    w = boss.window_id_map.get(target_window_id)
    if w is not None:
        w.paste_text(answer)
    # get the kitty window into which to paste answer
    # print("handle_result got answer: ", answer)
    # w = boss.window_id_map.get(target_window_id)
    # if w is not None:
    #     # w.paste(answer+'\r')
    #     # boss.call_remote_control(
    #     #     w, ('set-window-logo', f'--match=id:{w.id}', '--alpha=.1', 'ollama.png')
    #     # )
    #     boss.call_remote_control(
    #         w, ('send-text', f'--match=id:{w.id}', f": <<'EOF'\r'{answer}'\rEOF\r")
    #     )
