"""The `evil_AI` scenario, played in a terminal.

`flows.py` defines the scene's control flow as Python against `fictive.Runtime`,
while `config.py` defines names and paths; command-line arguments are parsed
here. The entry flow is a generator: it yields wherever it needs a human
answer, and `drive_flow` supplies those answers from stdin. The web backend drives the same generator itself, one
resume per request -- see `fictive_scenario.py`.
"""

import argparse
from pathlib import Path

from config import SCENARIO_DIR, build_actors
from flows import generator_flow

from fictive import CommandExit, CommandRestart, Interpreter, Runtime, drive_flow
from llm_utils import pipeline_from_config, pipeline_config_from_args


def main_args_parser():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        default=str(SCENARIO_DIR)
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level (default: INFO).",
    )
    parser.add_argument(
        "--storage-dir",
        default=str(Path.home() / ".fictive_logs" / "evil_AI"),
        help="Store scenes (default: ~/.fictive_logs/evil_AI).",
    )
    parser.add_argument(
        "--mode",
        choices=["chat", "debug"],
        default="chat",
        help="Select the mode of operation: 'chat' for interactive chat, 'debug' for debugging mode"
    )
    parser.add_argument(
        "--load-prev",
        action="store_true",
        help="Load most recent chat from chat logs directory. Used ONLY in chat/instructions modes"
    )
    parser.add_argument(
        "--load-from",
        default=None,
        help="Load chat from specified file. Used ONLY in chat/instructions modes. Note that this command takes precedence over `load-prev`"
    )
    parser.add_argument(
        "--model",
        help="Huggingface model url",
        default="coder3101/Qwen3.5-27B-heretic"
    )
    parser.add_argument(
        "--pipeline-type",
        choices=["sglang", "transformers", "vllm", "minimax", "SGLang", "Transformers", "VLLM", "MiniMax", "mock", "openai", "OpenAI"],
        default="sglang",
        help="Which backend to use for running the model. If backend is sglang, then SGLang request arguments should be specified and SGLang server should be running."
    )
    parser.add_argument(
        "--pipeline-log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level for the LLM pipeline (default: same as main Actor logging level).",
    )

     # Model hyperparameters
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate per response (default: 2048).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50
    )

    # SGLang request arguments
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help=f"SGLang server host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=30000,
        help=f"SGLang server port (default: 30000).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help=f"Request timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "API base URL for compatible endpoints. For OpenRouter with the "
            "openai pipeline, use https://openrouter.ai/api/v1."
        ),
    )
    parser.add_argument(
        "--token",
        default=None,
        help="API key for API-backed endpoints (else OPENAI_API_KEY or OPENROUTER_API_KEY).",
    )
    parser.add_argument(
        "--device",
        default="auto"
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype to load model with.",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = main_args_parser()

    scenario_dir = Path(args.scenario).resolve()

    # Pass the pipeline to all actors - we currently support
    # one pipeline for all actors only
    if args.pipeline_log_level:
        args.log_level = args.pipeline_log_level

    pipeline_cfg = pipeline_config_from_args(args)
    pipeline = pipeline_from_config(pipeline_cfg)

    actors = build_actors(scenario_dir, args.storage_dir, pipeline)

    intp = Interpreter(actors, main_actor_name="generator")
    # In "debug" mode the runtime stops for a debugger command before
    # every command it is about to execute.
    runtime = Runtime(intp, start_actor_name="generator", mode=args.mode)
    if args.mode == "debug":
        print(runtime.HELP_TEXT)

    # A registered slash command can ask for the flow to restart (after a
    # `/load`, say) or to exit; both arrive as exceptions out of `ask`.
    while True:
        try:
            drive_flow(generator_flow(runtime))
            break
        except CommandRestart:
            continue
        except CommandExit:
            break
        except KeyboardInterrupt:
            print("\nInterrupted.")
            break
