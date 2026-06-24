from milestone_2.agent import run_agent
from milestone_2.runtime import build_parser, resolve_runtime_args


def main() -> None:
    parser = build_parser()
    raw_args = parser.parse_args()
    runtime = resolve_runtime_args(raw_args)
    run_agent(runtime, continue_thread=raw_args.continue_thread)


if __name__ == "__main__":
    main()
