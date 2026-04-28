from milestone_2.agent import run_agent, test_memory
from milestone_2.runtime import build_parser, resolve_runtime_args


def main() -> None:
    parser = build_parser()
    raw_args = parser.parse_args()
    runtime = resolve_runtime_args(raw_args)
    if raw_args.test_memory:
        test_memory(runtime)
    else:
        run_agent(runtime, continue_thread=raw_args.continue_thread)


if __name__ == "__main__":
    main()
