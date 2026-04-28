from milestone_2.pipeline_runner import NDAPipelineRunner
from milestone_2.runtime import build_parser, resolve_runtime_args


def main() -> None:
    parser = build_parser()
    raw_args = parser.parse_args()
    runtime = resolve_runtime_args(raw_args)
    runner = NDAPipelineRunner(runtime)
    runner.run()


if __name__ == "__main__":
    main()
