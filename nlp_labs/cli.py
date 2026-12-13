"""Command line: python -m nlp_labs 1"""

import argparse

from nlp_labs.runner import EXPERIMENTS, print_code, run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Access NLP lab experiments 1-8")
    parser.add_argument("experiment", nargs="?", type=int, help="Experiment number 1-8")
    parser.add_argument("--list", action="store_true", help="List experiments")
    parser.add_argument("--run", action="store_true", help="Run the original code")
    args = parser.parse_args(argv)

    if args.list or args.experiment is None:
        for number, title in EXPERIMENTS.items():
            print(f"{number}. {title}")
        return 0

    if args.run:
        run_experiment(args.experiment)
    else:
        print_code(args.experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
