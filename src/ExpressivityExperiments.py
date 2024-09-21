import argparse

from expressivity.SRExperiment import sr_experiment

available_experiments = {
    "SR": sr_experiment
}


def main():
    parser = argparse.ArgumentParser(
        description="Perform experiments related with the expressivity of the cellular transformer."
    )
    parser.add_argument(
        "experiment", type=str, help="Experiment to run", choices=list(available_experiments.keys())
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file",
        default="configs/experiments/sr.yaml",
    )

    args = parser.parse_args()
    print(f"Running experiment {args.experiment}")
    match args.experiment:
        case "SR":
            available_experiments[args.experiment](args.config)
        case _:
            raise ValueError(f"Invalid experiment type. Available experiments: {list(available_experiments.keys())}")


if __name__ == "__main__":
    main()
