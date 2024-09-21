import argparse

from expressivity.SRExperiment import sr_experiment
from expressivity.SRSummarize import sr_summarize

available_experiments = {
    "SR": sr_experiment,
    "SR_summarize": sr_summarize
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
    parser.add_argument(
        "--folder_experiments",
        type=str,
        help="Path to the folder where the experiments are stored",
        default="experiments",
    )

    args = parser.parse_args()
    print(f"Running experiment {args.experiment}")
    match args.experiment:
        case "SR":
            available_experiments[args.experiment](args.config)
        case "SR_summarize":
            available_experiments[args.experiment](args.folder_experiments)
        case _:
            raise ValueError(f"Invalid experiment type. Available experiments: {list(available_experiments.keys())}")


if __name__ == "__main__":
    main()
