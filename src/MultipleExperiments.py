import argparse

from YamlUtils import load_experiment_config
from training.Configs import ExperimentConfig
from training.Train import train_individual


def perform_experiment(experiment_config: ExperimentConfig):
    pass  # TODO: Implement


def main():
    parser = argparse.ArgumentParser(description="Generate datasets with optional positional encodings.")
    parser.add_argument("config_path", type=str, help="Path to the experiment configuration file")

    args = parser.parse_args()
    experiment_config = load_experiment_config(args.config_path)
    print(f"Starting experiment from the config file: {args.config_path}")
    perform_experiment(experiment_config)


if __name__ == "__main__":
    main()
