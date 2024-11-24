import argparse
import os
import pickle
import statistics

import pandas as pd


def summarize_results(results: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    """
    Summarize the results of the experiments.
    :param results: A dictionary with the results of the experiments.
    :return: A dictionary with the average and standard deviation of the results.
    """
    summary = {}
    for modality, modality_results in results.items():
        metrics_available = list(modality_results[0].keys())
        summary[modality] = {}
        for metric in metrics_available:
            values = [result[metric] for result in modality_results]
            summary[modality][metric + "_mean"] = statistics.mean(values)
            summary[modality][metric + "_std"] = statistics.stdev(values)
    return summary


def generate_summary_table(architecture_path: str):
    # Get all the experiments for the given architecture
    experiment_folders = [f for f in os.listdir(architecture_path)
                          if os.path.isdir(os.path.join(architecture_path, f))]
    results_file = [os.path.join(architecture_path, f, "test_results.pkl")
                    for f in experiment_folders]
    # Load the results
    results = []
    for file in results_file:
        with open(file, "rb") as f:
            results.append(pickle.load(f))
    # Now, we compute the average test accuracy for each experiment and modality.
    # We also compute the standard deviation.
    summaries = [summarize_results(result) for result in results]
    # Create a pandas DataFrame with the results
    rows_summary_table = []
    for i, (experiment_folder, summary) in enumerate(zip(experiment_folders, summaries)):
        # Add a row with the experiment name, the average, the standard deviation, of each metric.
        row_info = {"Experiment": experiment_folder}
        for modality, modality_summary in summary.items():
            for metric, value in modality_summary.items():
                row_info[f"{modality}_{metric}"] = value
        rows_summary_table.append(row_info)
    summary_table = pd.DataFrame.from_dict(rows_summary_table)
    # Save the summary table to a file
    summary_table.to_csv(os.path.join(architecture_path, "summary_results_table.csv"))


def main():
    parser = argparse.ArgumentParser(
        description="Generate datasets with optional positional encodings."
    )
    parser.add_argument(
        "architecture_path", type=str, help="Path to the root folder where experiments for a specific "
                                            "architecture are stored"
    )

    args = parser.parse_args()
    architecture_path = args.architecture_path
    generate_summary_table(architecture_path)
    print("Summary table generated successfully.")


if __name__ == "__main__":
    main()
