import os
import pickle
import statistics

import pandas as pd


def sr_summarize(folder_experiments: str):
    # Get all the files starting with sr
    files = os.listdir(folder_experiments)
    sr_files = [f for f in files if f.startswith("sr") and f.endswith(".pkl")]
    # For each file, load the results.
    results = {}
    for file in sr_files:
        with open(os.path.join(folder_experiments, file), "rb") as f:
            results[file] = pickle.load(f)[0]
    df_rows = []
    for experiment, result in results.items():
        for family, family_results in result.items():
            df_rows.append({"experiment": experiment, "family": family,
                            'failure_rate_avg': statistics.mean(family_results),
                            'failure_rate_std': statistics.stdev(family_results)})
    df = pd.DataFrame.from_dict(df_rows)
    df.to_csv(os.path.join(folder_experiments, "sr_summary_results.csv"))
