import argparse
import os
import subprocess
from multiprocessing import Pool, Queue
from typing import List

# Global GPU queue
gpu_queue = Queue()


def get_experiment_files(folder_experiments: str) -> List[str]:
    """Get all experiment files from the given folder."""
    return [
        os.path.join(folder_experiments, f)
        for f in os.listdir(folder_experiments)
        if os.path.isfile(os.path.join(folder_experiments, f))
    ]


def execute_script(experiment_file: str) -> None:
    """Execute a Python script with the given arguments."""
    env = os.environ.copy()
    try:
        gpu = gpu_queue.get()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"Executing {experiment_file} on GPU {gpu}")
        subprocess.run(
            ["python3", "./TestIndividualExperiment.py", experiment_file],
            env=env,
            check=True,
            shell=False,
        )
        print(f"Execution of {experiment_file} completed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error executing {experiment_file}: {e}")
    finally:
        gpu_queue.put(gpu)


def main():
    parser = argparse.ArgumentParser(
        description="Orchestrate execution of Python scripts for testing experiments."
    )
    parser.add_argument(
        "folder_experiments", help="Folder containing experiment files to process"
    )
    parser.add_argument(
        "--gpus", nargs="+", default=["0"], help="List of GPU IDs to use"
    )
    parser.add_argument(
        "--num_processes_per_gpu",
        type=int,
        default=1,
        help="Number of processes to use per GPU for parallel execution",
    )
    args = parser.parse_args()

    experiment_files = get_experiment_files(args.folder_experiments)

    if not experiment_files:
        print(f"No files found in {args.folder_experiments}")
        return

    for gpu in args.gpus:
        for _ in range(args.num_processes_per_gpu):
            gpu_queue.put(gpu)

    with Pool(processes=args.num_processes_per_gpu * len(args.gpus)) as pool:
        pool.map(execute_script, experiment_files)


if __name__ == "__main__":
    main()
