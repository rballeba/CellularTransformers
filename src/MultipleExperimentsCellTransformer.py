import argparse
import os
from copy import deepcopy
from typing import Optional
from multiprocessing import Queue
from concurrent.futures import ProcessPoolExecutor as Pool

from YamlUtils import load_experiment_config
from models.cellular.transformer.layers.attention.MaskType import MaskType
from positional_encodings.PositionalEncodings import PositionalEncodingsType
from training.Configs import ExperimentConfig
from training.Train import train_individual

# Global queue to share GPUs among all processes.
gpu_queue = Queue()


def run_experiment(args: tuple[ExperimentConfig, str, str, bool]) -> None:
    experiment_config, pe, mask, forget_dims = args
    # Get a GPU from the queue
    gpu = gpu_queue.get()
    try:
        print("Running experiment with the following parameters:")
        print(f"Positional Encoding: {pe}")
        print(f"Mask: {mask}")
        print(f"Forget Dimensions: {forget_dims}")
        print(f"GPU: {gpu}")
        # Set CUDA_VISIBLE_DEVICES to use only the allocated GPU. Each processes has its own environment variables.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Copy configuration
        experiment_config_instance: ExperimentConfig = deepcopy(experiment_config)
        # Set positional encodings.
        experiment_config_instance.model_config.init_args["positional_encoding_type"] = pe
        experiment_config_instance.dataset_config.init_args["positional_encoding_type"] = pe
        # Set mask type.
        experiment_config_instance.model_config.init_args["attention_mask_types"] = mask
        # Set forget dimensions. If True, then tensor diagrams must not be provided.
        experiment_config_instance.model_config.init_args["forget_dimensions"] = forget_dims
        if forget_dims:
            experiment_config_instance.model_config.init_args["layer_tensor_diagrams"] = None
        # Change save path taking into account the positional encoding, mask, and forget dimensions.
        save_path: str = experiment_config_instance.save_path
        save_path = os.path.join(save_path, f"pe_{pe}_mask_{mask}_forget_{forget_dims}_gpu_{gpu}")
        experiment_config_instance.save_path = save_path
        # Finally, perform training.
        train_individual(experiment_config_instance)
    except Exception as e:
        print(f"Exception occurred: {e}")
    finally:
        # Always return the GPU to the queue, even if an exception occurs.
        gpu_queue.put(gpu)


def perform_experiment(experiment_config: ExperimentConfig,
                       available_gpus: list[int, ...],
                       pe_values: Optional[list[str, ...]] = None,
                       mask_values: Optional[list[str, ...]] = None,
                       try_forget_dims: bool = False,

                       ) -> None:
    pe_values = pe_values if pe_values is not None else [pe_type.value for pe_type in PositionalEncodingsType]
    mask_values = mask_values if mask_values is not None else [mask_type.value for mask_type in MaskType]
    forget_values = [False, True] if try_forget_dims else [False]
    # Fill it with available GPUs. This queue is shared among all processes, and it is
    # parallel-safe.
    for gpu in available_gpus:
        gpu_queue.put(gpu)

    experiment_args = []  # List of arguments for each experiment. We save them in a list to pass them to the pool.
    for pe in pe_values:
        for mask in mask_values:
            for forget_dims in forget_values:
                experiment_args.append((experiment_config, pe, mask, forget_dims))
        with Pool(max_workers=len(available_gpus)) as pool:
            pool.map(run_experiment, experiment_args)


def main():
    parser = argparse.ArgumentParser(description="Generate datasets with optional positional encodings.")
    parser.add_argument("config_path", type=str, help="Path to the experiment configuration file")
    parser.add_argument("-p", "--pe", type=str, action="append",
                        help="Positional encoding to be used. If not provided, all positional encoding will be used.")
    parser.add_argument("-m", "--mask", type=str, action="append",
                        help="Mask type to be used. If not provided, all masks will be used.")
    parser.add_argument("-f", "--try_forget_dims", action="store_true",
                        help="If provided, the experiment will try to forget some dimensions.")
    parser.add_argument("-g", "--gpus", type=int, nargs='+', required=True,
                        help="List of GPU indices to use. Default is all available GPUs.")
    args = parser.parse_args()
    experiment_config = load_experiment_config(args.config_path)
    pe_values = args.pe
    mask_values = args.mask
    try_forget_dims = args.try_forget_dims
    available_gpus = args.gpus
    print(f"Available GPUs: {available_gpus}")
    print(f"Starting experiments from the source config file: {args.config_path}")
    print("=============================================")
    perform_experiment(experiment_config, available_gpus, pe_values, mask_values, try_forget_dims)


if __name__ == "__main__":
    main()
