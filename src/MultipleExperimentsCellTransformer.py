import argparse
import os
from copy import deepcopy
from typing import Optional

from YamlUtils import load_experiment_config
from models.cellular.transformer.layers.attention.MaskType import MaskType
from positional_encodings.PositionalEncodings import PositionalEncodingsType
from training.Configs import ExperimentConfig
from training.Train import train_individual


def perform_experiment(experiment_config: ExperimentConfig,
                       pe_values: Optional[list[str, ...]] = None,
                       mask_values: Optional[list[str, ...]] = None,
                       try_forget_dims: bool = False,
                       ) -> None:
    pe_values = pe_values if pe_values is not None else [pe_type.value for pe_type in PositionalEncodingsType]
    mask_values = mask_values if mask_values is not None else [mask_type.value for mask_type in MaskType]
    forget_values = [True, False] if try_forget_dims else [False]
    for pe in pe_values:
        for mask in mask_values:
            for forget_dims in forget_values:
                # Copy configuration
                experiment_config_instance = deepcopy(experiment_config)
                # Set positional encodings.
                experiment_config_instance.model_config.init_args["positional_encoding_type"] = pe
                experiment_config_instance.dataset_config.init_args["positional_encoding_type"] = pe
                # Set mask type.
                experiment_config_instance.model_config.init_args["attention_mask_types"] = mask
                experiment_config_instance.model_config.init_args["forget_dimensions"] = forget_dims
                # Change save path taking into account the positional encoding, mask, and forget dimensions.
                save_path = experiment_config_instance.save_path
                save_path = os.path.join(save_path, f"pe_{pe}_mask_{mask}_forget_{forget_dims}")
                experiment_config_instance.save_path = save_path
                # Finally, perform training.
                train_individual(experiment_config_instance)


def main():
    parser = argparse.ArgumentParser(description="Generate datasets with optional positional encodings.")
    parser.add_argument("config_path", type=str, help="Path to the experiment configuration file")
    parser.add_argument("--pe", type=str, action="append",
                        help="Positional encoding to be used. If not provided, all positional encoding will be used.")
    parser.add_argument("--mask", type=str, action="append",
                        help="Mask type to be used. If not provided, all masks will be used.")
    parser.add_argument("--try_forget_dims", action="store_true",
                        help="If provided, the experiment will try to forget some dimensions.")
    args = parser.parse_args()
    experiment_config = load_experiment_config(args.config_path)
    pe_values = args.pe
    mask_values = args.mask
    try_forget_dims = args.try_forget_dims
    print(f"Starting experiment from the config file: {args.config_path}")
    perform_experiment(experiment_config, pe_values, mask_values, try_forget_dims)


if __name__ == "__main__":
    main()
