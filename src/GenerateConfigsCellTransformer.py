import argparse
import os
from copy import deepcopy
from typing import Optional

import yaml

from YamlUtils import load_experiment_config
from models.cellular.transformer.layers.attention.MaskType import MaskType
from positional_encodings.PositionalEncodings import PositionalEncodingsType, AllPE
from training.Configs import ExperimentConfig

yaml.emitter.Emitter.process_tag = (
    lambda self, *args, **kw: None
)  # We do this to avoid custom tags in the yaml file


# while writing dataclasses in the config.


def generate_config(
        save_dir: str,
        experiment_config: ExperimentConfig,
        pe: str,
        mask: str,
        forget_dims: bool,
) -> None:
    print("Creating experiment with the following parameters:")
    print(f"Positional Encoding: {pe}")
    print(f"Mask: {mask}")
    print(f"Forget Dimensions: {forget_dims}")
    # Generate experiment id for the configuration name and save path.
    experiment_id = f"pe_{pe}_mask_{mask}_forget_{forget_dims}"
    # Copy configuration
    experiment_config_instance: ExperimentConfig = deepcopy(experiment_config)
    # Set positional encodings.
    experiment_config_instance.model_config.init_args["positional_encoding_type"] = pe
    experiment_config_instance.dataset_config.init_args["positional_encoding_type"] = pe
    # If the positional encoding is 'all', we need to multiply the length of the positional encodings by the number of
    # positional encodings taken into account.
    if pe == PositionalEncodingsType.ALL.value:
        for i in range(len(experiment_config_instance.model_config.init_args[
            "positional_encodings_lengths"
        ])):
            experiment_config_instance.model_config.init_args["positional_encodings_lengths"][i] *= (
                len(AllPE.standard_pe_to_consider))
        experiment_config_instance.dataset_config.init_args[
            "length_positional_encodings"
        ] *= len(AllPE.standard_pe_to_consider)
    # Set mask type.
    if "attention_mask_types" in experiment_config_instance.model_config.init_args:
        experiment_config_instance.model_config.init_args["attention_mask_types"] = mask
    else:
        # GPS Transformer
        experiment_config_instance.model_config.init_args["attention_mask_type"] = mask
    # Set forget dimensions. If True, then tensor diagrams must not be provided.
    experiment_config_instance.model_config.init_args["forget_dimensions"] = forget_dims
    if forget_dims:
        experiment_config_instance.model_config.init_args["layer_tensor_diagrams"] = (
            None
        )
    # Change save path taking into account the positional encoding, mask, and forget dimensions.
    save_path: str = experiment_config_instance.save_path
    save_path = os.path.join(save_path, experiment_id)
    experiment_config_instance.save_path = save_path
    # Change metric type from MetricType to str with its representation
    experiment_config_instance.metric_type = (
        experiment_config_instance.metric_type.value
    )
    # Change loss type from LossType to str with its representation
    experiment_config_instance.loss_type = experiment_config_instance.loss_type.value
    # Finally, save the config
    os.makedirs(save_dir, exist_ok=True)
    generated_config_path = os.path.join(save_dir, f"{experiment_id}.yaml")
    with open(generated_config_path, "w") as file:
        yaml.dump(experiment_config_instance, file)


def generate_configs(
        save_dir: str,
        experiment_config: ExperimentConfig,
        pe_values: Optional[list[str, ...]] = None,
        mask_values: Optional[list[str, ...]] = None,
        try_forget_dims: bool = False,
) -> None:
    pe_values = (
        pe_values
        if pe_values is not None
        else [pe_type.value for pe_type in PositionalEncodingsType]
    )
    mask_values = (
        mask_values
        if mask_values is not None
        else [mask_type.value for mask_type in MaskType]
    )
    forget_values = [False, True] if try_forget_dims else [False]
    for pe in pe_values:
        for mask in mask_values:
            for forget_dims in forget_values:
                generate_config(save_dir, experiment_config, pe, mask, forget_dims)


def main():
    parser = argparse.ArgumentParser(
        description="Generate configurations with multiple options automatically from a "
                    "base experiment file."
    )
    parser.add_argument(
        "config_path", type=str, help="Path to the base experiment configuration file"
    )
    parser.add_argument(
        "save_dir",
        type=str,
        help="Directory where the generated configurations" " will be stored",
    )
    parser.add_argument(
        "-p",
        "--pe",
        type=str,
        action="append",
        help="Positional encoding to be used. If not provided, all positional encoding will be used.",
    )
    parser.add_argument(
        "-m",
        "--mask",
        type=str,
        action="append",
        help="Mask type to be used. If not provided, all masks will be used.",
    )
    parser.add_argument(
        "-f",
        "--try_forget_dims",
        action="store_true",
        help="If provided, the experiment will try to forget some dimensions.",
    )
    args = parser.parse_args()
    experiment_config = load_experiment_config(args.config_path)
    save_dir = args.save_dir
    pe_values = args.pe
    mask_values = args.mask
    try_forget_dims = args.try_forget_dims
    print(f"Creating configurations from the source config file: {args.config_path}")
    print("=============================================")
    generate_configs(
        save_dir, experiment_config, pe_values, mask_values, try_forget_dims
    )


if __name__ == "__main__":
    main()
