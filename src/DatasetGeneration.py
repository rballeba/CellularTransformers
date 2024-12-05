import argparse

from YamlUtils import load_dataset_config
from positional_encodings.PositionalEncodings import PositionalEncodingsType, AllPE
from training.Configs import DatasetConfig


def generate_dataset(dataset_config: DatasetConfig) -> None:
    return dataset_config.build_dataset()


def regenerate_fusion360_val_percentage(dataset_config_example: DatasetConfig, val_percentage: float) -> None:
    dataset = generate_dataset(dataset_config_example)
    dataset.regenerate_splits(val_percentage)


def generate_dataset_all_positional_encodings(
        dataset_config_example: DatasetConfig,
) -> None:
    if "positional_encoding_type" in dataset_config_example.init_args:
        print("Generating dataset for all positional encodings...")
        for positional_encoding_type in PositionalEncodingsType:
            new_init_args = dataset_config_example.init_args.copy()
            new_init_args["positional_encoding_type"] = positional_encoding_type.value
            if positional_encoding_type == PositionalEncodingsType.ALL:
                # In this case, we multiply the positional encoding length by the number of positional encodings
                new_init_args["length_positional_encodings"] *= len(AllPE.standard_pe_to_consider)
            dataset_config = DatasetConfig(
                class_path=dataset_config_example.class_path, init_args=new_init_args
            )
            generate_dataset(dataset_config)
    else:
        print(
            "This dataset does not support positional encodings. Generating only the config example..."
        )
        generate_dataset(dataset_config_example)


def main():
    parser = argparse.ArgumentParser(
        description="Generate datasets with optional positional encodings."
    )
    parser.add_argument(
        "config_path", type=str, help="Path to the example configuration file"
    )
    parser.add_argument(
        "--all_encodings",
        action="store_true",
        help="Generate datasets for all positional encodings",
    )

    parser.add_argument(
        "--regenerate_fusion360_val_percentage",
        action="store_true",
        help="Regenerate the Fusion360 validation percentage"
    )

    parser.add_argument(
        "--val_percentage",
        type=float,
        help="The validation percentage to use for the Fusion360 dataset"
    )

    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_path)

    if args.all_encodings:
        generate_dataset_all_positional_encodings(dataset_config)
    elif args.regenerate_fusion360_val_percentage:
        val_percentage = args.val_percentage
        regenerate_fusion360_val_percentage(dataset_config, val_percentage)
    else:
        generate_dataset(dataset_config)


if __name__ == "__main__":
    main()
