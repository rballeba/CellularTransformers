from dataclasses import dataclass

from positional_encodings.PositionalEncodings import PositionalEncodingsType
from training.Configs import ModelConfig


@dataclass
class SRExperimentConfig:
    """
    Configuration for an individual execution of a SR experiment. It includes
    - model_config: ModelConfig containing the model and the parameters to be passed to it
                     for the current experiment.
    - save_path: str The path where the results will be saved.
    - name_experiment: str The name of the current experiment.
    - save_dataset_path: str The path where the dataset will be saved or is already saved.
    - raw_sr_data_path: str The path where the raw data for the SR dataset is stored.
    - batch_size: int The batch size to be used for the current experiment. The same batch size will be used for
                      training, validation, and testing.
    - random_seeds: List[int] The random seeds to be used for the current experiment.
    - length_positional_encodings: int The length of the positional encodings to be used for the current experiment.
    - positional_encodings_type: PositionalEncodingsType The type of positional encoding to be used for the
    current experiment.
    - num_workers_per_dataloader: The number of workers to use in the used dataloader.
    """
    model_config: ModelConfig
    save_dataset_path: str
    save_path: str
    name_experiment: str
    raw_sr_data_path: str
    batch_size: int
    random_seeds: list[int]
    num_workers_per_dataloader: int
    length_positional_encodings: int
    positional_encodings_type: PositionalEncodingsType
