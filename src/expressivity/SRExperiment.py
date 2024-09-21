from lightning.fabric.utilities.seed import seed_everything

from YamlUtils import load_sr_experiment_config
from datasets.BaseDataset import DataModality
from datasets.synthetic.SR import sr_available_families, SR
from expressivity.Configs import SRExperimentConfig


def sr_individual_experiment(config: SRExperimentConfig, seed: int, family: str) -> float:
    seed_everything(seed)
    # First, we initialize the model
    model = config.model_config.build_model()
    # Then, we load the SR dataset
    dataset = SR(family=family,
                 dataset_modality=DataModality.CELL_COMPLEX,
                 length_positional_encodings=config.length_positional_encodings,
                 data_root=config.raw_sr_data_path,
                 save_dir_root=config.save_dataset_path,
                 positional_encoding_type=config.positional_encodings_type
                 )
    # TODO: Here we should simply test the model on the dataset


def save_results(config: SRExperimentConfig, failure_rates: dict[str, list[float]]) -> None:
    pass


def sr_experiment(config_file: str):
    config = load_sr_experiment_config(config_file)
    random_seeds = config.random_seeds
    failure_rates = {family: [] for family in sr_available_families}
    for family in sr_available_families:
        for seed in random_seeds:
            seed_everything(seed)
            failure_rate = sr_individual_experiment(config, seed, family)
            failure_rates[family].append(failure_rate)
    save_results(config, failure_rates)
