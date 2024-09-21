import os

import torch
from lightning.fabric.utilities.seed import seed_everything

from YamlUtils import load_sr_experiment_config
from datasets.BaseDataModule import BaseDataModule
from datasets.BaseDataset import DataModality
from datasets.graph_expressivity.SR import sr_available_families, SR
from expressivity.Configs import SRExperimentConfig
import pickle


def sr_individual_experiment(config: SRExperimentConfig, seed: int, family: str,
                             epsilon=1e-4, p_norm: int = 2) -> float:
    assert p_norm >= 1
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # First, we initialize the model
    model = config.model_config.build_model()
    model.to(device)
    # Then, we load the SR dataset
    dataset = SR(family=family,
                 dataset_modality=DataModality.CELL_COMPLEX,
                 length_positional_encodings=config.length_positional_encodings,
                 data_root=config.raw_sr_data_path,
                 save_dir_root=config.save_dataset_path,
                 positional_encoding_type=config.positional_encodings_type
                 )
    predictions = []
    data_module = BaseDataModule(
        dataset=dataset,
        batch_size=config.batch_size,
        num_workers_per_dataloader=config.num_workers_per_dataloader,
    )
    data_module.setup('test')
    dataloader = data_module.test_dataloader()
    for batch in dataloader:
        batch = batch.to(device)
        predictions.append(model(batch).detach().cpu())
    predictions = torch.cat(predictions, dim=0)
    # Now, predictions contains, per each graph, a vector with the predictions.
    dist = torch.pdist(predictions, p=p_norm)
    wrong = (dist < epsilon).sum().item()
    failure_rate = wrong / dist.shape[0]
    return failure_rate


def save_results(config: SRExperimentConfig, failure_rates: dict[str, list[float]],
                 random_seeds: list[int]) -> None:
    # Create the results directory
    results_dir = config.save_path
    os.makedirs(results_dir, exist_ok=True)
    # Save the failure rates
    result_path = os.path.join(results_dir, f"{config.name_experiment}_failure_rates.pkl")
    with open(result_path, "wb") as f:
        pickle.dump((failure_rates, random_seeds), f)


def sr_experiment(config_file: str):
    config = load_sr_experiment_config(config_file)
    random_seeds = config.random_seeds
    failure_rates = {family: [] for family in sr_available_families}
    for family in sr_available_families:
        for seed in random_seeds:
            seed_everything(seed)
            failure_rate = sr_individual_experiment(config, seed, family)
            failure_rates[family].append(failure_rate)
    save_results(config, failure_rates, random_seeds)
