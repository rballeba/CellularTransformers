import os
from typing import Optional

import torch
import yaml

import lightning as L
from lightning.fabric.utilities.seed import seed_everything
from lightning.pytorch.callbacks import Checkpoint, ModelCheckpoint

from datasets.BaseDataModule import BaseDataModule
from training.BaseTrainingModule import BaseTrainingModule, StepMode
from training.Configs import ExperimentConfig


def get_callbacks() -> Optional[list[Checkpoint]]:
    callbacks = []
    # The following checkpoint allows to save the best model based on the validation loss.
    best_model_callback = ModelCheckpoint(
        monitor=f"{StepMode.VALID.value}_loss",
        mode="min",
        save_top_k=1,
        filename="best_model_at_epoch_{epoch}",
    )
    callbacks.append(best_model_callback)
    return callbacks


def get_final_save_path(experiment_config: ExperimentConfig) -> str:
    return os.path.join(experiment_config.save_path, f"seed_{experiment_config.random_seed}")


def train_individual(experiment_config: ExperimentConfig, random_seed_addition: int = 10) -> None:
    """
    Trains the model for the given experiment configuration. For each trial, the random seed is changed by adding the
    random_seed_addition to the original random seed.
    :param experiment_config: ExperimentConfig The configuration for the experiment.
    :param random_seed_addition: int The value to be added to the random seed for each trial. Cannot be 0.
    """
    assert random_seed_addition != 0, "random_seed_addition must be different from 0."
    number_of_trials = experiment_config.number_of_trials
    for trial in range(number_of_trials):
        train(experiment_config)
        # Change random seed
        experiment_config.random_seed += random_seed_addition


def resume_training(experiment_config: ExperimentConfig) -> None:
    # Get latest checkpoint
    final_save_path = get_final_save_path(experiment_config)
    # TODO: Complete # TODO
    checkpoints = []


def train(experiment_config: ExperimentConfig) -> None:
    # First of all, we seed everything to ensure reproducibility.
    seed_everything(experiment_config.random_seed)
    # Set medium precision to speed up training.
    torch.set_float32_matmul_precision('medium')
    # Now, we set the save path for the model taking into account the random seed. This way,
    # different trials will be saved in different directories.
    final_save_path = get_final_save_path(experiment_config)
    # If the directory already exists, we resume the training if it has not finished.
    if os.path.exists(final_save_path):
        resume_training(experiment_config)
    else:
        # Create the path and save the experiment config as a yaml
        os.makedirs(final_save_path, exist_ok=True)
        with open(os.path.join(final_save_path, "experiment_config.yaml"), "w") as file:
            yaml.dump(experiment_config, file)
        # We build the model, dataset, training datamodule, and trainer to perform training using the Lightning
        # framework.
        model = experiment_config.model_config.build_model()
        dataset = experiment_config.dataset_config.build_dataset()
        data_module = BaseDataModule(
            dataset=dataset,
            batch_size=experiment_config.batch_size,
            num_workers_per_dataloader=experiment_config.num_workers_per_dataloader
        )
        training_module = BaseTrainingModule(
            model=model,
            task_modality=dataset.task_modality,
            optimizer_config=experiment_config.optimizer_config,
            scheduler_config=experiment_config.scheduler_config,
        )
        trainer = L.Trainer(
            max_epochs=experiment_config.max_epochs,
            callbacks=get_callbacks(),
            default_root_dir=final_save_path,
            gradient_clip_val=experiment_config.gradient_clip,  # 0.0 means no gradient clipping
            accumulate_grad_batches=experiment_config.accumulate_grad_batches  # Usually 1 for no gradient accumulation
        )
        # 1. Perform training
        trainer.fit(model=training_module, datamodule=data_module)
        # 2. Get the best model, if model callback is used. If not, use the model after training.
        if trainer.checkpoint_callback is not None:
            best_model = BaseTrainingModule.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
        else:
            best_model = training_module
        # 2. Perform evaluation
        trainer.test(model=best_model, datamodule=data_module)
