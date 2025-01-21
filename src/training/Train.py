import os
import pickle
import shutil
from enum import Enum
from typing import Optional

import lightning as L
import pandas as pd
import torch
import yaml
from lightning.fabric.utilities.seed import seed_everything
from lightning.pytorch.callbacks import Checkpoint, ModelCheckpoint

from datasets.BaseDataModule import BaseDataModule
from training.BaseTrainingModule import BaseTrainingModule, StepMode
from training.Configs import ExperimentConfig


class TrainingState(Enum):
    NOT_STARTED = 0
    IN_PROGRESS = 1
    FINISHED = 2


def get_callbacks() -> Optional[list[Checkpoint]]:
    callbacks = []
    # The following checkpoint allows to save the best model based on the validation loss.
    best_model_callback = ModelCheckpoint(
        monitor=f"{StepMode.VALID.value}_loss",
        mode="min",
        save_top_k=1,
        filename="best_model_at_epoch_{epoch}",
    )
    # Checkpoint callback to save the latest model
    latest_model_checkpoint = ModelCheckpoint(
        save_last=True,
        filename="latest_model",
    )
    callbacks.append(best_model_callback)
    callbacks.append(latest_model_checkpoint)
    return callbacks


def get_final_save_path(experiment_config: ExperimentConfig) -> str:
    return os.path.join(
        experiment_config.save_path, f"seed_{experiment_config.random_seed}"
    )


def train_individual(
        experiment_config: ExperimentConfig, random_seed_addition: int = 10
) -> None:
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


def test(experiment_config: ExperimentConfig) -> dict[str, dict]:
    final_save_path = get_final_save_path(experiment_config)
    root_checkpoint_folder, all_checkpoints = get_all_checkpoints(final_save_path)
    checkpoints_results = dict()
    for checkpoint in all_checkpoints:
        # Load the model
        model = experiment_config.model_config.build_model()
        neighborhood_matrices_used = model.get_neighborhood_matrices_used()
        # Build the dataset and the transforms, if they exist in the latter case.
        dataset = experiment_config.dataset_config.build_dataset()
        if experiment_config.train_transforms_config is not None:
            training_transforms = experiment_config.train_transforms_config.build_transforms()
        else:
            training_transforms = None
        data_module = BaseDataModule(
            dataset=dataset,
            batch_size=experiment_config.batch_size,
            num_workers_per_dataloader=experiment_config.num_workers_per_dataloader,
            train_transforms=training_transforms,
            neighborhood_matrices_used=neighborhood_matrices_used,
        )
        training_module = BaseTrainingModule(
            model=model,
            task_modality=dataset.task_modality,
            optimizer_config=experiment_config.optimizer_config,
            scheduler_config=experiment_config.scheduler_config,
            dataset_input_preprocessing_layer=experiment_config.dataset_input_preprocessing_layer_config,
            metric_type=experiment_config.metric_type,
            loss_type=experiment_config.loss_type,
        )
        trainer = L.Trainer(
            max_epochs=experiment_config.max_epochs,
            default_root_dir=final_save_path,
            gradient_clip_val=experiment_config.gradient_clip,  # 0.0 means no gradient clipping
            accumulate_grad_batches=experiment_config.accumulate_grad_batches,  # Usually 1 for no gradient accumulation
            logger=False,
        )
        full_checkpoint = os.path.join(root_checkpoint_folder, checkpoint)
        out_test = trainer.test(model=training_module, datamodule=data_module, ckpt_path=full_checkpoint)[0]
        if checkpoint.startswith("best_model_at_epoch"):
            checkpoints_results['best_model_validation'] = [out_test]
        else:
            checkpoints_results[checkpoint] = [out_test]
    return checkpoints_results


def test_individual(
        experiment_config: ExperimentConfig, random_seed_addition: int = 10) -> None:
    """
    Tests the model for the given experiment configuration. For each trial, the random seed is changed by adding the
    random_seed_addition to the original random seed.
    :param experiment_config:
    :param random_seed_addition:
    :return:
    """
    # First, we get the latest and best checkpoint for each trial.
    checkpoints_results = None
    for trial in range(experiment_config.number_of_trials):
        if checkpoints_results is None:
            checkpoints_results = test(experiment_config)
        else:
            for checkpoint, results in test(experiment_config).items():
                checkpoints_results[checkpoint] += results
        # Change random seed
        experiment_config.random_seed += random_seed_addition
    # Save using pickle
    with open(os.path.join(experiment_config.save_path, "test_results.pkl"), "wb") as f:
        pickle.dump(checkpoints_results, f)


def get_all_checkpoints(save_path: str) -> tuple[str, list[str]]:
    logs_folder = os.path.join(save_path, "lightning_logs")
    versions = [
        int(subpath.split("_")[1])
        for subpath in os.listdir(logs_folder)
        if os.path.isdir(os.path.join(logs_folder, subpath))
    ]
    latest_version = max(
        versions
    )
    training_folder = os.path.join(logs_folder, f"version_{latest_version}")
    checkpoint_folder = os.path.join(training_folder, "checkpoints")
    # Get all checkpoints
    checkpoints = [
        checkpoint
        for checkpoint in os.listdir(checkpoint_folder)
        if (
                os.path.isfile(os.path.join(checkpoint_folder, checkpoint))
                and checkpoint.endswith(".ckpt")
        )
    ]
    return checkpoint_folder, checkpoints


def get_training_state_and_checkpoint(
        save_path: str,
) -> list[TrainingState, Optional[str]]:
    # If the base directory does not exist, training has not started.
    if not os.path.exists(save_path):
        return TrainingState.NOT_STARTED, None
    # Each training attempt is saved in the lightning_logs folder (we refer to the training attempt, and not to
    # experiment with different random seeds).
    logs_folder = os.path.join(save_path, "lightning_logs")
    # If the logs folder does not exist, training has not started and something happened between the creation of the
    # base directory and the creation of the logs folder.
    if not os.path.exists(logs_folder):
        return TrainingState.NOT_STARTED, None
    versions = [
        int(subpath.split("_")[1])
        for subpath in os.listdir(logs_folder)
        if os.path.isdir(os.path.join(logs_folder, subpath))
    ]
    # If there are no versions, training has not started. Note: it is not the only condition to check if training has
    # started.
    if len(versions) == 0:
        return TrainingState.NOT_STARTED, None
    latest_version = max(
        versions
    )  # We always care about the latest version, to make things easier. However, this does
    # not cover all the possible edge cases (e.g., latest version folder exists but no checkpoint to retrieve).
    training_folder = os.path.join(logs_folder, f"version_{latest_version}")
    # Load metrics to see if we find test_metric and test_loss. If we find them, training has finished.
    metrics_file = os.path.join(training_folder, "metrics.csv")
    if not os.path.exists(metrics_file):
        # Remove the folder and raise an error.
        raise ValueError(
            f"Metrics file not found in {save_path} but training started. Remove folder manually."
        )
    metrics = pd.read_csv(metrics_file)
    # Check if the metrics file contains the test_metric and test_loss columns
    if "test_metric" in metrics.columns and "test_loss" in metrics.columns:
        return TrainingState.FINISHED, None
    # If we have not found the test_metric and test_loss columns, we check if we have the checkpoint file.
    checkpoint_folder = os.path.join(training_folder, "checkpoints")
    if not os.path.exists(checkpoint_folder):
        raise ValueError(
            f"Checkpoints folder not found in {save_path} but training started. Remove folder manually."
        )
    # Get the latest checkpoint
    checkpoints = [
        checkpoint
        for checkpoint in os.listdir(checkpoint_folder)
        if (
                os.path.isfile(os.path.join(checkpoint_folder, checkpoint))
                and checkpoint.endswith(".ckpt")
                and checkpoint.startswith("best_model_at_epoch")
        )
    ]
    if len(checkpoints) > 1:
        raise ValueError(f"More than one checkpoint found in {checkpoint_folder}.")
    if len(checkpoints) == 0:
        raise ValueError(f"No checkpoint found in {save_path}.")
    return TrainingState.IN_PROGRESS, os.path.join(checkpoint_folder, checkpoints[0])


def train(experiment_config: ExperimentConfig) -> None:
    # First of all, we seed everything to ensure reproducibility.
    seed_everything(experiment_config.random_seed)
    # Set medium precision to speed up training.
    torch.set_float32_matmul_precision("medium")
    # Now, we set the save path for the model taking into account the random seed. This way,
    # different trials will be saved in different directories.
    final_save_path = get_final_save_path(experiment_config)
    # If the directory already exists, we resume the training if it has not finished.
    training_state, checkpoint_path = get_training_state_and_checkpoint(final_save_path)
    if training_state == TrainingState.FINISHED:
        print(f"Training already finished in {final_save_path}. Skipping...")
    else:
        if training_state == TrainingState.NOT_STARTED:
            # First, we remove the final save path if it exists.
            if os.path.exists(final_save_path):
                print(f"Removing existing directory {final_save_path}")
                shutil.rmtree(final_save_path)
            # Create the path and save the experiment config as a yaml
            os.makedirs(final_save_path, exist_ok=True)
            with open(
                    os.path.join(final_save_path, "experiment_config.yaml"), "w"
            ) as file:
                yaml.dump(experiment_config, file)
        # We build the model, dataset, training datamodule, and trainer to perform training using the Lightning
        # framework.
        model = experiment_config.model_config.build_model()
        dataset = experiment_config.dataset_config.build_dataset()
        if experiment_config.train_transforms_config is not None:
            training_transforms = experiment_config.train_transforms_config.build_transforms()
        else:
            training_transforms = None
        data_module = BaseDataModule(
            dataset=dataset,
            batch_size=experiment_config.batch_size,
            num_workers_per_dataloader=experiment_config.num_workers_per_dataloader,
            train_transforms=training_transforms,
        )
        training_module = BaseTrainingModule(
            model=model,
            task_modality=dataset.task_modality,
            optimizer_config=experiment_config.optimizer_config,
            scheduler_config=experiment_config.scheduler_config,
            dataset_input_preprocessing_layer=experiment_config.dataset_input_preprocessing_layer_config,
            metric_type=experiment_config.metric_type,
            loss_type=experiment_config.loss_type,
        )
        trainer = L.Trainer(
            max_epochs=experiment_config.max_epochs,
            callbacks=get_callbacks(),
            default_root_dir=final_save_path,
            gradient_clip_val=experiment_config.gradient_clip,  # 0.0 means no gradient clipping
            accumulate_grad_batches=experiment_config.accumulate_grad_batches,  # Usually 1 for no gradient accumulation
        )
        # 1. Perform training. If checkpoint_path is not None, we resume training. Else, we start from scratch.
        trainer.fit(
            model=training_module, datamodule=data_module, ckpt_path=checkpoint_path
        )
        # 2. Get the best model, if model callback is used. If not, use the model after training.
        if trainer.checkpoint_callback is not None:
            best_model = BaseTrainingModule.load_from_checkpoint(
                trainer.checkpoint_callback.best_model_path
            )
        else:
            best_model = training_module
        # 2. Perform evaluation
        trainer.test(model=best_model, datamodule=data_module)
