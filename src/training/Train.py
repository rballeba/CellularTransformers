from typing import Optional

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


def train_individual(experiment_config: ExperimentConfig) -> None:
    # First of all, we seed everything to ensure reproducibility.
    seed_everything(experiment_config.random_seed)
    # We build the model, dataset, training datamodule, and trainer to perform training using the Lightning framework.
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
        default_root_dir=experiment_config.save_path,
        gradient_clip_val=experiment_config.gradient_clip,  # 0.0 means no gradient clipping
        accumulate_grad_batches=experiment_config.accumulate_grad_batches # Usually 1 for no gradient accumulation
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
