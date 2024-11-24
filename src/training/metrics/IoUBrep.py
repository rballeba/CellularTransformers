from enum import Enum

import torch
from torchmetrics import Metric


class IoUType(Enum):
    MEAN = "mean"
    PER_CLASS = "per_class"


class IoUBrep(Metric):
    def __init__(self, num_classes: int, iou_type: IoUType):
        super().__init__()
        self.num_classes = num_classes
        self.iou_type = iou_type
        self.add_state("num_faces", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("num_faces_correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("per_class_intersections", default=torch.zeros(self.num_classes), dist_reduce_fx="sum")
        self.add_state("per_class_unions", default=torch.zeros(self.num_classes), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        # Get predicted classes
        predicted_classes = torch.argmax(preds, dim=1)
        correct = (target == predicted_classes)
        # Update states
        num_faces_batch = target.size(0)
        for i in range(self.num_classes):
            selected = (predicted_classes == i)
            selected_correct = (correct & selected)
            labelled = (target == i)
            union = labelled | selected
            self.per_class_intersections[i] += torch.sum(selected_correct)
            self.per_class_unions[i] += torch.sum(union)
        self.num_faces += num_faces_batch
        self.num_faces_correct += torch.sum(correct)

    def compute(self) -> torch.Tensor:
        if self.iou_type == IoUType.MEAN:
            mean_iou = torch.tensor(0.0, device=self.device)
        elif self.iou_type == IoUType.PER_CLASS:
            per_class_iou = torch.zeros(self.num_classes, device=self.device)
        else:
            raise ValueError(f"Unsupported IoU type: {self.iou_type}")
        for i in range(self.num_classes):
            if self.per_class_unions[i] > 0:
                iou = self.per_class_intersections[i] / self.per_class_unions[i]
            else:
                # Should never come here with the full dataset
                iou = torch.tensor(1.0, device=self.device)
            if self.iou_type == IoUType.MEAN:
                mean_iou += iou
            elif self.iou_type == IoUType.PER_CLASS:
                per_class_iou[i] = iou
        if self.iou_type == IoUType.MEAN:
            return mean_iou / self.num_classes
        elif self.iou_type == IoUType.PER_CLASS:
            return per_class_iou
