from typing import Optional

import torch
from ogb.graphproppred import Evaluator
from ogb.lsc import PCQM4Mv2Evaluator
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat


class OGBMetric(Metric):
    full_state_update: bool = True
    is_differentiable: Optional[bool] = False

    def __init__(self, ogb_dataset: str):
        super().__init__(compute_on_cpu=True, sync_on_compute=True)
        self.ogb_dataset = ogb_dataset
        self.evaluator = self._get_evaluator()
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")

    def _get_evaluator(self):
        match self.ogb_dataset:
            case "pcqm4mv2":
                return PCQM4Mv2Evaluator()
            case "molhiv" | "molpcba":
                return Evaluator(name=f"ogbg-{self.ogb_dataset}")

    def get_score_name(self):
        match self.ogb_dataset:
            case "pcqm4mv2":
                return "mae"
            case "molpcba":
                return "ap"
            case "molhiv":
                return "rocauc"

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        if preds.dim() == 1:
            preds = preds.unsqueeze(1)
        if target.dim() == 1:
            target = target.unsqueeze(1)
        self.preds.append(preds.detach())
        self.target.append(target.detach())

    def compute(self) -> torch.Tensor:
        # parse inputs. dim_zero_cat is a utility function that concatenates the input along the zeroth dimension
        # basically, it allows to have the same preds and target for distributed and non-distributed training
        preds = dim_zero_cat(self.preds).cpu().numpy()
        target = dim_zero_cat(self.target).cpu().numpy()
        if self.ogb_dataset == "pcqm4mv2":
            preds = preds.ravel()
            target = target.ravel()
        try:
            score = self.evaluator.eval({"y_true": target, "y_pred": preds})[
                self.get_score_name()
            ]
        except RuntimeError as e:
            if "No positively labeled data available" in str(e):
                print(
                    "No positively labeled data available. This makes not possible to compute the ROC-AUC metric. "
                    "Returning zero."
                )
                score = 0
            else:
                raise e
        return torch.tensor(score, device=self.device)

    def plot(self, val=None, ax=None):
        return self._plot(val, ax)
