import torch
import torch.nn as nn  # noqa
import torch.nn.functional as F

from modules.adapters import add_lora, load_lora_state_dict, lora_state_dict
from modules.backbone import Backbone


class AdapTS(nn.Module):
    def __init__(
        self,
        adapter_layers: list[int],
        backbone: str = "hiera_tiny_224",
        lora_rank: int = 8,
        lora_alpha: float = 16,
        lora_targets=("proj", "qkv"),
        init_a: str = "kaiming_uniform",
        init_b: str = "normal",
        init_b_std: float | None = None,
    ):
        super().__init__()
        init = {"init_a": init_a, "init_b": init_b, "init_b_std": init_b_std}
        self.config = {
            "adapter_layers": list(adapter_layers),
            "backbone": backbone,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_targets": list(lora_targets),
            **init,
        }
        self.adapter_layers = adapter_layers

        self.backbone = Backbone(backbone, max_block=max(adapter_layers))
        unknown = set(adapter_layers) - self.backbone.channels.keys()
        if unknown:
            raise ValueError(f"unknown adapter layers {sorted(unknown)}")

        for i in adapter_layers:
            # blocks start with 0, but adapter layers start with 1
            add_lora(
                self.backbone.blocks[i - 1],
                targets=tuple(lora_targets),
                r=lora_rank,
                alpha=lora_alpha,
                **init,
            )

        # freeze the trunk, keep LoRA trainable, leave Hiera in eval kernels
        self.backbone.train(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # Backbone.train keeps the trunk frozen and toggles LoRA trainability.
        self.backbone.train(mode)
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def save(self, path):
        # the frozen backbone comes from pretrained weights, no need to store it
        torch.save(
            {
                "config": self.config,
                "lora": lora_state_dict(self.backbone),
            },
            path,
        )

    @classmethod
    def from_checkpoint(cls, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["config"])
        load_lora_state_dict(model.backbone, ckpt["lora"])
        return model

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            teacher = self.backbone(x, self.adapter_layers, lora=False)
        student = self.backbone(x, self.adapter_layers, lora=True)
        if not self.training:
            return self.post_process(teacher, student, x.shape[-2:])

        return (teacher, student)

    def post_process(self, t_feat, s_feat, output_shape) -> torch.Tensor:
        """
        This method actually produces the anomaly maps for evalution purposes

        Args:
            - t_feat: teacher features maps
            - s_feat: student features maps

        Returns:
            - anomaly maps

        """

        score_maps = 1.0
        for j in t_feat:
            t_feat[j] = F.normalize(t_feat[j], dim=1)
            s_feat[j] = F.normalize(s_feat[j], dim=1)
            sm = torch.sum((t_feat[j] - s_feat[j]) ** 2, 1, keepdim=True)
            sm = F.interpolate(
                sm, size=output_shape, mode="bilinear", align_corners=False
            )
            score_maps = score_maps * sm

        anomaly_scores = torch.max(score_maps.view(score_maps.size(0), -1), dim=1)[0]
        return score_maps, anomaly_scores
