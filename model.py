import torch
import torch.nn as nn  # noqa
import torch.nn.functional as F

from modules.adapters import LoraLayer, add_lora
from modules.backbone import Backbone


class AdapTS(nn.Module):
    def __init__(
        self,
        adapter_layers: list[int],
        backbone: str = "hiera_tiny_224",
    ):
        super().__init__()
        # self.config = {
        #     "adapter_layers": list(adapter_layers),
        #     "adapter_ratio": adapter_ratio,
        #     "backbone": backbone,
        # }
        self.adapter_layers = adapter_layers

        self.backbone = Backbone(backbone, max_block=max(adapter_layers))
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        self.student = Backbone(backbone, max_block=max(adapter_layers))

        for i in adapter_layers:
            add_lora(self.student.blocks[i - 1], targets=("proj", "qkv"), r=8, alpha=16) #blocks start with 0, but adapter layers start with 1

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.requires_grad_(False)
        self.student.requires_grad_(False)
        if mode:
            for m in self.student.modules():
                if isinstance(m, LoraLayer):
                    m.A.requires_grad_(True)
                    m.B.requires_grad_(True)
        return self

    def save(self, path):
        # the frozen backbone comes from pretrained weights, no need to store it
        torch.save(
            {
                "config": self.config,
                "adapters": self.adapters.state_dict(),
            },
            path,
        )

    @classmethod
    def from_checkpoint(cls, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["config"])
        model.adapters.load_state_dict(ckpt["adapters"])
        return model

    def forward(self, x: torch.Tensor):
        teacher = self.backbone(x, self.adapter_layers)
        student = self.student(x, self.adapter_layers)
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

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        score_maps = torch.tensor([1.0], device=device)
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
