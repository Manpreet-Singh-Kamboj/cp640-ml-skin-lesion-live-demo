import torch
import torch.nn as nn
import timm


class SkinLesionModel(nn.Module):
    """Multi-task model: EfficientNet-B4 backbone + optional ViT branch.

    Two output heads:
      1) 7-class diagnosis (logits, no softmax)
      2) binary melanoma detection (single logit, no sigmoid)

    When use_vit=True, features from both branches are concatenated
    before the heads. Otherwise it's just EfficientNet.
    """

    def __init__(self, backbone="efficientnet_b4", num_classes=7,
                 use_vit=False, vit_model="vit_small_patch16_224",
                 pretrained=True, dropout=0.3):
        super().__init__()
        self.use_vit = use_vit

        # ── EfficientNet branch ────────────────────────────────
        self.efficientnet = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0  # 0 = remove classifier, keep feature extractor
        )
        eff_feat_dim = self.efficientnet.num_features  # 1792 for B4

        # ── ViT branch (optional) ──────────────────────────────
        feat_dim = eff_feat_dim
        if use_vit:
            self.vit = timm.create_model(
                vit_model, pretrained=pretrained, num_classes=0
            )
            vit_feat_dim = self.vit.num_features  # 384 for ViT-Small
            feat_dim = eff_feat_dim + vit_feat_dim

        # ── Classification heads ───────────────────────────────
        self.dropout = nn.Dropout(dropout)
        self.fc_7class = nn.Linear(feat_dim, num_classes)
        self.fc_binary = nn.Linear(feat_dim, 1)

        self._init_heads()

    def _init_heads(self):
        for fc in [self.fc_7class, self.fc_binary]:
            nn.init.xavier_uniform_(fc.weight)
            nn.init.zeros_(fc.bias)

    def forward(self, x, x_vit=None):
        """
        Args:
            x: input image tensor for EfficientNet (B, 3, H, W)
            x_vit: optional separate input for ViT (B, 3, 224, 224)
                   if None and use_vit=True, x is resized automatically
        """
        features = self.efficientnet(x)

        if self.use_vit:
            if x_vit is None:
                # Resize on the fly — not ideal for speed but keeps the
                # interface simple for ablation toggling
                x_vit = nn.functional.interpolate(x, size=(224, 224),
                                                  mode="bilinear",
                                                  align_corners=False)
            vit_features = self.vit(x_vit)
            features = torch.cat([features, vit_features], dim=1)

        features = self.dropout(features)
        logits_7class = self.fc_7class(features)
        logits_binary = self.fc_binary(features)

        return logits_7class, logits_binary


def get_param_groups(model, lr, lr_backbone_factor=0.1):
    """Discriminative learning rates: lower for pretrained backbone,
    higher for the new heads.

    Returns parameter groups suitable for torch.optim.AdamW.
    """
    backbone_params = []
    head_params = []

    backbone_names = {"efficientnet", "vit"}

    for name, param in model.named_parameters():
        if any(bn in name for bn in backbone_names):
            backbone_params.append(param)
        else:
            head_params.append(param)

    return [
        {"params": backbone_params, "lr": lr * lr_backbone_factor},
        {"params": head_params, "lr": lr},
    ]


def build_model(config):
    """Construct model from config dict."""
    return SkinLesionModel(
        backbone=config["model"]["backbone"],
        num_classes=config["model"]["num_classes"],
        use_vit=config["model"]["use_vit"],
        vit_model=config["model"]["vit_model"],
        pretrained=config["model"]["pretrained"],
        dropout=config["model"]["dropout"],
    )
