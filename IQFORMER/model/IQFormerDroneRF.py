import torch
import torch.nn as nn
from model.IQFormer import IQFormer


class IQFormerDroneRF(nn.Module):
    """
    IQFormer适配DroneRF：加载预训练backbone，替换分类头，新增RF估计头
    """
    def __init__(self, num_classes=13, num_rf_params=3,
                 layers=[2, 3, 2], embed_dims=[64, 64, 64],
                 drop_rate=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dims[-1]

        # 构建backbone（与预训练配置一致）
        self.backbone = IQFormer(
            layers=layers, embed_dims=embed_dims,
            mlp_ratios=4, act_layer=nn.GELU,
            num_classes=11,  # 临时值，会被覆盖
            down_patch_size=3, down_stride=2, down_pad=1,
            drop_rate=drop_rate, drop_path_rate=0.,
            use_layer_scale=False, layer_scale_init_value=1e-5,
            fork_feat=False, vit_num=1
        )

        # 替换分类头
        self.backbone.head = nn.Linear(self.embed_dim, num_classes)

        # RF参数估计头
        self.rf_head = nn.Sequential(
            nn.Linear(self.embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_rf_params)
        )

    def extract_features(self, x, stft_input):
        """提取backbone的64维特征向量（分类头之前）"""
        x = self.backbone.BN(x)
        stft_input = self.backbone.BN_stft(stft_input)
        x = self.backbone.patch_embedIQ(x)
        stft_input = torch.squeeze(self.backbone.patch_embedSTFT(stft_input))
        x = self.backbone.fusion(x, stft_input)
        x, _ = self.backbone.patch_LSTM(x.permute(0, 2, 1))
        x = self.backbone.forward_tokens(x.permute(0, 2, 1))
        x = self.backbone.norm(x)
        return self.backbone.globalavgpool(x)  # [B, 64]

    def forward(self, x, stft_input):
        features = self.extract_features(x, stft_input)
        cls_out = self.backbone.head(features)
        rf_out = self.rf_head(features)
        return cls_out, rf_out

    def forward_cls(self, x, stft_input):
        """仅分类输出（推理时用）"""
        features = self.extract_features(x, stft_input)
        return self.backbone.head(features)

    def load_pretrained(self, pretrained_path, device='cpu'):
        """加载预训练backbone权重，跳过head（shape不匹配）"""
        pretrained_dict = torch.load(pretrained_path, map_location=device)
        model_dict = self.backbone.state_dict()

        # 过滤掉shape不匹配的key（主要是head.weight和head.bias）
        loaded = 0
        skipped = 0
        pretrained_filtered = {}
        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                pretrained_filtered[k] = v
                loaded += 1
            else:
                skipped += 1

        model_dict.update(pretrained_filtered)
        self.backbone.load_state_dict(model_dict)
        print(f'Loaded {loaded} keys from pretrained, skipped {skipped} keys (head mismatch)')
        return loaded, skipped
