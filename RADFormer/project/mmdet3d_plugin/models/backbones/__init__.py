# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
from .vovnet import VoVNet
from .vovnetcp import VoVNetCP
from .eva_vit import EVAViT
from .pointpillars import PointPillarsScatter_futr3d, Radar_dense_encoder_tf
from .radar_encoder import RadarFeatureNet
from .vit import ViT
from .xiacaiyangMLPpianyi import PointPillarsScatter_futr3d3, Radar_dense_encoder_tf3
from .xiacaiyangjuanjipianyi import PointPillarsScatter_futr3d12, Radar_dense_encoder_tf12

