# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
#  Modified by Shihao Wang
# ------------------------------------------------------------------------
import torch
import torch.nn as nn
from mmcv.cnn import Linear, bias_init_with_prob
import numpy as np
from mmcv.runner import force_fp32
from mmdet.core import (build_assigner, build_sampler, multi_apply,
                        reduce_mean)
from mmdet.models.utils import build_transformer
from mmdet.models import HEADS, build_loss
from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
from mmdet.models.utils.transformer import inverse_sigmoid
from mmdet3d.core.bbox.coders import build_bbox_coder
from projects.mmdet3d_plugin.core.bbox.util import normalize_bbox
import math
from mmdet.models.utils import NormedLinear
from projects.mmdet3d_plugin.models.utils.positional_encoding import pos2posemb3d, pos2posemb1d, nerf_positional_encoding
from projects.mmdet3d_plugin.models.utils.misc import MLN, topk_gather, transform_reference_points, memory_refresh, SELayer_Linear
from einops import rearrange
from projects.mmdet3d_plugin.models.dense_heads.WeightGenerator import WeightGenerator,BasicBlock2D

def pos2embed(pos, num_pos_feats=128, temperature=10000):
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = 2 * (dim_t // 2) / num_pos_feats + 1
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb

@HEADS.register_module()
class RCTransHead5012(AnchorFreeHead):
    """Implements the DETR transformer head.
    See `paper: End-to-End Object Detection with Transformers
    <https://arxiv.org/pdf/2005.12872>`_ for details.
    Args:
        num_classes (int): Number of categories excluding the background.
        in_channels (int): Number of channels in the input feature map.
        num_query (int): Number of query in Transformer.
        num_reg_fcs (int, optional): Number of fully-connected layers used in
            `FFN`, which is then used for the regression head. Default 2.
        transformer (obj:`mmcv.ConfigDict`|dict): Config for transformer.
            Default: None.
        sync_cls_avg_factor (bool): Whether to sync the avg_factor of
            all ranks. Default to False.
        positional_encoding (obj:`mmcv.ConfigDict`|dict):
            Config for position encoding.
        loss_cls (obj:`mmcv.ConfigDict`|dict): Config of the
            classification loss. Default `CrossEntropyLoss`.
        loss_bbox (obj:`mmcv.ConfigDict`|dict): Config of the
            regression loss. Default `L1Loss`.
        loss_iou (obj:`mmcv.ConfigDict`|dict): Config of the
            regression iou loss. Default `GIoULoss`.
        tran_cfg (obj:`mmcv.ConfigDict`|dict): Training config of
            transformer head.
        test_cfg (obj:`mmcv.ConfigDict`|dict): Testing config of
            transformer head.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """
    _version = 2

    def __init__(self,
                 point_cloud_range,
                 num_classes,
                 in_channels_img=256,
                 in_channels_radar=64,
                 in_channels=256,
                 stride=16,
                 embed_dims=256,
                 num_query=100,
                 num_reg_fcs=2,
                 memory_len=1024,
                 topk_proposals=256,
                 num_propagated=256,
                 with_dn=True,
                 with_ego_pos=True,
                 match_with_velo=True,
                 match_costs=None,
                 transformer=None,
                 sync_cls_avg_factor=False,
                 code_weights=None,
                 bbox_coder=None,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
                 loss_iou=dict(type='GIoULoss', loss_weight=2.0),
                 train_cfg=dict(
                     assigner=dict(
                         type='HungarianAssigner3D',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0)),),
                 test_cfg=dict(max_per_img=100),
                 depth_step=0.8,
                 depth_num=64,
                 hidden_dim=256,
                 LID=False,
                 depth_start = 1,
                 position_range=[-65, -65, -8.0, 65, 65, 8.0],
                 scalar = 5,
                 noise_scale = 0.4,
                 noise_trans = 0.0,
                 dn_weight = 1.0,
                 split = 0.5,
                 init_cfg=None,
                 normedlinear=False,
                 **kwargs):
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since it brings inconvenience when the initialization of
        # `AnchorFreeHead` is called.
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]

        self.code_weights = self.code_weights[:self.code_size]

        if match_costs is not None:
            self.match_costs = match_costs
        else:
            self.match_costs = self.code_weights
        if point_cloud_range is not None:
            self.point_cloud_range = point_cloud_range

        self.bg_cls_weight = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor
        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is RCTransHead):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight

        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assigner = train_cfg['assigner']


            self.assigner = build_assigner(assigner)
            # DETR sampling=False, so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)

        self.num_query = num_query
        self.num_classes = num_classes
        self.in_channels_img = in_channels_img
        self.in_channels_radar = in_channels_radar
        self.memory_len = memory_len
        self.topk_proposals = topk_proposals
        self.num_propagated = num_propagated
        self.with_dn = with_dn
        self.with_ego_pos = with_ego_pos
        self.match_with_velo = match_with_velo
        self.num_reg_fcs = num_reg_fcs
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.embed_dims = embed_dims
        self.depth_step = depth_step
        self.depth_num = depth_num
        self.hidden_dim = hidden_dim
        self.position_dim = depth_num * 3
        self.LID = LID
        self.depth_start = depth_start
        self.stride=stride

        self.scalar = scalar
        self.bbox_noise_scale = noise_scale
        self.bbox_noise_trans = noise_trans
        self.dn_weight = dn_weight
        self.split = split 
        self.prune_number = 3
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.num_pred = 6
        self.normedlinear = normedlinear
        super(RCTransHead5012, self).__init__(num_classes, in_channels, init_cfg = init_cfg)

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_iou = build_loss(loss_iou)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1

        self.transformer = build_transformer(transformer)

        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights), requires_grad=False)

        self.match_costs = nn.Parameter(torch.tensor(
            self.match_costs), requires_grad=False)

        self.bbox_coder = build_bbox_coder(bbox_coder)

        self.pc_range = nn.Parameter(torch.tensor(
            self.bbox_coder.pc_range), requires_grad=False)

        self.position_range = nn.Parameter(torch.tensor(
            position_range), requires_grad=False)
        
        layers = []
        layers.append(BasicBlock2D(in_channels,in_channels, kernel_size=3, padding=1, bias=False))
        layers.append(nn.Conv2d(in_channels=in_channels, out_channels=1, kernel_size=3, padding=1))
        self.heatmap_head = nn.Sequential(*layers)
        for p in self.heatmap_head.parameters():
            p.requires_grad = False
        
        if self.LID:
            index  = torch.arange(start=0, end=self.depth_num, step=1).float()
            index_1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index_1
        else:
            index  = torch.arange(start=0, end=self.depth_num, step=1).float()
            bin_size = (self.position_range[3] - self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index

        self.coords_d = nn.Parameter(coords_d, requires_grad=False)

        self._init_layers()
        self.reset_memory()
        self.weight_generator = WeightGenerator()

    def _init_layers(self):
        """Initialize layers of the transformer head."""

        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        if self.normedlinear:
            cls_branch.append(NormedLinear(self.embed_dims, self.cls_out_channels))
        else:
            cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)

        self.cls_branches = nn.ModuleList(
            [fc_cls for _ in range(self.num_pred)])
        self.reg_branches = nn.ModuleList(
            [reg_branch for _ in range(self.num_pred)])

        self.memory_embed_img = nn.Sequential(
                # nn.Linear(self.in_channels_img, self.embed_dims),
                nn.Conv2d(self.in_channels_img, self.embed_dims, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims, self.embed_dims, 3, padding=1),

            )
        
        self.memory_embed_radar = nn.Sequential(
                nn.Conv2d(self.in_channels_radar, self.embed_dims, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims, self.embed_dims, 3, padding=1),

            )
        
        self.bev_embedding = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )

        self.rv_embedding = nn.Sequential(
            nn.Linear(self.depth_num * 3, self.hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim)
        )

        # can be replaced with MLN
        self.reference_points = nn.Embedding(self.num_query, 3)
        if self.num_propagated > 0:
            self.pseudo_reference_points = nn.Embedding(self.num_propagated, 3)

        self.time_embedding = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.LayerNorm(self.embed_dims)
        )

        # encoding ego pose
        if self.with_ego_pos:
            self.ego_pose_pe = MLN(180)
            self.ego_pose_memory = MLN(180)

    def init_weights(self):
        """Initialize weights of the transformer head."""
        # The initialization for transformer is important
        nn.init.uniform_(self.reference_points.weight.data, 0, 1)
        if self.num_propagated > 0:
            nn.init.uniform_(self.pseudo_reference_points.weight.data, 0, 1)
            self.pseudo_reference_points.weight.requires_grad = False

        self.transformer.init_weights()
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)


    def reset_memory(self):
        self.memory_embedding = None
        self.memory_reference_point = None
        self.memory_timestamp = None
        self.memory_egopose = None
        self.memory_velo = None

    def pre_update_memory(self, data):
        x = data['prev_exists']
        B = x.size(0)
        # refresh the memory when the scene changes
        if self.memory_embedding is None:
            self.memory_embedding = x.new_zeros(B, self.memory_len, self.embed_dims)
            self.memory_reference_point = x.new_zeros(B, self.memory_len, 3)
            self.memory_timestamp = x.new_zeros(B, self.memory_len, 1)
            self.memory_egopose = x.new_zeros(B, self.memory_len, 4, 4)
            self.memory_velo = x.new_zeros(B, self.memory_len, 2)
        else:
            self.memory_timestamp += data['timestamp'].unsqueeze(-1).unsqueeze(-1)
            self.memory_egopose = data['ego_pose_inv'].unsqueeze(1) @ self.memory_egopose
            self.memory_reference_point = transform_reference_points(self.memory_reference_point, data['ego_pose_inv'], reverse=False)
            self.memory_timestamp = memory_refresh(self.memory_timestamp[:, :self.memory_len], x)
            self.memory_reference_point = memory_refresh(self.memory_reference_point[:, :self.memory_len], x)
            self.memory_embedding = memory_refresh(self.memory_embedding[:, :self.memory_len], x)
            self.memory_egopose = memory_refresh(self.memory_egopose[:, :self.memory_len], x)
            self.memory_velo = memory_refresh(self.memory_velo[:, :self.memory_len], x)
        
        # for the first frame, padding pseudo_reference_points (non-learnable)
        if self.num_propagated > 0:
            pseudo_reference_points = self.pseudo_reference_points.weight * (self.pc_range[3:6] - self.pc_range[0:3]) + self.pc_range[0:3]
            self.memory_reference_point[:, :self.num_propagated]  = self.memory_reference_point[:, :self.num_propagated] + (1 - x).view(B, 1, 1) * pseudo_reference_points
            self.memory_egopose[:, :self.num_propagated]  = self.memory_egopose[:, :self.num_propagated] + (1 - x).view(B, 1, 1, 1) * torch.eye(4, device=x.device)

    def post_update_memory(self, data, rec_ego_pose, all_cls_scores, all_bbox_preds, outs_dec, mask_dict, img_metas):
        if self.training and mask_dict and mask_dict['pad_size'] > 0:
            rec_reference_points = all_bbox_preds[:, :, mask_dict['pad_size']:, :3][-1]
            rec_velo = all_bbox_preds[:, :, mask_dict['pad_size']:, -2:][-1]
            rec_memory = outs_dec[:, :, mask_dict['pad_size']:, :][-1]
            rec_score = all_cls_scores[:, :, mask_dict['pad_size']:, :][-1].sigmoid().topk(1, dim=-1).values[..., 0:1]
            rec_timestamp = torch.zeros_like(rec_score, dtype=torch.float64)
        else:
            rec_reference_points = all_bbox_preds[..., :3][-1]
            rec_velo = all_bbox_preds[..., -2:][-1]
            rec_memory = outs_dec[-1]
            rec_score = all_cls_scores[-1].sigmoid().topk(1, dim=-1).values[..., 0:1]
            rec_timestamp = torch.zeros_like(rec_score, dtype=torch.float64)
        
        # topk proposals
        _, topk_indexes = torch.topk(rec_score, self.topk_proposals, dim=1)
        rec_timestamp = topk_gather(rec_timestamp, topk_indexes)
        rec_reference_points = topk_gather(rec_reference_points, topk_indexes).detach()
        rec_memory = topk_gather(rec_memory, topk_indexes).detach()
        rec_ego_pose = topk_gather(rec_ego_pose, topk_indexes)
        rec_velo = topk_gather(rec_velo, topk_indexes).detach()

        self.memory_embedding = torch.cat([rec_memory, self.memory_embedding], dim=1)
        self.memory_timestamp = torch.cat([rec_timestamp, self.memory_timestamp], dim=1)
        self.memory_egopose= torch.cat([rec_ego_pose, self.memory_egopose], dim=1)
        if 'radar_aug_matrix' in img_metas[0].keys():
            rec_reference_points_list = []
            bz = len(img_metas)
            for i in range(bz):
                temp_matrix = torch.from_numpy(img_metas[i]['radar_aug_matrix']).float().to(rec_reference_points.device)
                temp_ori = torch.inverse(temp_matrix[:3,:3]).matmul((rec_reference_points[i]-temp_matrix[:3, 3]).transpose(1,0)).transpose(1,0) 
                rec_reference_points_list.append(temp_ori)
            rec_reference_points = torch.stack(rec_reference_points_list)
        self.memory_reference_point = torch.cat([rec_reference_points, self.memory_reference_point], dim=1)
        self.memory_velo = torch.cat([rec_velo, self.memory_velo], dim=1)
        self.memory_reference_point = transform_reference_points(self.memory_reference_point, data['ego_pose'], reverse=False)
        self.memory_timestamp -= data['timestamp'].unsqueeze(-1).unsqueeze(-1)
        self.memory_egopose = data['ego_pose'].unsqueeze(1) @ self.memory_egopose

    def temporal_alignment(self, tgt, reference_points, img_metas):
        B = tgt.size(0)
        if 'radar_aug_matrix' in img_metas[0].keys():
            memory_reference_point_list = []
            bz = len(img_metas)
            for i in range(bz):
                temp_matrix = torch.from_numpy(img_metas[i]['radar_aug_matrix']).float().to(reference_points.device)
                temp_aug = temp_matrix[:3,:3].matmul(self.memory_reference_point[i].transpose(1,0)).transpose(1,0) + temp_matrix[:3, 3]
                memory_reference_point_list.append(temp_aug)
            memory_reference_point = torch.stack(memory_reference_point_list)
            temp_reference_point = (memory_reference_point - self.pc_range[:3]) / (self.pc_range[3:6] - self.pc_range[0:3]) 
        else:
            temp_reference_point = (self.memory_reference_point - self.pc_range[:3]) / (self.pc_range[3:6] - self.pc_range[0:3])

        temp_bevpos, temp_rvpos = self.query_embed(temp_reference_point, img_metas)
        # temp_pos = bev_query_embeds + rv_query_embeds

        temp_memory = self.memory_embedding
        rec_ego_pose = torch.eye(4, device=tgt.device).unsqueeze(0).unsqueeze(0).repeat(B, tgt.size(1), 1, 1)

        if self.with_ego_pos:
            rec_ego_motion = torch.cat([torch.zeros_like(reference_points[...,:3]), rec_ego_pose[..., :3, :].flatten(-2)], dim=-1)
            rec_ego_motion = nerf_positional_encoding(rec_ego_motion)
            tgt = self.ego_pose_memory(tgt, rec_ego_motion)

            memory_ego_motion = torch.cat([self.memory_velo, self.memory_timestamp, self.memory_egopose[..., :3, :].flatten(-2)], dim=-1).float()
            memory_ego_motion = nerf_positional_encoding(memory_ego_motion)
            temp_bevpos = self.ego_pose_pe(temp_bevpos, memory_ego_motion)
            temp_rvpos = self.ego_pose_pe(temp_rvpos, memory_ego_motion)

            temp_memory = self.ego_pose_memory(temp_memory, memory_ego_motion)

        temp_bevpos += self.time_embedding(pos2posemb1d(self.memory_timestamp).float())
        temp_rvpos += self.time_embedding(pos2posemb1d(self.memory_timestamp).float())


        if self.num_propagated > 0:
            tgt = torch.cat([tgt, temp_memory[:, :self.num_propagated]], dim=1)
            
            reference_points = torch.cat([reference_points, temp_reference_point[:, :self.num_propagated]], dim=1)
            rec_ego_pose = torch.eye(4, device=tgt.device).unsqueeze(0).unsqueeze(0).repeat(B, tgt.shape[1]+self.num_propagated, 1, 1)
            temp_memory = temp_memory[:, self.num_propagated:]


        return tgt, reference_points, temp_memory, temp_bevpos, temp_rvpos, rec_ego_pose

    def temporal_alignment_pos(self, query_bevpos, query_rvpos, reference_points):
        B = query_bevpos.size(0)
        rec_ego_pose = torch.eye(4, device=query_bevpos.device).unsqueeze(0).unsqueeze(0).repeat(B, query_bevpos.size(1), 1, 1)
        if self.with_ego_pos:
            rec_ego_motion = torch.cat([torch.zeros_like(reference_points[...,:3]), rec_ego_pose[..., :3, :].flatten(-2)], dim=-1)
            rec_ego_motion = nerf_positional_encoding(rec_ego_motion)
            query_bevpos = self.ego_pose_pe(query_bevpos, rec_ego_motion)
            query_rvpos = self.ego_pose_pe(query_rvpos, rec_ego_motion)

        query_bevpos += self.time_embedding(pos2posemb1d(torch.zeros_like(reference_points[...,:1])))
        query_rvpos += self.time_embedding(pos2posemb1d(torch.zeros_like(reference_points[...,:1])))
        return query_bevpos, query_rvpos

    def coords_bev(self, x_radar):
        x_size, y_size = (
            x_radar.shape[-2],
            x_radar.shape[-1]
        )
        meshgrid = [[0, x_size - 1, x_size], [0, y_size - 1, y_size]]
        batch_y, batch_x = torch.meshgrid(*[torch.linspace(it[0], it[1], it[2]) for it in meshgrid])
        batch_x = (batch_x + 0.5) / x_size
        batch_y = (batch_y + 0.5) / y_size
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)
        coord_base = coord_base.view(2, -1).transpose(1, 0) # (H*W, 2)
        return coord_base
    def get_bev_physical_coords(self, x_radar):
    # 获取归一化坐标
        coords = self.coords_bev(x_radar).to(x_radar.device)  # (H*W, 2) ∈ [0, 1]
    # 转换为物理坐标
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        bev_coords_phys = torch.empty_like(coords)
        bev_coords_phys[:, 0] = coords[:, 0] * (x_max - x_min) + x_min
        bev_coords_phys[:, 1] = coords[:, 1] * (y_max - y_min) + y_min

        return bev_coords_phys  # (H*W, 2)，单位是米(m)
    
    def prepare_for_dn(self, batch_size, reference_points, img_metas):
        if self.training and self.with_dn:
            targets = [torch.cat((img_meta['gt_bboxes_3d']._data.gravity_center, img_meta['gt_bboxes_3d']._data.tensor[:, 3:]),dim=1) for img_meta in img_metas ]
            labels = [img_meta['gt_labels_3d']._data for img_meta in img_metas ]
            known = [(torch.ones_like(t)).cuda() for t in labels]
            know_idx = known
            unmask_bbox = unmask_label = torch.cat(known)
            #gt_num
            known_num = [t.size(0) for t in targets]
        
            labels = torch.cat([t for t in labels])
            boxes = torch.cat([t for t in targets])
            batch_idx = torch.cat([torch.full((t.size(0), ), i) for i, t in enumerate(targets)])
        
            known_indice = torch.nonzero(unmask_label + unmask_bbox)
            known_indice = known_indice.view(-1)
            # add noise
            known_indice = known_indice.repeat(self.scalar, 1).view(-1)
            known_labels = labels.repeat(self.scalar, 1).view(-1).long().to(reference_points.device)
            known_bid = batch_idx.repeat(self.scalar, 1).view(-1)
            known_bboxs = boxes.repeat(self.scalar, 1).to(reference_points.device)
            known_bbox_center = known_bboxs[:, :3].clone()
            known_bbox_scale = known_bboxs[:, 3:6].clone()

            if self.bbox_noise_scale > 0:
                diff = known_bbox_scale / 2 + self.bbox_noise_trans
                rand_prob = torch.rand_like(known_bbox_center) * 2 - 1.0
                known_bbox_center += torch.mul(rand_prob,
                                            diff) * self.bbox_noise_scale
                known_bbox_center[..., 0:3] = (known_bbox_center[..., 0:3] - self.pc_range[0:3]) / (self.pc_range[3:6] - self.pc_range[0:3])

                known_bbox_center = known_bbox_center.clamp(min=0.0, max=1.0)
                mask = torch.norm(rand_prob, 2, 1) > self.split
                known_labels[mask] = self.num_classes
            
            single_pad = int(max(known_num))
            pad_size = int(single_pad * self.scalar)
            padding_bbox = torch.zeros(pad_size, 3).to(reference_points.device)
            padded_reference_points = torch.cat([padding_bbox, reference_points], dim=0).unsqueeze(0).repeat(batch_size, 1, 1)

            if len(known_num):
                map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])  # [1,2, 1,2,3]
                map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(self.scalar)]).long()
            if len(known_bid):
                padded_reference_points[(known_bid.long(), map_known_indice)] = known_bbox_center.to(reference_points.device)

            tgt_size = pad_size + self.num_query
            attn_mask = torch.ones(tgt_size, tgt_size).to(reference_points.device) < 0
            # match query cannot see the reconstruct
            attn_mask[pad_size:, :pad_size] = True
            # reconstruct cannot see each other
            for i in range(self.scalar):
                if i == 0:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                if i == self.scalar - 1:
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
                else:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
             
            # update dn mask for temporal modeling
            query_size = pad_size + self.num_query + self.num_propagated
            tgt_size = pad_size + self.num_query + self.memory_len
            temporal_attn_mask = torch.ones(query_size, tgt_size).to(reference_points.device) < 0
            temporal_attn_mask[:attn_mask.size(0), :attn_mask.size(1)] = attn_mask 
            temporal_attn_mask[pad_size:, :pad_size] = True
            attn_mask = temporal_attn_mask

            mask_dict = {
                'known_indice': torch.as_tensor(known_indice).long(),
                'batch_idx': torch.as_tensor(batch_idx).long(),
                'map_known_indice': torch.as_tensor(map_known_indice).long(),
                'known_lbs_bboxes': (known_labels, known_bboxs),
                'know_idx': know_idx,
                'pad_size': pad_size
            }
            
        else:
            padded_reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1)
            attn_mask = None
            mask_dict = None

        return padded_reference_points, attn_mask, mask_dict

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """load checkpoints."""
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since `AnchorFreeHead._load_from_state_dict` should not be
        # called here. Invoking the default `Module._load_from_state_dict`
        # is enough.

        # Names of some parameters in has been changed.
        version = local_metadata.get('version', None)
        if (version is None or version < 2) and self.__class__ is RCTransHead:
            convert_dict = {
                '.self_attn.': '.attentions.0.',
                # '.ffn.': '.ffns.0.',
                '.multihead_attn.': '.attentions.1.',
                '.decoder.norm.': '.decoder.post_norm.'
            }
            state_dict_keys = list(state_dict.keys())
            for k in state_dict_keys:
                for ori_key, convert_key in convert_dict.items():
                    if ori_key in k:
                        convert_key = k.replace(ori_key, convert_key)
                        state_dict[convert_key] = state_dict[k]
                        del state_dict[k]

        super(AnchorFreeHead,
              self)._load_from_state_dict(state_dict, prefix, local_metadata,
                                          strict, missing_keys,
                                          unexpected_keys, error_msgs)
    
    def _rv_pe(self, img_feats, img_metas):
    
        BN, C, H, W = img_feats.shape
        B = len(img_metas)  # batch_size
        N = BN // B 
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        coords_h = torch.arange(H, device=img_feats[0].device).float() * pad_h / H
        coords_w = torch.arange(W, device=img_feats[0].device).float() * pad_w / W
        coords_d = 1 + torch.arange(self.depth_num, device=img_feats[0].device).float() * (self.pc_range[3] - 1) / self.depth_num
        coords_h, coords_w, coords_d = torch.meshgrid([coords_h, coords_w, coords_d])

        coords = torch.stack([coords_w, coords_h, coords_d, coords_h.new_ones(coords_h.shape)], dim=-1)
        coords[..., :2] = coords[..., :2] * coords[..., 2:3]

        imgs2lidars = torch.cat([meta['lidar2img'].data.inverse() for meta in img_metas]).to(coords.device)
        coords_3d = torch.einsum('hwdo, bco -> bhwdc', coords, imgs2lidars)
        if 'radar_aug_matrix' in img_metas[0].keys():
            matrix_list = []
            for i in range(len(img_metas)):
                matrix_list.append(torch.from_numpy(img_metas[i]['radar_aug_matrix']).float().to(img_feats.device).unsqueeze(0).repeat(6,1,1))
            ori2aug = torch.cat(matrix_list, dim=0)
            coords_3d = torch.einsum('bhwdo, bco -> bhwdc', coords_3d, ori2aug)
        coords_3d = (coords_3d[..., :3] - coords_3d.new_tensor(self.pc_range[:3])[None, None, None, :] )\
                        / (coords_3d.new_tensor(self.pc_range[3:]) - coords_3d.new_tensor(self.pc_range[:3]))[None, None, None, :]
    
    # 增加RV 2D物理坐标，深度D取平均
        coords_3d_mean = coords_3d.mean(dim=-2)  # 在深度维度上取平均，形状变为 [BN, H, W, 3]
        rv_2d_coords = coords_3d_mean[..., :3]   # 取前_个维度(x,y,_)作为RV的物理坐标，形状为 [BN, H, W, _]
        rv_2d_coords = rearrange(rv_2d_coords, '(b n) h w c -> (n h w) b c', b=B, n=N, h=H, w=W, c=3)
    
    # 返回3D坐标的位置编码和2D物理坐标
        rv_3d_pe = self.rv_embedding(coords_3d.reshape(*coords_3d.shape[:-2], -1))
        return rv_3d_pe, rv_2d_coords
    
    
    def _rv_query_embed(self, ref_points, img_metas):
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        
        lidars2imgs = torch.stack([meta['lidar2img'].data for meta in img_metas]).to(ref_points.device)
        imgs2lidars = torch.stack([meta['lidar2img'].data.inverse() for meta in img_metas]).to(ref_points.device)
        # if 'pcd_scale_factor' in img_metas[0].keys():
        #     ref_points_list = []
        #     bz = len(img_metas)
        #     for i in range(bz):
        #         ref_points_list.append(ref_points[i] * img_metas[i]['pcd_scale_factor'])
        #     ref_points = torch.stack(ref_points_list)
        ref_points = ref_points * (ref_points.new_tensor(self.pc_range[3:]) - ref_points.new_tensor(self.pc_range[:3])) + ref_points.new_tensor(self.pc_range[:3])
        if 'radar_aug_matrix' in img_metas[0].keys():
            ref_points_list = []
            bz = len(img_metas)
            for i in range(bz):
                temp_matrix = torch.from_numpy(img_metas[i]['radar_aug_matrix']).float().to(ref_points.device)
                temp_ori = torch.inverse(temp_matrix[:3,:3]).matmul((ref_points[i]-temp_matrix[:3, 3]).transpose(1,0)).transpose(1,0) 
                ref_points_list.append(temp_ori)
            ref_points = torch.stack(ref_points_list)
        proj_points = torch.einsum('bnd, bvcd -> bvnc', torch.cat([ref_points, ref_points.new_ones(*ref_points.shape[:-1], 1)], dim=-1), lidars2imgs)
        
        proj_points_clone = proj_points.clone()
        z_mask = proj_points_clone[..., 2:3].detach() > 0
        proj_points_clone[..., :3] = proj_points[..., :3] / (proj_points[..., 2:3].detach() + z_mask * 1e-6 - (~z_mask) * 1e-6) 
        # proj_points_clone[..., 2] = proj_points.new_ones(proj_points[..., 2].shape) 
        
        mask = (proj_points_clone[..., 0] < pad_w) & (proj_points_clone[..., 0] >= 0) & (proj_points_clone[..., 1] < pad_h) & (proj_points_clone[..., 1] >= 0)
        mask &= z_mask.squeeze(-1)

        coords_d = 1 + torch.arange(self.depth_num, device=ref_points.device).float() * (self.pc_range[3] - 1) / self.depth_num
        proj_points_clone = torch.einsum('bvnc, d -> bvndc', proj_points_clone, coords_d)
        proj_points_clone = torch.cat([proj_points_clone[..., :3], proj_points_clone.new_ones(*proj_points_clone.shape[:-1], 1)], dim=-1)
        projback_points = torch.einsum('bvndo, bvco -> bvndc', proj_points_clone, imgs2lidars)
        if 'radar_aug_matrix' in img_metas[0].keys():
            matrix_list = []
            for i in range(len(img_metas)):
                matrix_list.append(torch.from_numpy(img_metas[i]['radar_aug_matrix']).float().to(ref_points.device).unsqueeze(0).repeat(6,1,1))
            ori2aug = torch.stack(matrix_list)
            projback_points = torch.einsum('bvndo, bvco -> bvndc', projback_points, ori2aug)
            
        projback_points = (projback_points[..., :3] - projback_points.new_tensor(self.pc_range[:3])[None, None, None, :] )\
                        / (projback_points.new_tensor(self.pc_range[3:]) - projback_points.new_tensor(self.pc_range[:3]))[None, None, None, :]
        
        rv_embeds = self.rv_embedding(projback_points.reshape(*projback_points.shape[:-2], -1))
        rv_embeds = (rv_embeds * mask.unsqueeze(-1)).sum(dim=1)
        return rv_embeds

    
    def _bev_query_embed(self, ref_points, img_metas):
        bev_embeds = self.bev_embedding(pos2embed(ref_points, num_pos_feats=self.hidden_dim))
        return bev_embeds


    def query_embed(self, ref_points, img_metas):
        ref_points = inverse_sigmoid(ref_points.clone()).sigmoid()
        # ref_points = ref_points.clone()
        bev_embeds = self._bev_query_embed(ref_points, img_metas)
        rv_embeds = self._rv_query_embed(ref_points, img_metas)
        return bev_embeds, rv_embeds
    def bev_query_physical_coords(self, ref_points):
 
        x_min, y_min = self.pc_range[0], self.pc_range[1]
        x_max, y_max = self.pc_range[3], self.pc_range[4]

        x_phys = ref_points[..., 0] * (x_max - x_min) + x_min
        y_phys = ref_points[..., 1] * (y_max - y_min) + y_min

        bev_query_physical_coords = torch.stack([x_phys, y_phys], dim=-1)  # [num_query, 2]
        return bev_query_physical_coords
    def rv_query_physical_coords(self, ref_points):

        x_min, y_min, z_min = self.pc_range[0], self.pc_range[1], self.pc_range[2]
        x_max, y_max, z_max = self.pc_range[3], self.pc_range[4], self.pc_range[5]

        x_phys = ref_points[..., 0] * (x_max - x_min) + x_min
        y_phys = ref_points[..., 1] * (y_max - y_min) + y_min
        z_phys = ref_points[..., 2] * (z_max - z_min) + z_min

        rv_query_physical_coords = torch.stack([x_phys, y_phys, z_phys], dim=-1)  # [num_query, 3]
        return rv_query_physical_coords
    def _build_bev_distance_mask(self, bev_query_coords, bev_coords_phys, th_bev):
        B, num_query, _ = bev_query_coords.shape
        bev_coords_phys = bev_coords_phys.permute(1, 0, 2).contiguous()  # [B, H*W, 2]
        dist = torch.cdist(bev_query_coords, bev_coords_phys)
        mask = dist > th_bev
        return mask

    def _build_rv_distance_mask(self, rv_query_coords, rv_phys_coords, th_rv):
        B, num_query, _ = rv_query_coords.shape
        rv_phys_coords = rv_phys_coords.permute(1, 0, 2).contiguous()  # [B, N*H*W, 3]
        dist = torch.cdist(rv_query_coords, rv_phys_coords)
        mask = dist > th_rv
        return mask
    def get_query_embed_enc_only(self, x_radar, num_topk=50):
        try:
        # 1. 特征提取
            with torch.cuda.amp.autocast(enabled=False):
                radar_feats = self.shared_conv(x_radar.float())
                if torch.isnan(radar_feats).any():
                    print("⚠️ NaN detected in radar_feats, replacing with zeros")
                    radar_feats = torch.nan_to_num(radar_feats, 0.0)
        
        # 2. 生成 heatmap
            dense_heatmap = self.heatmap_head(radar_feats)
        
            if torch.isnan(dense_heatmap).any():
                print("⚠️ NaN detected in dense_heatmap, using fallback")
                dense_heatmap = torch.ones_like(dense_heatmap) * 0.5
        
            self.last_heatmap = dense_heatmap
            B, _, H, W = dense_heatmap.shape

            actual_num_topk = min(num_topk, H * W)  
        
            heatmap = torch.sigmoid(dense_heatmap)
            heatmap = torch.clamp(heatmap, min=1e-4, max=1.0-1e-4)
        
        # 3. 展平处理
            radar_feats_flatten = radar_feats.view(B, radar_feats.shape[1], -1)
            heatmap_flatten = heatmap.view(B, -1)
        
        # 确保heatmap有足够的多样性
            if heatmap_flatten.std() < 1e-6:
                print("⚠️ Heatmap too uniform, adding small noise")
                noise = torch.randn_like(heatmap_flatten) * 1e-4
                heatmap_flatten = heatmap_flatten + noise
        
        # 4. 取top-k，使用actual_num_topk
            topk_scores, topk_indices = torch.topk(heatmap_flatten, actual_num_topk, dim=-1)
        
        # 严格的索引边界检查
            max_index = H * W - 1
            topk_indices = torch.clamp(topk_indices, min=0, max=max_index)
        
        # 检查分数有效性
            if (topk_scores < 1e-4).all() or torch.isnan(topk_scores).any():
                print("⚠️ Low or NaN scores, using uniform distribution")
                topk_scores = torch.ones_like(topk_scores) * 0.5
                topk_indices = torch.randint(0, max_index+1, (B, actual_num_topk), 
                                           device=x_radar.device)

        # 5. 获取对应特征
            topk_indices_expand = topk_indices.unsqueeze(1).expand(-1, radar_feats_flatten.size(1), -1)
            query_feats = torch.gather(radar_feats_flatten, 2, topk_indices_expand)
            query_feats = query_feats.permute(0, 2, 1).contiguous()
        
            # 6. 数值控制
            query_feats = torch.clamp(query_feats, -5.0, 5.0)
        
            if not torch.isnan(query_feats).any():
                query_feats = F.layer_norm(query_feats, query_feats.shape[-1:])
            else:
                print("⚠️ NaN in query_feats before LayerNorm, skipping normalization")
                query_feats = torch.nan_to_num(query_feats, 0.0)
            
        # 7. 获取坐标位置
            topk_coords = torch.stack([topk_indices % W, topk_indices // W], dim=-1)
        
        # 坐标归一化
            reference_points1 = topk_coords.float()
            reference_points1[..., 0] = reference_points1[..., 0] / (W - 1) if W > 1 else 0.5
            reference_points1[..., 1] = reference_points1[..., 1] / (H - 1) if H > 1 else 0.5
        
        # 8. z坐标处理，使用actual_num_topk
            z_embed = torch.full((B, actual_num_topk, 1), 0.5, device=x_radar.device)
            reference_points1 = torch.cat([reference_points1, z_embed], dim=-1)
        
        # 最终数值检查
            if torch.isnan(query_feats).any() or torch.isnan(reference_points1).any():
                print("❌ NaN in final output, using fallback values")
                query_feats = torch.ones_like(query_feats) * 0.1
                reference_points1 = torch.ones_like(reference_points1) * 0.5
        
            return query_feats, reference_points1
        
        except Exception as e:
            print(f"❌ Error in get_query_embed_enc_only: {e}")
        # 返回安全的fallback值，使用多重保护
            B = x_radar.shape[0]
            safe_num_topk = min(100, num_topk)  # 使用参数值，但限制最大值
            fallback_feats = torch.ones((B, safe_num_topk, 256), device=x_radar.device) * 0.1
            fallback_points = torch.ones((B, safe_num_topk, 3), device=x_radar.device) * 0.5
            return fallback_feats, fallback_points
    
    def forward(self, memory_center, img_metas, topk_indexes=None,  **data):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        # zero init the memory bank
        self.pre_update_memory(data)
        # new code #
        x_img = data['img_feats']
        x_radar = data['radar_feats']
        B, N, C, H, W = x_img.shape
        
        x_img_reshaped = x_img.reshape(B * N, C, H, W) 
          
        img_feats_pooled = x_img_reshaped.mean(dim=1, keepdim=True)
        radar_feats_pooled = x_radar.mean(dim=1, keepdim=True)
        #print(img_feats_pooled.shape)
        #print(radar_feats_pooled.shape)

        weight_img = self.weight_generator(img_feats_pooled)
        weight_radar = self.weight_generator(radar_feats_pooled)

        memory_radar1 = weight_radar * x_radar
        weighted_img = weight_img * x_img_reshaped
            
        memory_img1 = weighted_img.view(B, N, C, H, W)
        
        memory_img = self.memory_embed_img(memory_img1.reshape(B*N, C, H, W))
        memory_radar = self.memory_embed_radar(memory_radar1)

        rv_pos_embeds,rv_phys_coords = self._rv_pe(memory_img, img_metas)#4224, B, 3
        #print("=== rv_phys_coords ===")
        #print("Shape:", rv_phys_coords.shape)
        #print("Content:\n", rv_phys_coords)
        bev_pos_embeds = self.bev_embedding(pos2embed(self.coords_bev(x_radar).to(x_radar.device), num_pos_feats=self.hidden_dim))
        bev_coords_phys = self.get_bev_physical_coords(x_radar)
        bs = x_radar.shape[0]
        bev_coords_phys = bev_coords_phys.unsqueeze(1).repeat(1, bs, 1)  # [H*W, B, 2],（16382 B 2
        #print("\n=== bev_coords_phys ===")  
        #print("Shape:", bev_coords_phys.shape)
        #print("Content:\n", bev_coords_phys)
        
        
        
        # pos_embed and memory
        bs, c, h, w = memory_radar.shape
        bev_memory = rearrange(memory_radar, "bs c h w -> (h w) bs c") # [bs, c, h, w] -> [h*w, bs, c]
        rv_memory = rearrange(memory_img, "(bs v) c h w -> (v h w) bs c", bs=bs)
        # print(f"bev_memory shape: {bev_memory.shape}") #16384, 4, 256 
        #print(f"rv_memory shape: {rv_memory.shape}")#4224, 4, 256

        bev_pos_embed = bev_pos_embeds.unsqueeze(1).repeat(1, bs, 1) # [bs, n, c, h, w] -> [n*h*w, bs, c]
        rv_pos_embed = rearrange(rv_pos_embeds, "(bs v) h w c -> (v h w) bs c", bs=bs)

        memory, pos_embed = torch.cat([bev_memory, rv_memory], dim=0).transpose(1,0), torch.cat([bev_pos_embed, rv_pos_embed], dim=0).transpose(1,0)
        #############

        # query
        reference_points = self.reference_points.weight
        bev_query_physical_coords = self.bev_query_physical_coords(reference_points)  # [num_query, 2]
        bev_query_physical_coords = bev_query_physical_coords.unsqueeze(0).repeat(B, 1, 1) # [B,num_query, 2]
        #print("\n=== bev_query_physical_coords ===")
        #print("Shape:", bev_query_physical_coords.shape)
        #print("Content:\n", bev_query_physical_coords)
        rv_query_physical_coords  = self.rv_query_physical_coords(reference_points)#[900 , 3]
        rv_query_physical_coords = rv_query_physical_coords.unsqueeze(0).repeat(B, 1, 1)  
        #print("\n=== rv_query_physical_coords ===")
       # print("Shape:", rv_query_physical_coords.shape)
        #print("Content:\n", rv_query_physical_coords)
        reference_points, dn_mask, mask_dict = self.prepare_for_dn(B, reference_points, img_metas)
        #print("attn_mask.shape:", attn_mask.shape)

        bev_query_pos, rv_query_pos = self.query_embed(reference_points, img_metas)
       # print(f"bev_query_pos shape: {bev_query_pos.shape}")   # bev_query_pos shape: torch.Size([B, 1010, 256])
        #print(f"rv_query_pos shape: {rv_query_pos.shape}")     # rv_query_pos shape: torch.Size([B, 1010, 256])
        #print(f"bev_pos_embed shape: {bev_pos_embed.shape}")   # bev_pos_embed shape: torch.Size([16384, B, 256])
       # print(f"rv_pos_embed shape: {rv_pos_embed.shape}")     # rv_pos_embed shape: torch.Size([4224, B, 256])
      
        tgt = torch.zeros_like(bev_query_pos)
        ############
        
        # prepare for the tgt and query_pos using mln.
        tgt, reference_points, temp_memory, temp_bevpos, temp_rvpos, rec_ego_pose = self.temporal_alignment(tgt, reference_points, img_metas)

        bev_query_pos = torch.cat([bev_query_pos, temp_bevpos[:, :self.num_propagated]], dim=1)
        rv_query_pos = torch.cat([rv_query_pos, temp_rvpos[:, :self.num_propagated]], dim=1)
        temp_bevpos = temp_bevpos[:, self.num_propagated:]
        temp_rvpos = temp_rvpos[:, self.num_propagated:]
        
        num_stages = 3
        th_bev_list = [1e6, 10.0, 5.0]
        th_rv_list = [1e6, 10.0, 5.0]

        bev_mask_list = []
        rv_mask_list = []
        
        for i in range(num_stages):
            bev_mask = self._build_bev_distance_mask(bev_query_physical_coords, bev_coords_phys, th_bev_list[i])
            rv_mask = self._build_rv_distance_mask(rv_query_physical_coords, rv_phys_coords, th_rv_list[i])
        #print("bev_mask shape:", bev_mask.shape, "ndim:", bev_mask.dim())
       
        target_len = tgt.shape[1]  # 

        # bev_mask: [B, L, HW]  ( [4, 900, 16384])
        B, L, HW = bev_mask.shape

        if L < target_len:
            pad_len = target_len - L
        # 创建 padding mask: [B, pad_len, HW]，填 True（表示 mask 掉）
            pad_bev = torch.full(
                (B, pad_len, HW),
                True,
                dtype=bev_mask.dtype,
                device=bev_mask.device
                )
            bev_mask = torch.cat([bev_mask, pad_bev], dim=1)

        # 对 rv_mask 补 padding（补 False）
        if rv_mask.shape[1] < target_len:
            B_rv, L_rv, RV_HW = rv_mask.shape
            pad_len = target_len - L_rv
            pad_rv = torch.full(
                (B_rv, pad_len, RV_HW),
                True,
                dtype=rv_mask.dtype,
                device=rv_mask.device
            )
        rv_mask = torch.cat([rv_mask, pad_rv], dim=1)
                                   
        attn_mask = {
        'dn': dn_mask,               
        'distance_bev': bev_mask,
        'distance_rv': rv_mask 
        }
        
                                   

        # transformer here is a little different from PETR
        outputs_classes, outputs_coords, outs_dec = self.transformer(memory, tgt, [bev_query_pos, rv_query_pos], pos_embed, attn_mask, temp_memory, [temp_bevpos, temp_rvpos], \
                                        self.cls_branches, self.reg_branches, reference_points, img_metas, self.query_embed, self.temporal_alignment_pos)

        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)
        all_bbox_preds[..., 0:3] = (all_bbox_preds[..., 0:3] * (self.pc_range[3:6] - self.pc_range[0:3]) + self.pc_range[0:3])
        
        # update the memory bank
        self.post_update_memory(data, rec_ego_pose, all_cls_scores[:self.prune_number], all_bbox_preds[:self.prune_number], outs_dec[:self.prune_number], mask_dict, img_metas)

        if mask_dict and mask_dict['pad_size'] > 0:
            output_known_class = all_cls_scores[:, :, :mask_dict['pad_size'], :]
            output_known_coord = all_bbox_preds[:, :, :mask_dict['pad_size'], :]
            outputs_class = all_cls_scores[:, :, mask_dict['pad_size']:, :]
            outputs_coord = all_bbox_preds[:, :, mask_dict['pad_size']:, :]
            mask_dict['output_known_lbs_bboxes']=(output_known_class, output_known_coord)
            outs = {
                'all_cls_scores': outputs_class,
                'all_bbox_preds': outputs_coord,
                'dn_mask_dict':mask_dict,

            }
        else:
            outs = {
                'all_cls_scores': all_cls_scores,
                'all_bbox_preds': all_bbox_preds,
                'dn_mask_dict':None,
            }

        return outs
    
    def prepare_for_loss(self, mask_dict):
        """
        prepare dn components to calculate loss
        Args:
            mask_dict: a dict that contains dn information
        """
        output_known_class, output_known_coord = mask_dict['output_known_lbs_bboxes']
        known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
        map_known_indice = mask_dict['map_known_indice'].long()
        known_indice = mask_dict['known_indice'].long().cpu()
        batch_idx = mask_dict['batch_idx'].long()
        bid = batch_idx[known_indice]
        if len(output_known_class) > 0:
            output_known_class = output_known_class.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
            output_known_coord = output_known_coord.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
        num_tgt = known_indice.numel()
        return known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt


    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_bboxes_ignore=None):
        """"Compute regression and classification targets for one image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_score (Tensor): Box score logits from a single decoder layer
                for one image. Shape [num_query, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
                for one image, with normalized coordinate (cx, cy, w, h) and
                shape [num_query, 4].
            gt_bboxes (Tensor): Ground truth bboxes for one image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (Tensor): Ground truth class indexes for one image
                with shape (num_gts, ).
            gt_bboxes_ignore (Tensor, optional): Bounding boxes
                which can be ignored. Default None.
        Returns:
            tuple[Tensor]: a tuple containing the following for one image.
                - labels (Tensor): Labels of each image.
                - label_weights (Tensor]): Label weights of each image.
                - bbox_targets (Tensor): BBox targets of each image.
                - bbox_weights (Tensor): BBox weights of each image.
                - pos_inds (Tensor): Sampled positive indexes for each image.
                - neg_inds (Tensor): Sampled negative indexes for each image.
        """

        num_bboxes = bbox_pred.size(0)
        # assigner and sampler

        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                                gt_labels, gt_bboxes_ignore, self.match_costs, self.match_with_velo)
        sampling_result = self.sampler.sample(assign_result, bbox_pred,
                                              gt_bboxes)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        # label targets
        labels = gt_bboxes.new_full((num_bboxes, ),
                                    self.num_classes,
                                    dtype=torch.long)
        label_weights = gt_bboxes.new_ones(num_bboxes)

        # bbox targets
        code_size = gt_bboxes.size(1)
        bbox_targets = torch.zeros_like(bbox_pred)[..., :code_size]
        bbox_weights = torch.zeros_like(bbox_pred)
        # print(gt_bboxes.size(), bbox_pred.size())
        # DETR
        if sampling_result.num_gts > 0:
            bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
            bbox_weights[pos_inds] = 1.0
            labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        return (labels, label_weights, bbox_targets, bbox_weights, 
                pos_inds, neg_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        """"Compute regression and classification targets for a batch image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_scores_list (list[Tensor]): Box score logits from a single
                decoder layer for each image with shape [num_query,
                cls_out_channels].
            bbox_preds_list (list[Tensor]): Sigmoid outputs from a single
                decoder layer for each image, with normalized coordinate
                (cx, cy, w, h) and shape [num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indexes for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            tuple: a tuple containing the following targets.
                - labels_list (list[Tensor]): Labels for all images.
                - label_weights_list (list[Tensor]): Label weights for all \
                    images.
                - bbox_targets_list (list[Tensor]): BBox targets for all \
                    images.
                - bbox_weights_list (list[Tensor]): BBox weights for all \
                    images.
                - num_total_pos (int): Number of positive samples in all \
                    images.
                - num_total_neg (int): Number of negative samples in all \
                    images.
        """
        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
             self._get_target_single, cls_scores_list, bbox_preds_list,
             gt_labels_list, gt_bboxes_list, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg)

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indexes for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list, 
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
                bbox_preds[isnotnan, :10], normalized_bbox_targets[isnotnan, :10], bbox_weights[isnotnan, :10], avg_factor=num_total_pos)

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        return loss_cls, loss_bbox

   
    def dn_loss_single(self,
                    cls_scores,
                    bbox_preds,
                    known_bboxs,
                    known_labels,
                    num_total_pos=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indexes for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 3.14159 / 6 * self.split * self.split  * self.split ### positive rate
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        bbox_weights = torch.ones_like(bbox_preds)
        label_weights = torch.ones_like(known_labels)
        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, known_labels.long(), label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(known_bboxs, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)

        bbox_weights = bbox_weights * self.code_weights

        
        loss_bbox = self.loss_bbox(
                bbox_preds[isnotnan, :10], normalized_bbox_targets[isnotnan, :10], bbox_weights[isnotnan, :10], avg_factor=num_total_pos)

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        
        return self.dn_weight * loss_cls, self.dn_weight * loss_bbox
    
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_bboxes_ignore=None):
        """"Loss function.
        Args:
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indexes for each
                image with shape (num_gts, ).
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_bbox_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']

        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device
        gt_bboxes_list = [torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            dim=1).to(device) for gt_bboxes in gt_bboxes_list]

        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]

        losses_cls, losses_bbox = multi_apply(
            self.loss_single, all_cls_scores, all_bbox_preds,
            all_gt_bboxes_list, all_gt_labels_list, 
            all_gt_bboxes_ignore_list)

        loss_dict = dict()

        # loss_dict['size_loss'] = size_loss
        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i in zip(losses_cls[:-1],
                                           losses_bbox[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            num_dec_layer += 1
        
        if preds_dicts['dn_mask_dict'] is not None:
            known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt = self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            all_known_bboxs_list = [known_bboxs for _ in range(num_dec_layers)]
            all_known_labels_list = [known_labels for _ in range(num_dec_layers)]
            all_num_tgts_list = [
                num_tgt for _ in range(num_dec_layers)
            ]
            
            dn_losses_cls, dn_losses_bbox = multi_apply(
                self.dn_loss_single, output_known_class, output_known_coord,
                all_known_bboxs_list, all_known_labels_list, 
                all_num_tgts_list)
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i in zip(dn_losses_cls[:-1],
                                            dn_losses_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                num_dec_layer += 1
                
        elif self.with_dn:
            dn_losses_cls, dn_losses_bbox = multi_apply(
                self.loss_single, all_cls_scores, all_bbox_preds,
                all_gt_bboxes_list, all_gt_labels_list, 
                all_gt_bboxes_ignore_list)
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1].detach()
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1].detach()     
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i in zip(dn_losses_cls[:-1],
                                            dn_losses_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i.detach()     
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i.detach()     
                num_dec_layer += 1

        return loss_dict


    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)

        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            scores = preds['scores']
            labels = preds['labels']
            ret_list.append([bboxes, scores, labels])
        return ret_list
