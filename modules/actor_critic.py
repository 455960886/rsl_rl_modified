# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation
from isaaclab.pointnet.log.classification.pointnet2_ssg_wo_normals.pointnet2_cls_ssg import get_model as PointNet2ClsMsg


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        use_pointnet: bool = True,
        pointnet_num_points: int = 1024,
        image_feature_dim: int = 512,
        pointnet_feature_dim: int = 1024,
        pointnet_checkpoint: str = "/home/robo/code/IsaacLab/best_model.pth",
        pointnet_trainable_parts="sa3",
        # pointnet_trainable_parts="none",
        # pointnet_trainable_parts=("sa2", "sa3"),
        normalize_image_feature: bool = True,
        normalize_point_feature: bool = True,
        feature_norm_eps: float = 1e-8,
        **kwargs,
    ):
        # test
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = resolve_nn_activation(activation)

        self.use_pointnet = use_pointnet
        self.pointnet_num_points = pointnet_num_points
        self.pointnet_feature_dim = pointnet_feature_dim
        self.image_feature_dim = image_feature_dim
        self.pc_flat_dim = pointnet_num_points * 3
        self.pointnet_trainable_parts = pointnet_trainable_parts
        self.normalize_image_feature = normalize_image_feature
        self.normalize_point_feature = normalize_point_feature
        self.feature_norm_eps = feature_norm_eps
        self._pointnet_stage_trainable = {"sa1": True, "sa2": True, "sa3": True}
        self._encoded_obs_cache_input = None
        self._encoded_obs_cache_output = None
        self._encoded_obs_cache_training = None

        if self.use_pointnet:
            self.point_encoder = self._build_pointnet_encoder(pointnet_checkpoint)
            self._configure_pointnet_trainable_parts(self.pointnet_trainable_parts)

            # observation 默认格式：
            # [image_feature(512), pointcloud_flat(3072)]
            self.other_actor_obs_dim = num_actor_obs - self.pc_flat_dim
            self.other_critic_obs_dim = num_critic_obs - self.pc_flat_dim

            mlp_input_dim_a = self.other_actor_obs_dim + self.pointnet_feature_dim
            mlp_input_dim_c = self.other_critic_obs_dim + self.pointnet_feature_dim
        else:
            mlp_input_dim_a = num_actor_obs
            mlp_input_dim_c = num_critic_obs
        print("num_actor_obs:", num_actor_obs)
        print("num_critic_obs:", num_critic_obs)
        # Policy
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # Value function
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

    def _build_pointnet_encoder(self, ckpt_path: str):
        classifier = PointNet2ClsMsg(num_class=40, normal_channel=False)

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"]
        classifier.load_state_dict(state_dict, strict=False)

        class PointNet2Encoder(nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.sa1 = base_model.sa1
                self.sa2 = base_model.sa2
                self.sa3 = base_model.sa3

            def forward(self, xyz):
                B, _, _ = xyz.shape
                norm = None
                l1_xyz, l1_points = self.sa1(xyz, norm)
                l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
                l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
                features = l3_points.view(B, 1024)
                return features

        encoder = PointNet2Encoder(classifier)
        return encoder
    
    def _configure_pointnet_trainable_parts(self, trainable_parts):
        """Control which PointNet stages are trainable.

        Supported:
            "all"                  -> train sa1, sa2, sa3
            "none"                 -> freeze all
            "sa1" / "sa2" / "sa3"  -> train one stage
            ("sa2", "sa3")         -> train selected stages
        """
        if not self.use_pointnet:
            return

        valid = {"sa1", "sa2", "sa3"}

        if isinstance(trainable_parts, str):
            if trainable_parts == "all":
                selected = valid
            elif trainable_parts == "none":
                selected = set()
            else:
                selected = {trainable_parts}
        else:
            selected = set(trainable_parts)

        unknown = selected - valid
        if unknown:
            raise ValueError(f"Unknown pointnet_trainable_parts: {unknown}. Valid choices are {valid}, 'all', 'none'.")

        self._pointnet_stage_trainable = {
            "sa1": "sa1" in selected,
            "sa2": "sa2" in selected,
            "sa3": "sa3" in selected,
        }

        # set requires_grad
        for stage_name in ["sa1", "sa2", "sa3"]:
            stage_module = getattr(self.point_encoder, stage_name)
            requires_grad = self._pointnet_stage_trainable[stage_name]
            for p in stage_module.parameters():
                p.requires_grad = requires_grad

        # apply correct train/eval mode immediately
        self._apply_pointnet_train_eval_mode()

        print("[PointNet trainable parts]", self._pointnet_stage_trainable)

    def _apply_pointnet_train_eval_mode(self):
        if not self.use_pointnet:
            return

        for stage_name in ["sa1", "sa2", "sa3"]:
            stage_module = getattr(self.point_encoder, stage_name)
            if self._pointnet_stage_trainable[stage_name]:
                stage_module.train(self.training)
            else:
                stage_module.eval()
            print(stage_name, self._pointnet_stage_trainable[stage_name], stage_module.training)

    def _invalidate_encoded_obs_cache(self):
        self._encoded_obs_cache_input = None
        self._encoded_obs_cache_output = None
        self._encoded_obs_cache_training = None

    def _encode_observations(self, observations):
        if not self.use_pointnet:
            return observations

        # 当前真实顺序:
        # [image_feature(512), pointcloud_flat(1024*3), joint_pos(5)]
        img_feat = observations[:, :self.image_feature_dim]
        pc_flat = observations[:, self.image_feature_dim:self.image_feature_dim + self.pc_flat_dim]
        tail_obs = observations[:, self.image_feature_dim + self.pc_flat_dim:]

        # raw point cloud -> PointNet
        pc = pc_flat.view(pc_flat.shape[0], self.pointnet_num_points, 3)
        pc = pc.permute(0, 2, 1).contiguous()  # [B, 3, N]
        pc_feat = self.point_encoder(pc)

        # 和真机对齐：对图像特征、点云特征分别做 L2 normalize
        if self.normalize_image_feature:
            img_feat = F.normalize(img_feat, p=2, dim=1, eps=self.feature_norm_eps)

        if self.normalize_point_feature:
            pc_feat = F.normalize(pc_feat, p=2, dim=1, eps=self.feature_norm_eps)

        # Keep the legacy policy input layout: [img_feat, pc_feat, joint_tail].
        fused_obs = torch.cat([img_feat, pc_feat, tail_obs], dim=-1)

        # if not hasattr(self, "_debug_printed_obs_norm"):
        #     print("img_feat norm mean:", img_feat.norm(dim=1).mean().item())
        #     print("pc_feat norm mean:", pc_feat.norm(dim=1).mean().item())
        #     self._debug_printed_obs_norm = True

        return fused_obs

    def _encode_observations_cached(self, observations):
        if (
            self._encoded_obs_cache_input is observations
            and self._encoded_obs_cache_training == self.training
            and self._encoded_obs_cache_output is not None
        ):
            return self._encoded_obs_cache_output

        encoded = self._encode_observations(observations)
        self._encoded_obs_cache_input = observations
        self._encoded_obs_cache_output = encoded
        self._encoded_obs_cache_training = self.training
        return encoded

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def train(self, mode: bool = True):
        super().train(mode)
        self._invalidate_encoded_obs_cache()
        if self.use_pointnet:
            self._apply_pointnet_train_eval_mode()
        return self

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        observations = self._encode_observations_cached(observations)
        mean = self.actor(observations)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        encoded = self._encode_observations_cached(observations)
        if not hasattr(self, "_debug_act_inference_once"):
            print("[ActorCritic] act_inference raw shape =", tuple(observations.shape))
            print("[ActorCritic] act_inference encoded shape =", tuple(encoded.shape))
            self._debug_act_inference_once = True
        actions_mean = self.actor(encoded)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        critic_observations = self._encode_observations_cached(critic_observations)
        value = self.critic(critic_observations)
        return value

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the actor-critic model.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters (relevant for, e.g., distillation).
        """

        super().load_state_dict(state_dict, strict=strict)
        self._invalidate_encoded_obs_cache()
        return True
