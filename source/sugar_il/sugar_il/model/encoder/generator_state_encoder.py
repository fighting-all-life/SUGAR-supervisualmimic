import logging
import torch
import torch.nn as nn
import torchvision.transforms as T
from einops.layers.torch import Rearrange

from sugar_il.model.common.module_attr_mixin import ModuleAttrMixin

logger = logging.getLogger(__name__)


class GeneratorStateObsEncoder(ModuleAttrMixin):
    def __init__(self,
            shape_meta: dict,
            feature_dim: int,
            use_last_action: bool,
            use_target: bool,
            use_proprio: bool = False,
            use_depth: bool = False,
            depth_shape: tuple[int, int] = (58, 87),
        ):
        super().__init__()

        self.use_last_action = use_last_action
        self.use_target = use_target
        self.use_proprio = bool(use_proprio)
        self.use_depth = bool(use_depth)
        self.depth_shape = (int(depth_shape[0]), int(depth_shape[1]))

        if self.use_depth:
            # 4-layer Strided CNN encoding 58x87 normalized depth directly into `feature_dim` (256-D) token
            self.depth_cnn = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
                nn.ELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Flatten(1),
            )
            with torch.no_grad():
                flat_d = int(self.depth_cnn(torch.zeros(1, 1, self.depth_shape[0], self.depth_shape[1])).shape[-1])
            self.depth_proj = nn.Sequential(
                nn.Linear(flat_d, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, feature_dim),
                nn.LayerNorm(feature_dim),
            )
        else:
            # Legacy state-pose MLP encoder (`obj_pos_b(3) + obj_ori_b(6) -> feature_dim`)
            self.obj_state_net = nn.Sequential(
                nn.Linear(9, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, feature_dim),
                nn.LayerNorm(feature_dim)
            )
        if self.use_last_action:
            self.robot_state_net = nn.Sequential(
                nn.Linear(36, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, feature_dim),
                nn.LayerNorm(feature_dim)
            )
            if self.use_proprio:
                self.proprio_state_net = nn.Sequential(
                    nn.Linear(32, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, feature_dim),
                    nn.LayerNorm(feature_dim)
                )
        else:
            self.robot_state_net = nn.Sequential(
                nn.Linear(32, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, feature_dim),
                nn.LayerNorm(feature_dim)
            )
        
        if self.use_target:
            self.target_state_net = nn.Sequential(
                nn.Linear(9, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, feature_dim),
                nn.LayerNorm(feature_dim)
            )



        self.shape_meta = shape_meta
        self.feature_dim = feature_dim

        logger.info(
            "Number of parameters in obs encoder: %e", sum(p.numel() for p in self.parameters())
        )

    def forward_depth_state(self, depth_img: torch.Tensor) -> torch.Tensor:
        # depth_img: (B, T, 1, H, W) or (B, T, H, W)
        if depth_img.ndim == 4:
            depth_img = depth_img.unsqueeze(2)
        B, T, C, H, W = depth_img.shape
        x = depth_img.reshape(B * T, C, H, W)
        feat = self.depth_proj(self.depth_cnn(x))
        return feat.reshape(B, T, feat.shape[-1])

    def forward_obj_state(self, obj_state):
        # state_data: B,T,13
        B, T = obj_state.shape[:2]
        obj_state = obj_state.reshape(B*T, -1)
        obj_state_feature = self.obj_state_net(obj_state)  # (B*T, feature_dim)
        obj_state_feature = obj_state_feature.reshape(B, T, obj_state_feature.shape[-1])  # (B, T, feature_dim)
        return obj_state_feature

    def forward_robot_state(self, robot_state):
        # state_data: B,T,13
        B, T = robot_state.shape[:2]
        robot_state = robot_state.reshape(B*T, -1)
        robot_state_feature = self.robot_state_net(robot_state)  # (B*T, feature_dim)
        robot_state_feature = robot_state_feature.reshape(B, T, robot_state_feature.shape[-1])  # (B, T, feature_dim)
        return robot_state_feature

    def forward_target_state(self, target_state):
        # state_data: B,T,13
        B, T = target_state.shape[:2]
        target_state = target_state.reshape(B*T, -1)
        target_state_feature = self.target_state_net(target_state)  # (B*T, feature_dim)
        target_state_feature = target_state_feature.reshape(B, T, target_state_feature.shape[-1])  # (B, T, feature_dim)
        return target_state_feature

    def forward_proprio_state(self, proprio_state):
        B, T = proprio_state.shape[:2]
        proprio_state = proprio_state.reshape(B * T, -1)
        proprio_feature = self.proprio_state_net(proprio_state)
        return proprio_feature.reshape(B, T, proprio_feature.shape[-1])


    def forward(self, obs_dict, training=True):
        """
        Input:
        obs_dict = {
            'rgbm': (B,T,4,H,W),      # Head camera RGBM image
            'right_cam_img': (B,T,3,H,W), # Wrist camera RGB image  
            'right_state': (B,T,13)    # Robot arm state
        }
        Output:
        embeddings: (B,T*(num_patches*2+1),feature_dim) # Concatenate all features along sequence length dimension
                                                       # head and wrist each output T*num_patches features
                                                       # state outputs T features
        """


        if self.use_depth:
            obj_embedding = self.forward_depth_state(obs_dict['depth_img'])  # (B, T, 256)
        else:
            obj_embedding = self.forward_obj_state(
                torch.cat([
                    obs_dict['obj_pos_b'],  # B, T, 3
                    obs_dict['obj_ori_b'],  # B, T, 6
                ],dim=-1)
            )  # B, T, 9 -> B, T, 256
        if self.use_last_action:
            robot_embedding = self.forward_robot_state(
                    obs_dict['last_action'], # B, T, 36
            )  # B, T, 36 -> B, T, 256
        else:
            robot_embedding = self.forward_robot_state(
                torch.cat([
                    obs_dict['joint_pos'],  # B, T, 29
                    obs_dict['project_gravity'],  # B, T, 3
                ],dim=-1)
            )  # B, T, 32 -> B, T, 256

        tokens = [obj_embedding, robot_embedding]
        if self.use_target:
            target_embedding = self.forward_target_state(
                torch.cat([
                    obs_dict['target_obj_pos_b'],  # B, T, 3
                    obs_dict['target_obj_ori_b'],  # B, T, 6
                ],dim=-1)
            )  # B, T, 9 -> B, T, 256
            tokens.append(target_embedding)

        if self.use_last_action and self.use_proprio:
            proprio_embedding = self.forward_proprio_state(
                torch.cat([
                    obs_dict['joint_pos'],        # B, T, 29 (IsaacLab BFS order)
                    obs_dict['project_gravity'],  # B, T, 3  (pelvis frame)
                ], dim=-1)
            )  # B, T, 32 -> B, T, 256
            tokens.append(proprio_embedding)

        return torch.cat(tokens, dim=1)


    @torch.no_grad()
    def output_shape(self):
        t_obs = self.shape_meta['obs']['n_obs_steps']
        n_parts = 2 + int(bool(self.use_target)) + int(bool(self.use_last_action and self.use_proprio))
        return (1, t_obs * n_parts, self.feature_dim), [t_obs] * n_parts
