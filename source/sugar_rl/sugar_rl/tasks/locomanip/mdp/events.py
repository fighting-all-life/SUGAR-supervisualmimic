from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        # update the offset in action since it is not updated automatically
        env.action_manager.get_term("JointPositionAction")._offset[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # sample random CoM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # get the current com of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the com in range
    coms[:, body_ids, :3] += rand_samples

    # Set the new coms
    asset.root_physx_view.set_coms(coms, env_ids)


def randomize_rigid_object_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize center of mass (CoM) of a `RigidObject` (2-D `(N, 7)` or 3-D `(N, 1, 7)`) or `Articulation`.

    Caches exact sampled `(num_envs, 3)` offset on `asset._sugar_com_offset_cpu` so
    `SugarEnvBridge.extract_obj_load_gt()` recovers exact eccentric CoM ground truth for V2.2 `aux_load_head`.
    """
    asset = env.scene[asset_cfg.name]
    num_envs = int(env.scene.num_envs)
    if env_ids is None:
        env_ids = torch.arange(num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, dtype=torch.float32, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu")

    coms = asset.root_physx_view.get_coms().clone()
    if coms.ndim == 2:
        # IsaacLab `RigidObject` PhysX view: shape `(num_envs, 7)`
        coms[env_ids, :3] += rand_samples
    else:
        # 3-D shape `(num_envs, num_bodies, 7)`
        if asset_cfg.body_ids == slice(None):
            num_b = int(coms.shape[1])
            body_ids = torch.arange(num_b, dtype=torch.long, device="cpu")
        else:
            body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.long, device="cpu")
        coms[env_ids[:, None], body_ids, :3] += rand_samples.unsqueeze(1)

    asset.root_physx_view.set_coms(coms, env_ids)

    cached = getattr(asset, "_sugar_com_offset_cpu", None)
    if not isinstance(cached, torch.Tensor) or tuple(cached.shape) != (num_envs, 3):
        cached = torch.zeros((num_envs, 3), dtype=torch.float32, device="cpu")
    cached[env_ids] = rand_samples
    asset._sugar_com_offset_cpu = cached

def push_by_setting_velocity_on_contact(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    command_name: str, 
    asset_cfg: SceneEntityCfg,
):
    """
    Apply random velocity only when dual-hand contact is detected.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    command: MotionCommand = env.command_manager.get_term(command_name)
    contact_label = command.contact_label[env_ids]
    if not contact_label.any():
        return

    pushed_env_ids = env_ids[contact_label]

    vel_w = asset.data.root_vel_w[pushed_env_ids]
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    
    vel_w += math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], vel_w.shape, device=asset.device)
    
    asset.write_root_velocity_to_sim(vel_w, env_ids=pushed_env_ids)


def randomize_g1_joint_friction_and_armature(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    leg_friction_range: tuple[float, float] = (0.15, 0.65),
    arm_friction_range: tuple[float, float] = (0.04, 0.20),
    armature_scale_range: tuple[float, float] = (0.90, 1.10),
):
    """Randomize G1 gearbox static/Coulomb joint friction deadband and rotor armature for Sim2Real."""
    asset: Articulation = env.scene[asset_cfg.name]
    dev = asset.device
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=dev)
    n_e = len(env_ids)
    n_j = asset.num_joints
    if n_e == 0 or n_j == 0:
        return

    try:
        j_names = list(asset.joint_names)
        f_lo = torch.tensor(
            [leg_friction_range[0] if any(t in n for t in ("hip_", "knee_", "ankle_", "waist_")) else arm_friction_range[0] for n in j_names],
            dtype=torch.float32,
            device=dev,
        )
        f_hi = torch.tensor(
            [leg_friction_range[1] if any(t in n for t in ("hip_", "knee_", "ankle_", "waist_")) else arm_friction_range[1] for n in j_names],
            dtype=torch.float32,
            device=dev,
        )
        fric = f_lo.unsqueeze(0) + torch.rand((n_e, n_j), device=dev) * (f_hi - f_lo).unsqueeze(0)
        if hasattr(asset, "write_joint_friction_coefficient_to_sim"):
            asset.write_joint_friction_coefficient_to_sim(fric, env_ids=env_ids)
        elif hasattr(asset, "write_joint_friction_to_sim"):
            asset.write_joint_friction_to_sim(fric, env_ids=env_ids)
    except Exception:
        pass

    try:
        if hasattr(asset.data, "default_joint_armature") and hasattr(asset, "write_joint_armature_to_sim"):
            base_arm = asset.data.default_joint_armature[env_ids].to(dev).clone()
            scale = armature_scale_range[0] + torch.rand((n_e, n_j), device=dev) * (
                armature_scale_range[1] - armature_scale_range[0]
            )
            asset.write_joint_armature_to_sim(base_arm * scale, env_ids=env_ids)
    except Exception:
        pass
