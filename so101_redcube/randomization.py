"""Visual domain randomization events (Isaac Lab event functions).

These only change what the cameras see (lights, colours, textures, camera pose), never the physics, so the
same demonstrations stay valid while the image policy cannot memorise exact pixels.

Prims are addressed by path on the USD stage: shared prims under /World, per-env prims under /World/envs/env_<i>.
"""

import math

import omni.usd
import torch
from pxr import Gf, Sdf

from isaaclab.utils.math import quat_from_euler_xyz, quat_mul


def _uniform(r: tuple[float, float]) -> float:
    return float(torch.empty(1).uniform_(*r))


def _jitter(base, amount: float) -> Gf.Vec3f:
    """Add uniform noise of +-amount to each RGB channel, clamped to [0, 1]."""
    noisy = torch.tensor(base) + (torch.rand(3) * 2.0 - 1.0) * amount
    return Gf.Vec3f(*noisy.clamp(0.0, 1.0).tolist())


def randomize_dome_light(env, env_ids, intensity_range, color_jitter: float,
                         light_path: str = "/World/light", base_color=(0.75, 0.75, 0.75)) -> None:
    """Shared sky light: random intensity and slightly tinted colour (use with mode="interval")."""
    light = omni.usd.get_context().get_stage().GetPrimAtPath(light_path)
    light.GetAttribute("inputs:intensity").Set(_uniform(intensity_range))
    light.GetAttribute("inputs:color").Set(_jitter(base_color, color_jitter))


def randomize_ground(env, env_ids, base_color, brightness_range,
                     shader_path: str = "/World/defaultGroundPlane/Looks/theGrid/Shader") -> None:
    """Shared floor around the table mat: plain colour (no grid lines), random brightness."""
    shader = omni.usd.get_context().get_stage().GetPrimAtPath(shader_path)
    shader.GetAttribute("inputs:diffuse_texture").Set(Sdf.AssetPath(""))
    shader.GetAttribute("inputs:diffuse_tint").Set(Gf.Vec3f(1.0, 1.0, 1.0))
    shader.GetAttribute("inputs:enable_emission").Set(False)  # the default grid lines are emissive
    color = torch.tensor(base_color) * _uniform(brightness_range)
    shader.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(*color.clamp(0, 1).tolist()))


def randomize_env_color_lerp(env, env_ids, shader_suffix: str, attribute: str, base_color, alt_color,
                             jitter: float) -> None:
    """Per-env colour picked on the segment base_color -> alt_color, plus +-jitter.

    Real cameras see a printed cube differently (the table and wrist cameras disagree), so we train on the whole
    range between the two measured colours instead of a single value.
    """
    stage = omni.usd.get_context().get_stage()
    base, alt = torch.tensor(base_color), torch.tensor(alt_color)
    for i in env_ids.tolist():
        shader = stage.GetPrimAtPath(f"/World/envs/env_{i}{shader_suffix}")
        if shader.IsValid():
            u = torch.rand(1).item()
            shader.GetAttribute(attribute).Set(_jitter((base + (alt - base) * u).tolist(), jitter))


_WARNED: set[str] = set()


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[WARN] {msg}", flush=True)


def randomize_env_gray(env, env_ids, shader_suffixes: list[str], attribute: str, gray_range, tint: float = 0.0) -> None:
    """Per-env grey (equal RGB, small tint) for several shaders: the real arm is black 3D-printed plastic.

    Independent per-channel noise would turn black into dark green or blue, which the real arm never is.
    """
    stage = omni.usd.get_context().get_stage()
    for i in env_ids.tolist():
        g = _uniform(gray_range)
        color = (torch.full((3,), g) + (torch.rand(3) * 2 - 1) * tint).clamp(0.0, 1.0).tolist()
        for suffix in shader_suffixes:
            shader = stage.GetPrimAtPath(f"/World/envs/env_{i}{suffix}")
            if shader.IsValid() and shader.GetAttribute(attribute).IsValid():
                shader.GetAttribute(attribute).Set(Gf.Vec3f(*color))
            else:
                _warn_once(f"randomize_env_gray: no shader at <env>{suffix}; robot colour is not randomised")


def randomize_texture_brightness(env, env_ids, shader_suffix: str, scale_range) -> None:
    """Per-env brightness of a texture (the photographed table mat): only brightness, never colour or pattern."""
    stage = omni.usd.get_context().get_stage()
    for i in env_ids.tolist():
        tex = stage.GetPrimAtPath(f"/World/envs/env_{i}{shader_suffix}")
        if tex.IsValid():
            s = _uniform(scale_range)
            tex.GetAttribute("inputs:scale").Set(Gf.Vec4f(s, s, s, 1.0))


def randomize_env_lamp(env, env_ids, lamp_suffix: str, center_xy, offset_xy: float, height_range,
                       intensity_range, radius_range) -> None:
    """Per-env sphere lamp, re-drawn at every reset: position, intensity and size (size = soft vs sharp shadows).

    A per-env lamp (instead of one shared light) gives every environment its own shadow direction.
    """
    stage = omni.usd.get_context().get_stage()
    for i in env_ids.tolist():
        lamp = stage.GetPrimAtPath(f"/World/envs/env_{i}{lamp_suffix}")
        if not lamp.IsValid():
            continue
        x = center_xy[0] + _uniform((-offset_xy, offset_xy))
        y = center_xy[1] + _uniform((-offset_xy, offset_xy))
        tr = lamp.GetAttribute("xformOp:translate")
        tr.Set(type(tr.Get())(x, y, _uniform(height_range)))
        lamp.GetAttribute("inputs:intensity").Set(_uniform(intensity_range))
        lamp.GetAttribute("inputs:radius").Set(_uniform(radius_range))


def randomize_table_camera_pose(env, env_ids, pos, rot, pos_noise: float, rot_deg: float) -> None:
    """Per-env small error on the fixed table camera pose (ROS convention), to cover calibration error."""
    n, device = len(env_ids), env.device
    origins = env.scene.env_origins[env_ids]
    p = torch.tensor(pos, device=device) + origins + (torch.rand(n, 3, device=device) * 2 - 1) * pos_noise
    angles = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * math.radians(rot_deg)
    noise = quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2])
    q = quat_mul(torch.tensor(rot, device=device).repeat(n, 1), noise)
    env.scene["table_cam"].set_world_poses(p, q, env_ids=env_ids, convention="ros")
