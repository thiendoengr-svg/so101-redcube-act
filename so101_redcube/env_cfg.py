"""Environment configs for the red-cube task.

    RedCubeEnvCfg            base: robot, red cube, photographed table mat, joint-position actions, Mimic subtasks
    RedCubeTeleopEnvCfg      + visual target post; used to record teleop demos and to annotate them
    RedCubeCameraEnvCfg      + table / wrist cameras and visual domain randomization; used to evaluate the policy
    RedCubeMimicCameraEnvCfg = camera env used by Mimic to generate demos, so the generated file contains images

Units: metres, radians. All positions are local to each env (the robot base is at the env origin).
"""

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mimic_env_cfg import DataGenConfig, MimicEnvCfg, SubTaskConfig
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg, TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass

from . import mdp as task_mdp
from . import randomization as dr
from .paths import TEXTURE_DIR
from .robot import ARM_JOINTS, GRIPPER_JOINT, SO101_CFG

# ----- layout ------------------------------------------------------------------------------------------------
TARGET = (0.154, -0.225, 0.0)  # where the cube must be placed
CUBE_CENTER = (-0.13, -0.215)  # centre of the cube spawn zone
CUBE_HALF_XY = (0.02, 0.02)  # spawn zone = 4 x 4 cm
CUBE_YAW_DEG = 30.0  # cube yaw drawn in +-30 deg

# ----- cameras (poses measured on the real robot, ROS convention, quaternion w x y z) -------------------------
TABLE_CAM_POS = (-0.0008, -0.5146, 0.3941)
TABLE_CAM_ROT = (0.28448, -0.95775, -0.02467, 0.03431)
TABLE_CAM_SIZE = (224, 128)  # width, height
TABLE_CAM_APERTURE = 30.32  # mm, with 24 mm focal length
WRIST_CAM_POS = (0.0051, 0.0905, -0.0013)  # relative to the "gripper" link
WRIST_CAM_ROT = (0.27382, 0.96163, -0.00767, 0.01519)
WRIST_CAM_SIZE = 128
WRIST_CAM_APERTURE = 28.84  # 62 deg field of view, the widest square crop of the real (undistorted) fisheye

PINHOLE = sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955,
                                     clipping_range=(0.01, 3.0))
LAMP_INTENSITY = (8.0e4, 2.0e5)
RED_COLORS = ((0.32, 0.09, 0.12), (0.82, 0.36, 0.38))  # cube colour seen by the real wrist / table camera


@configclass
class RedCubeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=150.0))
    # per-env lamp: the main light source, casts shadows like a ceiling lamp
    lamp = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Lamp",
                        spawn=sim_utils.SphereLightCfg(intensity=LAMP_INTENSITY[0], radius=0.1, treat_as_point=False),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.2, 1.0)))
    # textured quad = photo of the real cardboard table mat
    table_mat = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/TableMat",
                             spawn=sim_utils.UsdFileCfg(usd_path=str(TEXTURE_DIR / "real_table.usda")))
    robot = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cube_red = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeRed",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
                                                            friction_combine_mode="max", restitution_combine_mode="min"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RED_COLORS[1]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*CUBE_CENTER, 0.02)),
    )
    # gripper tip = 10 cm below the gripper link origin
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", name="tip",
                                                    offset=OffsetCfg(pos=(0.0, 0.0, -0.1)))],
    )


@configclass
class ActionsCfg:
    # absolute joint targets (rad), 5 arm joints + jaw; same as what a leader arm produces
    arm_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=ARM_JOINTS, scale=1.0, use_default_offset=False)
    gripper_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[GRIPPER_JOINT], scale=1.0,
                                                use_default_offset=False)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        ee_pos = ObsTerm(func=task_mdp.ee_pos)
        ee_quat = ObsTerm(func=task_mdp.ee_quat)
        cube_pos = ObsTerm(func=task_mdp.cube_pos)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class SubtaskCfg(ObsGroup):
        grasp = ObsTerm(func=task_mdp.grasped)
        place = ObsTerm(func=task_mdp.placed, params={"target": TARGET})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class EventCfg:
    reset_robot = EventTerm(func=mdp.reset_joints_by_scale, mode="reset",
                            params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)})
    reset_cube = EventTerm(func=task_mdp.reset_cube, mode="reset",
                           params={"half_xy": CUBE_HALF_XY, "yaw_deg": CUBE_YAW_DEG})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=task_mdp.placed_and_retracted, params={"target": TARGET})


@configclass
class RewardsCfg:
    """No rewards: this task is learned by imitation."""


@configclass
class RedCubeEnvCfg(ManagerBasedRLEnvCfg, MimicEnvCfg):
    scene: RedCubeSceneCfg = RedCubeSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    datagen_config: DataGenConfig = DataGenConfig()
    subtask_configs: dict = {}

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = 0.01  # 100 Hz physics
        self.decimation = 5  # 20 Hz control
        self.sim.render_interval = 2
        self.episode_length_s = 25.0
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.gpu_max_rigid_contact_count = 1024 * 1024
        self.sim.physx.gpu_max_rigid_patch_count = 160 * 1024

        self.datagen_config.name = "so101_redcube"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.max_num_failures = 200
        self.datagen_config.generation_select_src_per_subtask = True
        self.datagen_config.seed = 1
        # Mimic splits every demo into these segments and re-targets each one to the new object pose.
        # The key "robot" must match the eef name used by the mimic env and the annotated dataset.
        self.subtask_configs["robot"] = [
            SubTaskConfig(  # 1. reach and grasp: replayed relative to the cube pose
                object_ref="cube_red",
                subtask_term_signal="grasp",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.01,
                # 15 interpolation steps: the start pose (home) is also transformed around the cube, a short
                # bridge makes the first commands jump
                num_interpolation_steps=15,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Grasp the red cube",
            ),
            SubTaskConfig(  # 2. carry, place, release, retract: the target is fixed, so replay in absolute terms
                object_ref=None,
                subtask_term_signal=None,
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                action_noise=0.002,  # small: noise here shows up as a shaky release
                num_interpolation_steps=15,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Place the cube on the target and retract",
            ),
        ]


@configclass
class RedCubeTeleopEnvCfg(RedCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 120.0  # humans are slow; the recorder decides when a demo ends
        # thin green post at the target so the operator can line up (visual only, no collision, not observed)
        self.scene.target_post = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TargetPost",
            spawn=sim_utils.CylinderCfg(radius=0.02, height=0.15, axis="Z",
                                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(TARGET[0], TARGET[1], 0.075)),
        )


@configclass
class RedCubeCameraEnvCfg(RedCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        scene, obs, events = self.scene, self.observations, self.events
        scene.table_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/table_cam",
            offset=TiledCameraCfg.OffsetCfg(pos=TABLE_CAM_POS, rot=TABLE_CAM_ROT, convention="ros"),
            data_types=["rgb"], spawn=PINHOLE.replace(horizontal_aperture=TABLE_CAM_APERTURE),
            width=TABLE_CAM_SIZE[0], height=TABLE_CAM_SIZE[1],
        )
        scene.wrist_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/gripper/wrist_cam",
            offset=TiledCameraCfg.OffsetCfg(pos=WRIST_CAM_POS, rot=WRIST_CAM_ROT, convention="ros"),
            data_types=["rgb"], spawn=PINHOLE.replace(horizontal_aperture=WRIST_CAM_APERTURE),
            width=WRIST_CAM_SIZE, height=WRIST_CAM_SIZE,
        )
        # raw uint8 images, like Isaac Lab's visuomotor examples
        obs.policy.table_cam = ObsTerm(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("table_cam"),
                                                               "data_type": "rgb", "normalize": False})
        obs.policy.wrist_cam = ObsTerm(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist_cam"),
                                                               "data_type": "rgb", "normalize": False})
        self.image_obs_list = ["table_cam", "wrist_cam"]
        self.num_rerenders_on_reset = 3  # otherwise the first frame after a reset shows the previous episode
        self.sim.render.antialiasing_mode = "FXAA"  # same sharpness whatever the number of envs

        # ---- visual domain randomization
        events.light = EventTerm(func=dr.randomize_dome_light, mode="interval", interval_range_s=(4.0, 8.0),
                                 is_global_time=True, params={"intensity_range": (60.0, 250.0), "color_jitter": 0.05})
        ground = {"base_color": (0.24, 0.25, 0.23), "brightness_range": (0.8, 1.2)}
        events.ground_startup = EventTerm(func=dr.randomize_ground, mode="startup", params=ground)
        events.ground = EventTerm(func=dr.randomize_ground, mode="interval", interval_range_s=(4.0, 8.0),
                                  is_global_time=True, params=ground)
        events.lamp = EventTerm(func=dr.randomize_env_lamp, mode="reset",
                                params={"lamp_suffix": "/Lamp", "center_xy": (0.0, -0.2), "offset_xy": 0.35,
                                        "height_range": (0.6, 0.9), "intensity_range": LAMP_INTENSITY,
                                        "radius_range": (0.02, 0.12)})
        events.table_brightness = EventTerm(func=dr.randomize_texture_brightness, mode="reset",
                                            params={"shader_suffix": "/TableMat/Looks/Mat/Tex", "scale_range": (0.75, 1.25)})
        events.robot_color = EventTerm(
            func=dr.randomize_env_gray, mode="reset",
            params={"shader_suffixes": ["/Robot/Looks/material_a_3d_printed/Shader", "/Robot/Looks/material_sts3215/Shader"],
                    "attribute": "inputs:diffuse_color_constant", "gray_range": (0.01, 0.06), "tint": 0.005})
        events.cube_color = EventTerm(
            func=dr.randomize_env_color_lerp, mode="reset",
            params={"shader_suffix": "/CubeRed/geometry/material/Shader", "attribute": "inputs:diffuseColor",
                    "base_color": RED_COLORS[0], "alt_color": RED_COLORS[1], "jitter": 0.02})
        events.table_cam_pose = EventTerm(
            func=dr.randomize_table_camera_pose, mode="reset",
            params={"pos": TABLE_CAM_POS, "rot": TABLE_CAM_ROT, "pos_noise": 0.01, "rot_deg": 1.5})


@configclass
class RedCubeMimicCameraEnvCfg(RedCubeCameraEnvCfg):
    """Identical to the camera env; a separate name keeps "generation" and "evaluation" settings independent."""
