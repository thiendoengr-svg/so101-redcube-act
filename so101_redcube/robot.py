"""SO-101 arm articulation."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from .paths import ROBOT_USD

ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
GRIPPER_JOINT = "Jaw"
JOINTS = ARM_JOINTS + [GRIPPER_JOINT]

SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS, stiffness=400.0, damping=40.0),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[GRIPPER_JOINT], effort_limit_sim=5.0, velocity_limit_sim=2.0, stiffness=200.0, damping=20.0
        ),
    },
)
