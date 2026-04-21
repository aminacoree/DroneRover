from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import math
import numpy as np
import os
from pxr import UsdGeom, Gf
import configparser
# import Usd
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import get_stage_units
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.asset.importer.urdf import _urdf
import omni.kit.commands
from urdf import load_robots
from simconfig import load_config, get_drone_target, get_rover_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- WORLD ----------
my_world = World(stage_units_in_meters=1.0)
my_world.scene.add_default_ground_plane()
set_camera_view(
    eye=[3.0, 0.0, 2.0],
    target=[0.0, 0.0, 0.5],
    camera_prim_path="/OmniverseKit_Persp",
)

stage_units = get_stage_units()

# ---------- IMPORT URDF ----------
urdfs = [
    {
        "name": "drone",
        "path": os.path.join(BASE_DIR, "akiya_description", "urdf", "akiya.urdf"),
    },
    {
        "name": "rover",
        "path": os.path.join(BASE_DIR, "ugv_description", "urdf", "ugv_rover.urdf"),
    },
]
robots = load_robots(urdfs)
drone = robots.get("drone")
rover = robots.get("rover")



# ---------- POGNALI ---------------
my_world.reset()

# ---------- DRONE INITIAL POSE ----------
start_height = 0.5
cruise_height = 1.5
base_pos = np.array([0.0, 0.0, start_height], dtype=float)

# базовый yaw (-270°), который даёт ровный дрон
base_yaw = 0.0  # world yaw for the drone visual heading

DRONE_LEVEL_ROLL = math.pi / 2
DRONE_LEVEL_PITCH = 0.0
DRONE_LEVEL_YAW = math.radians(-270.0)
DRONE_YAW_SMOOTH_SPEED = 2.0

ROVER_ROLL_OFFSET = 0.0
ROVER_PITCH_OFFSET = 0.0
ROVER_YAW_OFFSET = 0.0
ROVER_TURN_SPEED = 1.6
ROVER_ACCEL = 1.2
ROVER_BRAKE = 2.0
ROVER_SLOWDOWN_DISTANCE = 0.5

def euler_to_quat_wxyz(rx: float, ry: float, rz: float) -> np.ndarray:
    # Isaac Sim set_world_poses() expects scalar-first quaternions: [w, x, y, z].
    return euler_angles_to_quats(
        np.array([rx, ry, rz], dtype=np.float32),
        degrees=False,
        extrinsic=True,
    ).astype(np.float32)

def quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )

def wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle

def step_angle(current: float, target: float, max_step: float) -> float:
    error = wrap_angle(target - current)
    step = max(-max_step, min(max_step, error))
    return wrap_angle(current + step)

DRONE_MODEL_FIX_QUAT = euler_to_quat_wxyz(
    DRONE_LEVEL_ROLL,
    DRONE_LEVEL_PITCH,
    DRONE_LEVEL_YAW,
)

def rover_quat_wxyz(yaw_world: float) -> np.ndarray:
    return euler_to_quat_wxyz(
        ROVER_ROLL_OFFSET,
        ROVER_PITCH_OFFSET,
        yaw_world + ROVER_YAW_OFFSET,
    )

def drone_quat_wxyz(yaw_world: float) -> np.ndarray:
    return quat_multiply_wxyz(
        euler_to_quat_wxyz(0.0, 0.0, yaw_world),
        DRONE_MODEL_FIX_QUAT,
    )

def move_rover_to_shared_target(
    rover,
    rover_state: dict,
    target_x: float,
    target_y: float,
    dt: float,
    stage_units: float,
    speed: float = 1.0,
    start_delay: float = 3.0,
    stop_distance: float = 0.2,
    rover_z: float = 0.0,
):
    rover_state["time"] += dt

    # подбери это значение под модель

    if rover_state["time"] < start_delay:
        rover_quat = rover_quat_wxyz(rover_state["yaw"])

        positions = np.array(
            [[rover_state["x"], rover_state["y"], rover_z]],
            dtype=np.float32,
        )
        orientations = rover_quat[None, :]

        rover.set_world_poses(
            positions=(positions / stage_units),
            orientations=orientations,
        )
        return rover_state

    rover_xy = np.array([rover_state["x"], rover_state["y"]], dtype=float)
    target_xy = np.array([target_x, target_y], dtype=float)

    error = target_xy - rover_xy
    dist = np.linalg.norm(error)

    desired_yaw = rover_state["yaw"]
    target_speed = 0.0

    if dist > stop_distance:
        direction = error / dist
        desired_yaw = math.atan2(direction[1], direction[0])

        remaining = max(0.0, dist - stop_distance)
        speed_scale = min(1.0, remaining / ROVER_SLOWDOWN_DISTANCE)
        target_speed = speed * speed_scale

    accel_limit = ROVER_ACCEL if target_speed >= rover_state["speed"] else ROVER_BRAKE
    speed_step = accel_limit * dt
    speed_error = target_speed - rover_state["speed"]
    rover_state["speed"] += max(-speed_step, min(speed_step, speed_error))
    rover_state["speed"] = max(0.0, min(speed, rover_state["speed"]))

    rover_state["yaw"] = step_angle(
        rover_state["yaw"],
        desired_yaw,
        ROVER_TURN_SPEED * dt,
    )

    if dist > 1e-6 and rover_state["speed"] > 1e-4:
        direction = error / dist
        move_step = min(rover_state["speed"] * dt, max(0.0, dist - stop_distance))
        rover_state["x"] += direction[0] * move_step
        rover_state["y"] += direction[1] * move_step

    rover_quat = rover_quat_wxyz(rover_state["yaw"])

    positions = np.array(
        [[rover_state["x"], rover_state["y"], rover_z]],
        dtype=np.float32,
    )
    orientations = rover_quat[None, :]

    rover.set_world_poses(
        positions=(positions / stage_units),
        orientations=orientations,
    )

    return rover_state

drone_visual_yaw = base_yaw
drone_quat = drone_quat_wxyz(drone_visual_yaw)
orientations = drone_quat[None, :]

drone.set_world_poses(
    positions=(base_pos / stage_units)[None, :],
    orientations=orientations,
)

rover_state = {
    "time": 0.0,
    "x": 0.0,
    "y": -1.0,
    "yaw": 0.0,
    "speed": 0.0,
}

print("num_dof:", drone.num_dof)
dofs = drone.num_dof

# ---------- PROPELLERS ----------
base_spin_vel = np.array([80.0, -80.0, 80.0, -80.0], dtype=np.float32)  # rad/s
num_rotors = min(4, dofs)
rotor_angles = np.zeros(num_rotors, dtype=np.float32)

# ---------- Height "Physics" + PID ----------
dt = 1.0 / 60.0
step = 0

mass = 1.0
g = 9.81
k_thrust = 25.0

z = start_height
vz = 0.0

Kp = 2.0
Ki = 0.8
Kd = 0.7

integral_err = 0.0
prev_err = 0.0

hover_throttle = (mass * g) / k_thrust  # approx 0.39

# ---------- Phase Times ----------
prep_time      = 5.0       # <-- 5 seconds before flight
t_takeoff_end  = prep_time + 2.0          # end of takeoff
t_hover_end    = t_takeoff_end + 3.0      # end of hanging
t_forward_end  = t_hover_end + 4.0        # end of forward flight
t_back_end     = t_forward_end + 4.0      # end of backward flight
t_land_end     = t_back_end + 3.0         # end of landing

x = 0.0
y = 0.0
config = load_config(BASE_DIR)

tx, ty, tz = get_drone_target(config)
rover_speed, rover_start_delay = get_rover_config(config)



while simulation_app.is_running():
    t = step * dt

    # ---------- ALTITUDE TARGET BY PHASE ----------
    if t < prep_time:
        # preparation, drone is waiting
        z_target = start_height
        # light prop rotating
        throttle_manual = 0.2
        use_pid = False
    else:
        use_pid = True

        if prep_time <= t < t_takeoff_end:
            # takeoff
            s = (t - prep_time) / (t_takeoff_end - prep_time)
            s = max(0.0, min(1.0, s))
            s_eased = 0.5 - 0.5 * math.cos(math.pi * s)
            z_target = start_height + (cruise_height - start_height) * s_eased

        elif t_takeoff_end <= t < t_hover_end:
            z_target = cruise_height

        elif t_hover_end <= t < t_back_end:
            # полёт вперёд/назад — держим высоту
            z_target = cruise_height

        elif t_back_end <= t < t_land_end:
            # посадка
            s = (t - t_back_end) / (t_land_end - t_back_end)
            s = max(0.0, min(1.0, s))
            s_eased = 0.5 - 0.5 * math.cos(math.pi * s)
            z_target = cruise_height - (cruise_height - start_height) * s_eased

        else:
            # после посадки
            z_target = start_height

    # ---------- THROTTLE / PID ----------
    if t < prep_time:
        # idle phase: no PID, just weak prop rotation
        throttle = throttle_manual
    elif t < t_land_end:
        # PID by height
        error = z_target - z

        integral_err += error * dt
        integral_err = max(-2.0, min(2.0, integral_err))

        derivative = (error - prev_err) / dt if step > 0 else 0.0
        prev_err = error

        u = Kp * error + Ki * integral_err + Kd * derivative
        throttle = hover_throttle + u
        throttle = max(0.0, min(1.0, throttle))
    else:
        # After landing, we turn off everything.
        throttle = 0.0
        z = start_height
        vz = 0.0
        integral_err = 0.0
        prev_err = 0.0

    # ---------- ROTOR SPEEDS ----------
    rotor_omega = base_spin_vel[:num_rotors] * throttle
    rotor_angles += rotor_omega * dt
    rotor_angles = (rotor_angles + math.pi) % (2 * math.pi) - math.pi

    joint_pos = np.zeros((1, dofs), dtype=np.float32)
    joint_pos[0, :num_rotors] = rotor_angles
    drone.set_joint_positions(joint_pos)

    joint_vel = np.zeros((1, dofs), dtype=np.float32)
    joint_vel[0, :num_rotors] = rotor_omega
    drone.set_joint_velocities(joint_vel)

    # ---------- VERTICAL DYNAMICS ----------
    if t < prep_time:
        # in prep time we don't move by z at all
        z = start_height
        vz = 0.0
    elif t < t_land_end:
        T = k_thrust * throttle
        damping = 1.5
        az = (T / mass) - g - damping * vz

        vz += az * dt
        vz = max(-3.0, min(3.0, vz))
        z += vz * dt

        if z < start_height:
            z = start_height
            vz = 0.0
    else:
        z = start_height
        vz = 0.0

    # ---------- TARGET FOLLOWING (X, Y) ----------
    target_xy = np.array([tx, ty], dtype=float)
    pos_xy = np.array([x, y], dtype=float)

    err_xy = target_xy - pos_xy
    dist_xy = np.linalg.norm(err_xy)
    desired_drone_yaw = drone_visual_yaw

    # move in (x, y) plane only after takeoff
    if t_takeoff_end <= t < t_back_end:
        if dist_xy > 0.05:
            v_cmd_xy = 0.8 * err_xy
            v_cmd_xy = np.clip(v_cmd_xy, -0.5, 0.5)

            x += v_cmd_xy[0] * dt
            y += v_cmd_xy[1] * dt
            desired_drone_yaw = math.atan2(v_cmd_xy[1], v_cmd_xy[0])

    # ---------- ORIENTATION ----------
    drone_visual_yaw = step_angle(
        drone_visual_yaw,
        desired_drone_yaw,
        DRONE_YAW_SMOOTH_SPEED * dt,
    )
    drone_quat = drone_quat_wxyz(drone_visual_yaw)
    orientations = drone_quat[None, :]

    # ---------- APPLY POSE ----------
    base_pos[:] = [x, y, z]
    positions = (base_pos / stage_units)[None, :]

    drone.set_world_poses(
        positions=positions,
        orientations=orientations,
    )

    rover_state = move_rover_to_shared_target(
        rover=rover,
        rover_state=rover_state,
        target_x=x,
        target_y=y,
        dt=dt,
        stage_units=stage_units,
        speed=rover_speed,
        start_delay=prep_time,
        stop_distance=0.05,
        rover_z=0.0,
)

    my_world.step(render=True)
    step += 1
