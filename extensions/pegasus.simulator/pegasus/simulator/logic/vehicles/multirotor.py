"""
| File: multirotor.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2024, Marcelo Jacinto. All rights reserved.
| Description: Definition of the Multirotor class which is used as the base for all the multirotor vehicles.
"""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from scipy.spatial.transform import Rotation

# The vehicle interface
from pegasus.simulator.logic.vehicles.vehicle import Vehicle

# Mavlink interface
from pegasus.simulator.logic.backends.px4_mavlink_backend import PX4MavlinkBackend, PX4MavlinkBackendConfig

# Sensors and dynamics setup
from pegasus.simulator.logic.dynamics import LinearDrag
from pegasus.simulator.logic.thrusters import QuadraticThrustCurve
from pegasus.simulator.logic.sensors import Barometer, IMU, Magnetometer, GPS

class MultirotorConfig:
    """
    A data class that is used for configuring a Multirotor
    """

    def __init__(self):
        """
        Initialization of the MultirotorConfig class
        """

        # Stage prefix of the vehicle when spawning in the world
        self.stage_prefix = "quadrotor"

        # The USD file that describes the visual aspect of the vehicle (and some properties such as mass and moments of inertia)
        self.usd_file = ""

        # The default thrust curve for a quadrotor and dynamics relating to drag
        self.thrust_curve = QuadraticThrustCurve()
        self.drag = LinearDrag([0.50, 0.30, 0.0])

        # How the propellers are animated. None spins each one at a fixed speed whenever its rotor makes thrust.
        # A number spins each one at its rotor's velocity divided by it, in the rotor's direction of rotation
        # (Gazebo's MulticopterMotorModel calls it rotorVelocitySlowdownSim; 10 keeps the propellers visible at
        # the rendering rate)
        self.propeller_slowdown = None

        # The default sensors for a quadrotor
        self.sensors = [Barometer(), IMU(), Magnetometer(), GPS()]

        # The default graphical sensors for a quadrotor
        self.graphical_sensors = []

        # The default omnigraphs for a quadrotor
        self.graphs = []

        # The backends for actually sending commands to the vehicle. By default use mavlink (with default mavlink configurations)
        # [Can be None as well, if we do not desired to use PX4 with this simulated vehicle]. It can also be a ROS2 backend
        # or your own custom Backend implementation!
        self.backends = [PX4MavlinkBackend(config=PX4MavlinkBackendConfig())]


class Multirotor(Vehicle):
    """Multirotor class - It defines a base interface for creating a multirotor
    """
    def __init__(
        self,
        # Simulation specific configurations
        stage_prefix: str = "quadrotor",
        usd_file: str = "",
        vehicle_id: int = 0,
        # Spawning pose of the vehicle
        init_pos=[0.0, 0.0, 0.07],
        init_orientation=[0.0, 0.0, 0.0, 1.0],
        config=MultirotorConfig(),
    ):
        """Initializes the multirotor object

        Args:
            stage_prefix (str): The name the vehicle will present in the simulator when spawned. Defaults to "quadrotor".
            usd_file (str): The USD file that describes the looks and shape of the vehicle. Defaults to "".
            vehicle_id (int): The id to be used for the vehicle. Defaults to 0.
            init_pos (list): The initial position of the vehicle in the inertial frame (in ENU convention). Defaults to [0.0, 0.0, 0.07].
            init_orientation (list): The initial orientation of the vehicle in quaternion [qx, qy, qz, qw]. Defaults to [0.0, 0.0, 0.0, 1.0].
            config (MultirotorConfig, optional): Defaults to MultirotorConfig().
        """

        # 1. Initiate the Vehicle object itself
        super().__init__(stage_prefix, usd_file, init_pos, init_orientation, config.sensors, config.graphical_sensors, config.graphs, config.backends)

        # 2. Setup the dynamics of the system - get the thrust curve of the vehicle from the configuration
        self._thrusters = config.thrust_curve
        self._drag = config.drag
        self._propeller_slowdown = config.propeller_slowdown

        # Articulation handle — created lazily after simulation starts (physics tensor entity required)
        self._articulation: Articulation | None = None
        # Cache DOF indices for rotor joints keyed by rotor number
        self._rotor_dof_indices: dict[int, int] = {}
        self._propeller_velocities: dict[int, float] = {}
        # The body each rotor's joint hangs from, keyed by rotor number (see _rotor_parent)
        self._rotor_parents: dict[int, str] = {}
        # The rotors' links, read for their own velocities when they hang from something other than the body
        self._rotor_links: RigidPrim | None = None

    @property
    def rotor_velocities(self) -> list:
        """The angular velocity each rotor turns at, in rad/s, from the thrust curve.

        Returns:
            list: one value per rotor
        """
        return list(self._thrusters.velocity)

    @property
    def rotor_advance_ratios(self) -> list:
        """Each rotor's advance ratio, the air's speed across its disc over its tip speed, from the thrust curve
        (0 for each rotor if the thrust curve doesn't give it).

        Returns:
            list: one value per rotor
        """
        return list(getattr(self._thrusters, "advance_ratio", [0.0] * len(self._thrusters.velocity)))

    def start(self):
        """Set up the articulation handle when simulation starts."""
        self._articulation = Articulation(paths=self._stage_prefix)
        self._rotor_dof_indices = {}
        self._rotor_parents = {}
        self._rotor_links = None

    def stop(self):
        """Release the articulation handle when simulation stops."""
        self._articulation = None
        self._rotor_dof_indices = {}
        self._rotor_parents = {}
        self._rotor_links = None

    def update(self, dt: float, context=None):
        """
        Method that computes and applies the forces to the vehicle in simulation based on the motor speed.
        This callback is called on every physics step.

        Args:
            dt (float): The time elapsed between the previous and current function calls (s).
            context: Physics step context (unused, required by SimulationManager callback signature).
        """

        # Get the desired angular velocities for each rotor from the first backend (can be mavlink or other) expressed in rad/s
        if len(self._backends) != 0:
            desired_rotor_velocities = self._backends[0].input_reference()
        else:
            desired_rotor_velocities = [0.0 for i in range(self._thrusters._num_rotors)]

        # Input the desired rotor velocities in the thruster model
        self._thrusters.set_input_reference(desired_rotor_velocities)

        # On a flexible frame, each rotor's own velocity (its arm moves against the body), for the air through it
        self._give_rotor_velocities()

        # Get the desired forces to apply to the vehicle
        forces_z, _, rolling_moment = self._thrusters.update(self._state, dt)

        # Apply force to each rotor
        for i in range(4):

            # Apply the force in Z on the rotor frame
            self.apply_force([0.0, 0.0, forces_z[i]], body_part="/rotor" + str(i))

            # Generate the rotating propeller visual effect
            self.handle_propeller_visual(i, forces_z[i])
        self._write_propeller_velocities()

        # Apply each rotor's rolling moment (its drag torque) and its share of the wake moment to the body its rotor
        # joint hangs from: the vehicle's body, or an arm on a flexible frame, where they act.
        wake = self._thrusters.wake_moment
        moments = getattr(self._thrusters, "rolling_moments", None)
        wakes = getattr(self._thrusters, "wake_moments", None)
        if moments is None:
            self.apply_torque([wake[0], wake[1], rolling_moment + wake[2]], "/body")
        else:
            on_body = np.zeros(3) if wakes is not None else np.array(wake, dtype=float)
            for i, moment in enumerate(moments):
                torque = np.array([0.0, 0.0, moment]) + (wakes[i] if wakes is not None else 0.0)
                parent = self._rotor_parent(i)
                if parent == "/body":
                    on_body += torque
                else:
                    self.apply_torque(list(torque), parent)
            self.apply_torque(list(on_body), "/body")

        # Compute the total linear drag force to apply to the vehicle's body frame
        drag = self._drag.update(self._state, dt)
        self.apply_force(drag, body_part="/body")

        # Call the update methods in all backends
        for backend in self._backends:
            backend.update(dt)

    def _give_rotor_velocities(self):
        """Give the thrust curve each rotor link's own velocity (body frame), if any rotor hangs from something other
        than the body (a flexible frame's arm) and the thrust curve takes it; otherwise it works them out from the
        body's motion. Reading each rotor's own motion keeps one part of the frame's motion (the body's twisting) out
        of the air through rotors held by another."""
        num = self._thrusters._num_rotors
        if not hasattr(self._thrusters, "set_rotor_velocities"):
            return
        if all(self._rotor_parent(i) == "/body" for i in range(num)):
            self._thrusters.set_rotor_velocities(None)
            return
        if self._rotor_links is None:
            self._rotor_links = RigidPrim(paths=[self._stage_prefix + "/rotor" + str(i) for i in range(num)])
        linear, _ = self._rotor_links.get_velocities()
        world = linear.numpy().astype(np.float64)
        self._thrusters.set_rotor_velocities(list(Rotation.from_quat(self._state.attitude).inv().apply(world)))

    def _rotor_parent(self, rotor_number: int) -> str:
        """The body rotor `rotor_number`'s joint hangs from (its physics:body0), as a sub-path of the vehicle, e.g.
        "/body" or "/arm_front_right"; "/body" if the rotor has no joint, or the joint's parent is outside the
        vehicle. Looked up once per run."""
        parent = self._rotor_parents.get(rotor_number)
        if parent is None:
            parent = "/body"
            stage = omni.usd.get_context().get_stage()
            rotor = stage.GetPrimAtPath(self._stage_prefix + "/rotor" + str(rotor_number))
            for prim in Usd.PrimRange(rotor) if rotor.IsValid() else []:
                joint = UsdPhysics.Joint(prim)
                if not joint:
                    continue
                targets = joint.GetBody0Rel().GetTargets()
                if targets and str(targets[0]).startswith(self._stage_prefix + "/"):
                    parent = str(targets[0])[len(self._stage_prefix):]
                break
            self._rotor_parents[rotor_number] = parent
        return parent

    def _get_rotor_dof_index(self, rotor_number: int) -> int | None:
        """Return the cached DOF index for the given rotor joint, computing it on first use."""
        if rotor_number in self._rotor_dof_indices:
            return self._rotor_dof_indices[rotor_number]

        if self._articulation is None:
            return None

        joint_name = "joint" + str(rotor_number)
        try:
            idx_array = self._articulation.get_dof_indices(joint_name)
            idx = int(idx_array.numpy()[0])
            self._rotor_dof_indices[rotor_number] = idx
            return idx
        except Exception:
            return None

    def handle_propeller_visual(self, rotor_number: int, force: float):
        """
        Auxiliar method used to choose the joint velocity of each rotor (for animation purposes) based on the
        amount of force being applied on each joint. _write_propeller_velocities writes them, once a step.

        Args:
            rotor_number (int): The number of the rotor to generate the rotation animation.
            force (float): The force that is being applied on that rotor.
        """
        if self._articulation is None or not self._articulation.is_physics_tensor_entity_valid():
            return

        dof_idx = self._get_rotor_dof_index(rotor_number)
        if dof_idx is None:
            return

        # Spinning at the rotor's velocity, slowed down. The rotor direction is the sign of the rolling moment the
        # rotor applies to the body, so the propeller itself spins the other way about the joint's axis
        if self._propeller_slowdown:
            velocity = -self._thrusters.velocity[rotor_number] * self._thrusters.rot_dir[rotor_number] / self._propeller_slowdown
        # Spinning when armed but not applying force
        elif 0.0 < force < 0.1:
            velocity = 5.0 * self._thrusters.rot_dir[rotor_number]
        # Spinning when armed and applying force
        elif 0.1 <= force:
            velocity = 100.0 * self._thrusters.rot_dir[rotor_number]
        # Not spinning
        else:
            velocity = 0.0

        self._propeller_velocities[dof_idx] = velocity

    def _write_propeller_velocities(self):
        """Set the propellers' joint velocity targets chosen this step, for their joints' velocity drives to follow.

        Targets, not Articulation.set_dof_velocities: that writes every joint's velocity back (and sets every
        joint's velocity target to it), which on a vehicle with other joints, such as a flexible frame's springs,
        overwrites their state each step and leaves the links' velocities inconsistent with their poses. A rotor
        joint needs a velocity drive (damping) for its propeller to spin.
        """
        if not self._propeller_velocities or self._articulation is None \
                or not self._articulation.is_physics_tensor_entity_valid():
            return
        dofs = list(self._propeller_velocities)
        velocities = np.array([[self._propeller_velocities[i] for i in dofs]], dtype=np.float32)
        self._articulation.set_dof_velocity_targets(velocities, dof_indices=dofs)
        self._propeller_velocities = {}

    def force_and_torques_to_velocities(self, force: float, torque: np.ndarray):
        """
        Auxiliar method used to get the target angular velocities for each rotor, given the total desired thrust [N] and
        torque [Nm] to be applied in the multirotor's body frame.

        Note: This method assumes a quadratic thrust curve. This method will be improved in a future update,
        and a general thrust allocation scheme will be adopted. For now, it is made to work with multirotors directly.

        Args:
            force (np.ndarray): A vector of the force to be applied in the body frame of the vehicle [N]
            torque (np.ndarray): A vector of the torque to be applied in the body frame of the vehicle [Nm]

        Returns:
            list: A list of angular velocities [rad/s] to apply in reach rotor to accomplish suchs forces and torques
        """
        stage = omni.usd.get_context().get_stage()
        xform_cache = UsdGeom.XformCache()

        body_prim = stage.GetPrimAtPath(self._stage_prefix + "/body")
        body_world = xform_cache.GetLocalToWorldTransform(body_prim)
        world_to_body = body_world.GetInverse()

        # Get relative positions of rotor prims in the body frame
        relative_positions = []
        for i in range(self._thrusters._num_rotors):
            rotor_prim = stage.GetPrimAtPath(self._stage_prefix + "/rotor" + str(i))
            rotor_world = xform_cache.GetLocalToWorldTransform(rotor_prim)
            rotor_in_body = rotor_world * world_to_body
            translation = rotor_in_body.ExtractTranslation()
            relative_positions.append([translation[0], translation[1], translation[2]])

        # Define the allocation matrix
        aloc_matrix = np.zeros((4, self._thrusters._num_rotors))

        # Define the first line of the matrix (T [N])
        aloc_matrix[0, :] = np.array(self._thrusters._rotor_constant)

        # Define the second and third lines of the matrix (\tau_x [Nm] and \tau_y [Nm])
        aloc_matrix[1, :] = np.array([relative_positions[i][1] * self._thrusters._rotor_constant[i] for i in range(self._thrusters._num_rotors)])
        aloc_matrix[2, :] = np.array([-relative_positions[i][0] * self._thrusters._rotor_constant[i] for i in range(self._thrusters._num_rotors)])

        # Define the forth line of the matrix (\tau_z [Nm])
        aloc_matrix[3, :] = np.array([self._thrusters._rolling_moment_coefficient[i] * self._thrusters._rot_dir[i] for i in range(self._thrusters._num_rotors)])

        # Compute the inverse allocation matrix
        aloc_inv = np.linalg.pinv(aloc_matrix)

        # Compute the target angular velocities (squared)
        squared_ang_vel = aloc_inv @ np.array([force, torque[0], torque[1], torque[2]])

        # Making sure that there is no negative value on the target squared angular velocities
        squared_ang_vel[squared_ang_vel < 0] = 0.0

        # ------------------------------------------------------------------------------------------------
        # Saturate the inputs while preserving their relation to each other, by performing a normalization
        # ------------------------------------------------------------------------------------------------
        max_thrust_vel_squared = np.power(self._thrusters.max_rotor_velocity[0], 2)
        max_val = np.max(squared_ang_vel)

        if max_val >= max_thrust_vel_squared:
            normalize = np.maximum(max_val / max_thrust_vel_squared, 1.0)
            squared_ang_vel = squared_ang_vel / normalize

        # Compute the angular velocities for each rotor in [rad/s]
        ang_vel = np.sqrt(squared_ang_vel)

        return ang_vel
