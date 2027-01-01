"""
| File: quadratic_thrust_curve.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| Descriptio: File that implements a quadratic thrust curve for rotors
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
"""
import math

import numpy as np
from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.thrusters.thrust_curve import ThrustCurve

class QuadraticThrustCurve(ThrustCurve):
    """Class that implements the dynamics of rotors that can be described by a quadratic thrust curve
    """
    def __init__(self, config={}):
        """_summary_

        Args:
            config (dict): A Dictionary that contains all the parameters for configuring the QuadraticThrustCurve - it can be empty or only have some of the parameters used by the QuadraticThrustCurve.
        
        Examples:
            The dictionary default parameters are

            >>> {"num_rotors": 4,
            >>>  "rotor_constant": [5.84e-6, 5.84e-6, 5.84e-6, 5.84e-6],
            >>>  "rolling_moment_coefficient": [1e-6, 1e-6, 1e-6, 1e-6],
            >>>  "rot_dir": [-1, -1, 1, 1],
            >>>  "min_rotor_velocity": [0, 0, 0, 0],                      # rad/s
            >>>  "max_rotor_velocity": [1100, 1100, 1100, 1100],          # rad/s
            >>>  "time_constant_up": 0.0,                                 # s
            >>>  "time_constant_down": 0.0,                               # s
            >>>  "rotor_inertia": [0.0, 0.0, 0.0, 0.0],                   # kg m^2
            >>>  "inflow_coefficient": [0.0, 0.0, 0.0, 0.0],              # N/((rad/s) (m/s))
            >>>  "rotor_radius": [0.1, 0.1, 0.1, 0.1],                    # m
            >>>  "rotor_positions": None,                                 # m, FLU body frame
            >>>  "air_density": 1.225,                                    # kg/m^3
            >>>  "wake_moment_coefficient": [0.0, 0.0, 0.0, 0.0],         # m
            >>> }

            With time constants above 0, each rotor's velocity follows its reference through a first-order
            lag (time_constant_up when speeding up, time_constant_down when slowing down) instead of at once.
            With a rotor inertia above 0 (the moment of inertia of the rotor's spinning parts about its axis),
            the reaction torque of each rotor's change of velocity is added to the rolling moment.

            With an inflow coefficient K_V above 0, each rotor's thrust also depends on the air flowing through
            it (momentum theory): T = rotor_constant w^2 - K_V w (V_ax + v_i - v_h), where V_ax is the air's
            velocity relative to the rotor along the body's z axis (positive as in a climb), V_h its speed across
            it, v_h = sqrt(rotor_constant w^2 / (2 air_density pi rotor_radius^2)) the induced velocity in hover at
            this speed, and v_i the induced velocity, solving v_i sqrt(V_h^2 + (V_ax + v_i)^2) = v_h^2. In hover in
            still air it is the quadratic thrust; with air across the rotor or coming up through it, more; climbing,
            less. The rolling moment scales with the thrust. The rotor's velocity is the body's plus the turning
            body's at rotor_positions (each rotor's position from the body frame's origin, FLU; None: the
            body's), less the wind (set_wind).

            With a wake moment coefficient K_W above 0, each rotor also tilts the body away from the air crossing
            it: a moment K_W T sin(chi) about the body's centre of mass, in the body's xy plane at right angles to
            the air across the rotor, turning the body's z axis away from where that air comes from (forward
            flight: nose up). T is the rotor's thrust and chi the skew of its wake, with sin(chi) = V_h /
            sqrt(V_h^2 + v_h^2) (V_h and v_h as above, v_h at the thrust T). It is what a real multirotor's
            rotor wakes do to it at speed (the downwind rotors in the upwind ones' wakes, and the uneven inflow
            across each rotor), measured as a whole; it levels off once the air across the rotors passes their
            induced velocity. The total is wake_moment.
        """

        # Get the total number of rotors to simulate
        self._num_rotors = config.get("num_rotors", 4)

        # The rotor constant used for computing the total thrust produced by the rotor: T = rotor_constant * omega^2
        self._rotor_constant = config.get("rotor_constant", [8.54858e-6, 8.54858e-6, 8.54858e-6, 8.54858e-6])
        assert len(self._rotor_constant) == self._num_rotors

        # The rotor constant used for computing the total torque generated about the vehicle Z-axis
        self._rolling_moment_coefficient = config.get("rolling_moment_coefficient", [1e-6, 1e-6, 1e-6, 1e-6])
        assert len(self._rolling_moment_coefficient) == self._num_rotors

        # Save the rotor direction of rotation
        self._rot_dir = config.get("rot_dir", [-1, -1, 1, 1])
        assert len(self._rot_dir) == self._num_rotors

        # Values for the minimum and maximum rotor velocity in rad/s
        self.min_rotor_velocity = config.get("min_rotor_velocity", [0, 0, 0, 0])
        assert len(self.min_rotor_velocity) == self._num_rotors

        self.max_rotor_velocity = config.get("max_rotor_velocity", [1100, 1100, 1100, 1100])
        assert len(self.max_rotor_velocity) == self._num_rotors

        # Time constants of the first-order lag of the rotor velocity, when speeding up and slowing down (in s).
        # 0 means the rotor velocity follows the reference at once
        self._time_constant_up = config.get("time_constant_up", 0.0)
        self._time_constant_down = config.get("time_constant_down", 0.0)

        # Moment of inertia of each rotor's spinning parts about its axis (in kg m^2)
        self._rotor_inertia = config.get("rotor_inertia", [0.0 for i in range(self._num_rotors)])
        assert len(self._rotor_inertia) == self._num_rotors

        # The inflow model (0: thrust from the rotor velocity alone)
        self._inflow_coefficient = config.get("inflow_coefficient", [0.0 for i in range(self._num_rotors)])
        assert len(self._inflow_coefficient) == self._num_rotors
        self._rotor_radius = config.get("rotor_radius", [0.1 for i in range(self._num_rotors)])
        assert len(self._rotor_radius) == self._num_rotors
        self._rotor_positions = config.get("rotor_positions", None)
        assert self._rotor_positions is None or len(self._rotor_positions) == self._num_rotors
        self._air_density = config.get("air_density", 1.225)

        # The rotor wake moment (0: none)
        self._wake_moment_coefficient = config.get("wake_moment_coefficient", [0.0 for i in range(self._num_rotors)])
        assert len(self._wake_moment_coefficient) == self._num_rotors
        self._wake_moment = np.zeros(3)

        # The velocity of the air (wind), in the ENU inertial frame
        self._wind = np.array([0.0, 0.0, 0.0])

        # The actual speed references to apply to the vehicle rotor joints
        self._input_reference = [0.0 for i in range(self._num_rotors)]

        # The actual velocity that each rotor is spinning at
        self._velocity = [0.0 for i in range(self._num_rotors)]

        # The actual force that each rotor is generating
        self._force = [0.0 for i in range(self._num_rotors)]

        # The actual rolling moment that is generated on the body frame of the vehicle
        self._rolling_moment = 0.0
        self._rolling_moments = [0.0 for i in range(self._num_rotors)]
        self._wake_moments = [np.zeros(3) for i in range(self._num_rotors)]

        # Each rotor's advance ratio: the air's speed across its disc over its tip speed
        self._advance_ratio = [0.0 for i in range(self._num_rotors)]

    def set_input_reference(self, input_reference):
        """
        Receives as input a list of target angular velocities of each rotor in rad/s
        """

        # The target angular velocity of the rotor
        self._input_reference = input_reference

    def set_wind(self, east=0.0, north=0.0, up=0.0):
        """Set the velocity of the air (m/s, east, north and up, the way it blows), which the inflow model (an
        inflow coefficient above 0) uses from the next update on. 0 (the default) for still air.
        """
        self._wind = np.array([east, north, up], dtype=float)

    def _air_through(self, state: State, i: int):
        """The air's velocity relative to rotor i along the body's z axis (positive as in a climb) and across
        it, in m/s."""
        v = self._rotor_air_velocity(state, i)
        return float(v[2]), math.hypot(v[0], v[1])

    def set_rotor_velocities(self, velocities):
        """Set each rotor's own velocity over the ground, in the body frame (FLU), m/s: one [vx, vy, vz] per rotor,
        e.g. of its link on a flexible frame, whose arms move against the body. None (the default) works them out from
        the body's velocity and turning, and the rotors' positions, as on a rigid frame.

        Args:
            velocities (list | None): one 3-vector per rotor, or None
        """
        self._rotor_body_velocities = None if velocities is None else [np.asarray(v, dtype=float) for v in velocities]

    def _rotor_air_velocity(self, state: State, i: int):
        """Rotor i's velocity through the air, in the body frame (FLU), m/s."""
        if getattr(self, "_rotor_body_velocities", None) is not None:
            v = self._rotor_body_velocities[i]
        else:
            v = np.asarray(state.linear_body_velocity, dtype=float)
            if self._rotor_positions is not None:
                v = v + np.cross(np.asarray(state.angular_velocity, dtype=float), np.asarray(self._rotor_positions[i], dtype=float))
        if np.any(self._wind):
            # The wind (ENU) into the body frame (FLU): R^T w, R from the attitude [qx, qy, qz, qw]
            x, y, z, w = state.attitude
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            v = v - R.T @ self._wind
        return v

    @staticmethod
    def induced_velocity(hover_induced: float, across: float, along: float) -> float:
        """Momentum theory's induced velocity v_i (m/s), solving v_i sqrt(across^2 + (along + v_i)^2) =
        hover_induced^2, by bisection (it has one root in forward flight and climbs; in a steep descent, the
        first found)."""
        target = hover_induced * hover_induced
        lo, hi = 0.0, hover_induced + abs(along) + 1.0
        while hi * math.hypot(across, along + hi) < target:
            hi *= 2.0
        for _ in range(50):
            mid = (lo + hi) / 2.0
            if mid * math.hypot(across, along + mid) > target:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2.0

    def update(self, state: State, dt: float):
        """
        Note: the state is used only by the inflow model (an inflow coefficient above 0).

        Args:
            state (State): The current state of the vehicle.
            dt (float): The time elapsed between the previous and current function calls (s).
        """

        rolling_moment = 0.0
        rolling_moments = [0.0 for i in range(self._num_rotors)]
        wake_moment = np.zeros(3)
        wake_moments = [np.zeros(3) for i in range(self._num_rotors)]

        # Compute the actual force to apply to the rotors and the rolling moment contribution
        for i in range(self._num_rotors):

            # The velocity the rotor is commanded to spin at, clipped to its limits
            reference = np.maximum(
                self.min_rotor_velocity[i], np.minimum(self._input_reference[i], self.max_rotor_velocity[i])
            )

            # Set the actual velocity that each rotor is spinning at, following the reference through a
            # first-order lag (instantaneous when the time constant is 0)
            time_constant = self._time_constant_up if reference > self._velocity[i] else self._time_constant_down
            if time_constant > 0.0:
                change = (reference - self._velocity[i]) * (1.0 - np.exp(-dt / time_constant))
            else:
                change = reference - self._velocity[i]
            self._velocity[i] += change

            # The rotor's advance ratio (for others, e.g. the IMU's rotor vibration)
            if self._velocity[i] > 0.0 and state is not None:
                v = self._rotor_air_velocity(state, i)
                self._advance_ratio[i] = math.hypot(v[0], v[1]) / (self._velocity[i] * self._rotor_radius[i])
            else:
                self._advance_ratio[i] = 0.0

            # Set the force using a quadratic thrust curve
            quadratic = self._rotor_constant[i] * np.power(self._velocity[i], 2)
            self._force[i] = quadratic

            # The inflow model: more thrust with air across the rotor or up through it, less climbing
            if self._inflow_coefficient[i] > 0.0 and quadratic > 0.0:
                along, across = self._air_through(state, i)
                area = math.pi * self._rotor_radius[i] ** 2
                hover_induced = math.sqrt(quadratic / (2.0 * self._air_density * area))
                induced = self.induced_velocity(hover_induced, across, along)
                self._force[i] = max(0.0, quadratic - self._inflow_coefficient[i] * self._velocity[i] * (along + induced - hover_induced))

            # The rotor wake moment: tilting the body away from the air across the rotor, levelling off with the
            # wake's skew
            if self._wake_moment_coefficient[i] > 0.0 and self._force[i] > 0.0:
                v = self._rotor_air_velocity(state, i)
                across = math.hypot(v[0], v[1])
                if across > 0.0:
                    area = math.pi * self._rotor_radius[i] ** 2
                    hover_induced = math.sqrt(self._force[i] / (2.0 * self._air_density * area))
                    # (v x z) / |v across|: forward (+x) gives -y, nose up
                    size = self._wake_moment_coefficient[i] * self._force[i] / math.hypot(across, hover_induced)
                    wake_moments[i] = size * np.array([v[1], -v[0], 0.0])
                    wake_moment += wake_moments[i]

            # Compute the rolling moment coefficient, scaled with the thrust
            scale = self._force[i] / quadratic if quadratic > 0.0 else 1.0
            moment = self._rolling_moment_coefficient[i] * np.power(self._velocity[i], 2.0) * self._rot_dir[i] * scale

            # Add the reaction torque of the rotor's change of velocity, which turns the body the same way as the
            # rotor's drag torque when the rotor speeds up
            if self._rotor_inertia[i] > 0.0 and dt > 0.0:
                moment += self._rotor_inertia[i] * change / dt * self._rot_dir[i]
            rolling_moments[i] = moment
            rolling_moment += moment

        # Update the rolling moment variable
        self._rolling_moment = rolling_moment
        self._rolling_moments = rolling_moments
        self._wake_moment = wake_moment
        self._wake_moments = wake_moments

        # Return the forces and velocities on each rotor and total torque applied on the body frame
        return self._force, self._velocity, self._rolling_moment

    @property
    def force(self):
        """The force to apply to each rotor of the vehicle at any given time instant

        Returns:
            list: A list of forces (in Newton N) to apply to each rotor of the vehicle (on its Z-axis) at any given time instant
        """
        return self._force

    @property
    def velocity(self):
        """The velocity at which each rotor of the vehicle should be rotating at any given time instant

        Returns:
            list: A list of angular velocities (in rad/s) of each rotor (about its Z-axis) at any given time instant
        """
        return self._velocity

    @property
    def advance_ratio(self):
        """Each rotor's advance ratio: the speed of the air across its disc (its velocity less the wind, at right
        angles to the body's z axis) over its tip speed (rotor velocity times rotor_radius). 0 while it is still.

        Returns:
            list: one value per rotor
        """
        return self._advance_ratio

    @property
    def rolling_moments(self):
        """Each rotor's share of the rolling moment (its drag torque and the reaction to its change of speed), about
        the body's Z-axis, in Nm; they add up to rolling_moment.

        Returns:
            list: one value per rotor
        """
        return self._rolling_moments

    @property
    def rolling_moment(self):
        """The total rolling moment being generated on the body frame of the vehicle by the rotating propellers

        Returns:
            float: The total rolling moment to apply to the vehicle body frame (Torque about the Z-axis) in Nm
        """
        return self._rolling_moment

    @property
    def wake_moments(self):
        """Each rotor's share of the wake moment, in Nm in the body frame; they add up to wake_moment. It acts where
        its rotor is held: on the body, or on an arm of a flexible frame.

        Returns:
            list: one 3-vector per rotor
        """
        return self._wake_moments

    @property
    def wake_moment(self):
        """The moment of the rotors' wakes on the body (the wake moment coefficient's), [Mx, My, Mz] in N m,
        FLU body frame."""
        return self._wake_moment

    @property
    def rot_dir(self):
        """The direction of rotation of each rotor of the vehicle

        Returns:
            list(int): A list with the rotation direction of each rotor (-1 is counter-clockwise and 1 for clockwise)
        """
        return self._rot_dir
