"""
| File: quadratic_thrust_curve.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| Descriptio: File that implements a quadratic thrust curve for rotors
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
"""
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
            >>> }

            With time constants above 0, each rotor's velocity follows its reference through a first-order
            lag (time_constant_up when speeding up, time_constant_down when slowing down) instead of at once.
            With a rotor inertia above 0 (the moment of inertia of the rotor's spinning parts about its axis),
            the reaction torque of each rotor's change of velocity is added to the rolling moment.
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

        # The actual speed references to apply to the vehicle rotor joints
        self._input_reference = [0.0 for i in range(self._num_rotors)]

        # The actual velocity that each rotor is spinning at
        self._velocity = [0.0 for i in range(self._num_rotors)]

        # The actual force that each rotor is generating
        self._force = [0.0 for i in range(self._num_rotors)]

        # The actual rolling moment that is generated on the body frame of the vehicle
        self._rolling_moment = 0.0

    def set_input_reference(self, input_reference):
        """
        Receives as input a list of target angular velocities of each rotor in rad/s
        """

        # The target angular velocity of the rotor
        self._input_reference = input_reference

    def update(self, state: State, dt: float):
        """
        Note: the state and dt variables are not used in this implementation, but left
        to add support to other rotor models where the total thrust is dependent on
        states such as vehicle linear velocity

        Args:
            state (State): The current state of the vehicle.
            dt (float): The time elapsed between the previous and current function calls (s).
        """

        rolling_moment = 0.0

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

            # Set the force using a quadratic thrust curve
            self._force[i] = self._rotor_constant[i] * np.power(self._velocity[i], 2)

            # Compute the rolling moment coefficient
            rolling_moment += self._rolling_moment_coefficient[i] * np.power(self._velocity[i], 2.0) * self._rot_dir[i]

            # Add the reaction torque of the rotor's change of velocity, which turns the body the same way as the
            # rotor's drag torque when the rotor speeds up
            if self._rotor_inertia[i] > 0.0 and dt > 0.0:
                rolling_moment += self._rotor_inertia[i] * change / dt * self._rot_dir[i]

        # Update the rolling moment variable
        self._rolling_moment = rolling_moment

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
    def rolling_moment(self):
        """The total rolling moment being generated on the body frame of the vehicle by the rotating propellers

        Returns:
            float: The total rolling moment to apply to the vehicle body frame (Torque about the Z-axis) in Nm
        """
        return self._rolling_moment

    @property
    def rot_dir(self):
        """The direction of rotation of each rotor of the vehicle

        Returns:
            list(int): A list with the rotation direction of each rotor (-1 is counter-clockwise and 1 for clockwise)
        """
        return self._rot_dir
