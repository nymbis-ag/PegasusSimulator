"""
| File: gps.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: Simulates a gps. Based on the implementation provided in PX4 stil_gazebo (https://github.com/PX4/PX4-SITL_gazebo) by Amy Wagoner and Nuno Marques
"""
__all__ = ["GPS"]

from collections import deque

import numpy as np
from pegasus.simulator.logic.sensors import Sensor
from pegasus.simulator.logic.sensors.geo_mag_utils import reprojection

class GPS(Sensor):
    """The class that implements a GPS sensor. This class inherits the base class Sensor.
    """

    def __init__(self, config={}):
        """Initialize the GPS class.

        Args:
            config (dict): A Dictionary that contains all the parameters for configuring the GPS - it can be empty or only have some of the parameters used by the GPS.
        
        Examples:
            The dictionary default parameters are

            >>> {"fix_type": 3,
            >>>  "eph": 1.0,                       # (m), horizontal accuracy reported
            >>>  "epv": 1.0,                       # (m), vertical accuracy reported
            >>>  "sattelites_visible": 10,
            >>>  "gps_xy_bias_stddev": 0.0,         # (m), north and east each
            >>>  "gps_z_bias_stddev": 0.0,          # (m)
            >>>  "gps_xy_bias_correlation_time": 60.0,  # s
            >>>  "gps_z_bias_correlation_time": 60.0,   # s
            >>>  "gps_xy_noise_density": 2.0e-4,    # (m) / sqrt(hz)
            >>>  "gps_z_noise_density": 4.0e-4,     # (m) / sqrt(hz)
            >>>  "gps_vxy_noise_density": 0.2,      # (m/s) / sqrt(hz)
            >>>  "gps_vz_noise_density": 0.4,       # (m/s) / sqrt(hz)
            >>>  "update_rate": 1.0,                # Hz
            >>>  "delay": 0.0                       # (s)
            >>> }

            The position wanders by a bias on each axis: a first-order Gauss-Markov process (a random walk that drifts
            back towards 0) with a standard deviation and a correlation time, starting at 0. A standard deviation of 0
            (the default) gives none. Over a time t the bias changes by about stddev * sqrt(2 * (1 - exp(-t / tau))).

            A real receiver's readings arrive late: each reading is handed on "delay" seconds of simulated time after
            it was measured, in order. PX4 stamps a GPS reading when it arrives, so it sees it that late, as on the
            aircraft (where SENS_GPS0_DELAY tells its estimator how late).
        """

        # Initialize the Super class "object" attributes
        super().__init__(sensor_type="GPS", update_rate=config.get("update_rate", 250.0))

        # Define the GPS simulated/fixed values
        self._fix_type = config.get("fix_type", 3)
        self._eph = config.get("eph", 1.0)
        self._epv = config.get("epv", 1.0)
        self._sattelites_visible = config.get("sattelites_visible", 10)

        # Parameters for the GPS bias: its standard deviation and correlation time on each axis (ENU)
        xy_stddev = config.get("gps_xy_bias_stddev", 0.0)  # (m)
        z_stddev = config.get("gps_z_bias_stddev", 0.0)  # (m)
        self._gps_bias_stddev = np.array([xy_stddev, xy_stddev, z_stddev])
        xy_tau = config.get("gps_xy_bias_correlation_time", 60.0)  # (s)
        z_tau = config.get("gps_z_bias_correlation_time", 60.0)  # (s)
        self._gps_bias_correlation_time = np.array([xy_tau, xy_tau, z_tau])
        if np.any(self._gps_bias_correlation_time <= 0.0):
            raise ValueError("GPS bias correlation times must be above 0")

        # Parameters for the position noise
        self._noise_gps_pos = np.array([0.0, 0.0, 0.0])
        self._gps_xy_noise_density = config.get("gps_xy_noise_density", 2.0e-4)  # (m) / sqrt(hz)
        self._gps_z_noise_density = config.get("gps_z_noise_density", 4.0e-4)  # (m) / sqrt(hz)

        # Parameters for the velocity noise
        self._noise_gps_vel = np.array([0.0, 0.0, 0.0])
        self._gps_vxy_noise_density = config.get("gps_vxy_noise_density", 0.2)  # (m/s) / sqrt(hz)
        self._gps_vz_noise_density = config.get("gps_vz_noise_density", 0.4)  # (m/s) / sqrt(hz)

        # The GPS bias now
        self._gps_bias = np.array([0.0, 0.0, 0.0])
        # An error set from outside (set_error), added in place of the bias; None for none
        self._error = None

        # Readings waiting out the delay: (time measured, reading), oldest first, on a clock of the time passed
        self._delay = config.get("delay", 0.0)  # (s)
        if self._delay < 0.0:
            raise ValueError("GPS delay must be 0 or more")
        self._held = deque()
        self._clock = 0.0

        # Save the current state measured by the GPS (and initialize at the origin)
        self._state = {
            "latitude": np.radians(self._origin_lat),
            "longitude": np.radians(self._origin_lon),
            "altitude": self._origin_alt,
            "eph": 1.0,
            "epv": 1.0,
            "speed": 0.0,
            "velocity_north": 0.0,
            "velocity_east": 0.0,
            "velocity_down": 0.0,
            # Constant values
            "fix_type": self._fix_type,
            "eph": self._eph,
            "epv": self._epv,
            "cog": 0.0,
            "sattelites_visible": self._sattelites_visible,
            "latitude_gt": np.radians(self._origin_lat),
            "longitude_gt": np.radians(self._origin_lon),
            "altitude_gt": self._origin_alt,
        }

    def set_error(self, east=None, north=0.0, up=0.0):
        """Add an error given from outside (m, east, north and up), e.g. a real flight's own GPS error to replay it,
        in place of the random bias, from the next update on; set_error() (east None) goes back to the bias.
        """
        self._error = None if east is None else np.array([east, north, up], dtype=float)

    @property
    def state(self):
        """
        (dict) The 'state' of the sensor, i.e. the data produced by the sensor at any given point in time
        """
        return self._state

    def update(self, state: np.ndarray, dt: float):
        """Measure at the GPS's rate, and return the reading now due after the delay (the latest, if several are),
        or None.

        Args:
            state (State): The current state of the vehicle.
            dt (float): The time elapsed between the previous and current function calls (s).
        """
        reading = self._measure(state, dt)
        if self._delay <= 0.0:
            return reading
        self._clock += dt
        if reading is not None:
            self._held.append((self._clock, reading))
        due = None
        while self._held and self._held[0][0] + self._delay <= self._clock + 1e-9:
            due = self._held.popleft()[1]
        return due

    @Sensor.update_at_rate
    def _measure(self, state: np.ndarray, dt: float):
        """Method that implements the logic of a gps. In this method we start by generating the GPS bias terms which are then
        added to the real position of the vehicle, expressed in ENU inertial frame. This position affected by noise
        is reprojected in order to obtain the corresponding latitude and longitude. Additionally, to the linear velocity, noise
        is added.

        Args:
            state (State): The current state of the vehicle.
            dt (float): The time elapsed between the previous and current function calls (s).

        Returns:
            (dict) A dictionary containing the current state of the sensor (the data produced by the sensor)
        """

        # Update noise parameters
        self._noise_gps_pos[0] = self._gps_xy_noise_density * np.sqrt(dt) * np.random.randn()
        self._noise_gps_pos[1] = self._gps_xy_noise_density * np.sqrt(dt) * np.random.randn()
        self._noise_gps_pos[2] = self._gps_z_noise_density * np.sqrt(dt) * np.random.randn()

        self._noise_gps_vel[0] = self._gps_vxy_noise_density * np.sqrt(dt) * np.random.randn()
        self._noise_gps_vel[1] = self._gps_vxy_noise_density * np.sqrt(dt) * np.random.randn()
        self._noise_gps_vel[2] = self._gps_vz_noise_density * np.sqrt(dt) * np.random.randn()

        # Advance the GPS bias by dt: it decays towards 0 and gains a random step that keeps its standard deviation
        phi = np.exp(-dt / self._gps_bias_correlation_time)
        self._gps_bias = phi * self._gps_bias + self._gps_bias_stddev * np.sqrt(1.0 - phi * phi) * np.random.randn(3)

        # reproject position with noise into geographic coordinates
        bias = self._gps_bias if self._error is None else self._error
        pos_with_noise: np.ndarray = state.position + self._noise_gps_pos + bias
        latitude, longitude = reprojection(pos_with_noise, np.radians(self._origin_lat), np.radians(self._origin_lon))

        # Compute the values of the latitude and longitude without noise (for groundtruth measurements)
        latitude_gt, longitude_gt = reprojection(
            state.position, np.radians(self._origin_lat), np.radians(self._origin_lon)
        )

        # Add noise to the velocity expressed in the world frame
        velocity: np.ndarray = state.linear_velocity  # + self._noise_gps_vel

        # Compute the xy speed
        speed: float = np.linalg.norm(velocity[:2])

        # Course over ground (NOT heading, but direction of movement),
        # 0.0..359.99 degrees. If unknown, set to: 65535 [cdeg] (type:uint16_t)
        ve = velocity[0]
        vn = velocity[1]
        cog = np.degrees(np.arctan2(ve, vn))

        if cog < 0.0:
            cog = cog + 360.0

        cog = cog * 100

        # Add the values to the dictionary and return it
        self._state = {
            "latitude": np.degrees(latitude),
            "longitude": np.degrees(longitude),
            "altitude": state.position[2] + self._origin_alt - self._noise_gps_pos[2] + bias[2],
            "eph": 1.0,
            "epv": 1.0,
            "speed": speed,
            # Conversion from ENU (standard of Isaac Sim to NED - used in GPS sensors)
            "velocity_north": velocity[1],
            "velocity_east": velocity[0],
            "velocity_down": -velocity[2],
            # Constant values
            "fix_type": self._fix_type,
            "eph": self._eph,
            "epv": self._epv,
            "cog": 0.0,  # cog,
            "sattelites_visible": self._sattelites_visible,
            "latitude_gt": latitude_gt,
            "longitude_gt": longitude_gt,
            "altitude_gt": state.position[2] + self._origin_alt,
        }

        return self._state
