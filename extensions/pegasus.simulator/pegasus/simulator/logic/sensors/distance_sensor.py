"""
| File: distance_sensor.py
| License: BSD-3-Clause.
| Description: Simulates a distance sensor (a range finder, such as a laser or a radar altimeter) from one ray of
| an IsaacRaycastSensor prim on the vehicle.
"""
__all__ = ["DistanceSensor"]

import numpy as np

import omni.usd
from pxr import UsdGeom

from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.sensors import Sensor


class DistanceSensor(Sensor):
    """The class that implements a distance sensor. It reads one ray of an IsaacRaycastSensor prim that is part of
    the vehicle, which casts it and sets its direction, and turns its depth into a reading with the range limits,
    noise and field of view of a real distance sensor.
    """

    def __init__(self, config={}):
        """Initialize the DistanceSensor class

        Args:
            config (dict): A Dictionary that contains all the parameters for configuring the DistanceSensor - it must
            have the prim_path, and can have any of the other parameters.

        Examples:
            The dictionary default parameters are

            >>> {"prim_path": "body/range_finder",      # IsaacRaycastSensor prim, relative to the vehicle's stage prefix
            >>>  "ray_index": 0,                        # which of the prim's rays to read
            >>>  "update_rate": 100.0,                  # Hz
            >>>  "min_distance": 0.2,                   # m
            >>>  "max_distance": 50.0,                  # m
            >>>  "noise_stddev": 0.0,                   # m, Gaussian noise added to each reading
            >>>  "below_min_reading": None,             # m, reported below min_distance (None: no valid reading)
            >>>  "horizontal_fov": 0.0,                 # deg
            >>>  "vertical_fov": 0.0,                   # deg
            >>>  "sensor_id": 0,
            >>>  "type": "laser",                       # laser, radar, ultrasound or infrared
            >>>  "orientation": "downward"}             # downward, upward, forward, backward, left or right
        """

        # Initialize the Super class "object" attributes
        super().__init__(sensor_type="DistanceSensor", update_rate=config.get("update_rate", 100.0))

        # The IsaacRaycastSensor prim, relative to the vehicle, and which of its rays to read
        self._prim_path = config["prim_path"]
        self._ray_index = config.get("ray_index", 0)

        # The range of the sensor (in m)
        self._min_distance = config.get("min_distance", 0.2)
        self._max_distance = config.get("max_distance", 50.0)

        # The standard deviation of the noise added to each reading (in m)
        self._noise_stddev = config.get("noise_stddev", 0.0)

        # What some sensors report closer than their minimum range (in m), instead of no valid reading
        self._below_min_reading = config.get("below_min_reading", None)

        # The beam of the sensor (in rad)
        self._horizontal_fov = np.radians(config.get("horizontal_fov", 0.0))
        self._vertical_fov = np.radians(config.get("vertical_fov", 0.0))

        # What the sensor is and how it is mounted, for the backends
        self._sensor_id = config.get("sensor_id", 0)
        self._type = config.get("type", "laser")
        self._orientation = config.get("orientation", "downward")

        # The raycast sensor (created when the simulation starts) and the time of its last reading
        self._raycast = None
        self._last_reading_time = None
        self._meters_per_unit = 1.0

        # Save the current state measured by the distance sensor
        self._state = {}

    def initialize(self, vehicle, origin_lat, origin_lon, origin_alt):
        """Method that initializes the sensor, finding its IsaacRaycastSensor prim on the vehicle.

        Args:
            vehicle (Vehicle): A reference to the vehicle that this sensor is associated with
            origin_lat (float): The latitude of the origin of the world in degrees.
            origin_lon (float): The longitude of the origin of the world in degrees.
            origin_alt (float): The altitude of the origin of the world relative to sea water level.
        """
        super().initialize(vehicle, origin_lat, origin_lon, origin_alt)

        stage = omni.usd.get_context().get_stage()
        self._prim_path = vehicle.prim_path + "/" + self._prim_path.lstrip("/")
        if not stage.GetPrimAtPath(self._prim_path).IsValid():
            raise RuntimeError(f"DistanceSensor: no prim at {self._prim_path}")
        self._meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)

    def start(self):
        """Method that creates the raycast sensor when the simulation starts."""
        # Imported here, as Isaac Sim's physics sensors extension may not be loaded when Pegasus is
        from isaacsim.sensors.experimental.physics import RaycastSensor

        self._first_update = True
        self._total_time = 0.0
        self._last_reading_time = None
        self._state = {}
        self._raycast = RaycastSensor(self._prim_path)

    def stop(self):
        """Method that releases the raycast sensor when the simulation stops."""
        self._raycast = None
        self._last_reading_time = None
        self._state = {}

    @property
    def state(self):
        """
        (dict) The 'state' of the sensor, i.e. the data produced by the sensor at any given point in time
        """
        return self._state

    @Sensor.update_at_rate
    def update(self, state: State, dt: float):
        """Method that reads the raycast sensor's ray and turns its depth into a distance reading.

        Args:
            state (State): The current state of the vehicle (unused, the raycast measures the scene).
            dt (float): The time elapsed between the previous and current function calls (s).

        Returns:
            (dict) A dictionary containing the current state of the sensor (the data produced by the sensor), or None
            when the raycast has no new reading
        """
        if self._raycast is None:
            return None

        # Only use readings the raycast has made since the last one
        reading = self._raycast.get_sensor_reading()
        if not reading.is_valid or len(reading.depths) <= self._ray_index or reading.time == self._last_reading_time:
            return None
        self._last_reading_time = reading.time

        # The distance along the ray, with the sensor's noise
        distance = float(reading.depths[self._ray_index]) * self._meters_per_unit
        if np.isfinite(distance) and self._noise_stddev > 0.0:
            distance += np.random.normal(0.0, self._noise_stddev)

        # Closer than the minimum range, some sensors report a fixed distance
        if self._below_min_reading is not None and np.isfinite(distance) and distance < self._min_distance:
            distance = self._below_min_reading

        valid = bool(np.isfinite(distance) and self._min_distance <= distance < self._max_distance)

        # Add the values to the dictionary and return it
        self._state = {
            "sensor_id": self._sensor_id,
            "type": self._type,
            "orientation": self._orientation,
            "min_distance": self._min_distance,
            "max_distance": self._max_distance,
            "current_distance": distance if valid else self._max_distance + 0.01,
            "valid": valid,
            "noise_stddev": self._noise_stddev,
            "horizontal_fov": self._horizontal_fov,
            "vertical_fov": self._vertical_fov,
        }

        return self._state
