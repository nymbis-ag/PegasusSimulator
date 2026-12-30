"""
| File: pegasus_interface.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: Definition of the PegasusInterface class (a singleton) that is used to manage the Pegasus framework.
"""

__all__ = ["PegasusInterface"]

import gc
import yaml
import asyncio
import os
import importlib.util
import numpy as np
from scipy.spatial.transform import Rotation
# Importing Lock in order to have a multithread safe Pegasus singleton that manages the entire Pegasus extension
from threading import Lock

# NVidia API imports
import carb
import omni.kit.app
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.storage.native as nucleus

# Pegasus Simulator internal API
from pegasus.simulator.params import DEFAULT_WORLD_SETTINGS, SIMULATION_ENVIRONMENTS, CONFIG_FILE
from pegasus.simulator.logic.vehicle_manager import VehicleManager


class PegasusInterface:
    """
    PegasusInterface is a singleton class (there is only one object instance at any given time) that will be used
    to
    """

    # The object instance of the Vehicle Manager
    _instance = None
    _is_initialized = False

    # Lock for safe multi-threading
    _lock: Lock = Lock()

    def __init__(self):
        """
        Initialize the PegasusInterface singleton object (only runs once at a time)
        """

        # If we already have an instance of the PegasusInterface, do not overwrite it!
        if PegasusInterface._is_initialized:
            return

        carb.log_info("Initializing the Pegasus Simulator Extension")
        PegasusInterface._is_initialized = True

        # Get a handle to the vehicle manager instance which will manage which vehicles are spawned in the world
        # to be controlled and simulated
        self._vehicle_manager = VehicleManager()

        # Where vehicles start in the loaded world: x, y and z of the ground (m), and its rise per metre east and north
        self._spawn_point = (0.0, 0.0, 0.0, (0.0, 0.0), 90.0)

        # Initialize the world with the default simulation settings
        self._world_settings = DEFAULT_WORLD_SETTINGS

        # Initialize the latitude, longitude and altitude of the simulated environment at the (0.0, 0.0, 0.0) coordinate
        # from the extension configuration file
        self._latitude, self._longitude, self._altitude = self._get_global_coordinates_from_config()

        # Get the px4_path from the extension configuration file
        self._px4_path: str = self._get_px4_path_from_config()
        self._px4_default_airframe: str = self._get_px4_default_airframe_from_config()
        carb.log_info("Default PX4 path:" + str(self._px4_path))

        # Get the ardupilot_path from the extension configuration file
        self._ardupilot_path: str = self._get_ardupilot_path_from_config()
        self._ardupilot_default_airframe: str = self._get_ardupilot_default_airframe_from_config()
        carb.log_info("Default ArduPilot path:" + str(self._ardupilot_path))


    @property
    def vehicle_manager(self):
        """The instance of the VehicleManager.

        Returns:
            VehicleManager: The current instance of the VehicleManager.
        """
        return self._vehicle_manager

    @property
    def latitude(self):
        """The latitude of the origin of the simulated world in degrees.

        Returns:
            float: The latitude of the origin of the simulated world in degrees.
        """
        return self._latitude

    @property
    def longitude(self):
        """The longitude of the origin of the simulated world in degrees.

        Returns:
            float: The longitude of the origin of the simulated world in degrees.
        """
        return self._longitude

    @property
    def altitude(self):
        """The altitude of the origin of the simulated world in meters.

        Returns:
            float: The latitude of the origin of the simulated world in meters.
        """
        return self._altitude

    @property
    def px4_path(self):
        """A string with the installation directory for PX4 (if it was setup). Otherwise it is None.

        Returns:
            str: A string with the installation directory for PX4 (if it was setup). Otherwise it is None.
        """
        return self._px4_path

    @property
    def ardupilot_path(self):
        """A string with the installation directory for ArduPilot (if it was setup). Otherwise it is None.

        Returns:
            str: A string with the installation directory for ArduPilot (if it was setup). Otherwise it is None.
        """
        return self._ardupilot_path

    @property
    def px4_default_airframe(self):
        """A string with the PX4 default airframe (if it was setup). Otherwise it is None.

        Returns:
            str: A string with the PX4 default airframe (if it was setup). Otherwise it is None.
        """
        return self._px4_default_airframe

    @property
    def ardupilot_default_airframe(self):
        """A string with the ArduPilot default airframe (if it was setup). Otherwise it is None.

        Returns:
            str: A string with the ArduPilot default airframe (if it was setup). Otherwise it is None.
        """
        return self._ardupilot_default_airframe

    def set_global_coordinates(self, latitude=None, longitude=None, altitude=None):
        """Method that can be used to set the latitude, longitude and altitude of the simulation world at the origin.

        Args:
            latitude (float): The latitude of the origin of the simulated world in degrees. Defaults to None.
            longitude (float): The longitude of the origin of the simulated world in degrees. Defaults to None.
            altitude (float): The altitude of the origin of the simulated world in meters. Defaults to None.
        """

        if latitude is not None:
            self._latitude = latitude

        if longitude is not None:
            self._longitude = longitude

        if self.altitude is not None:
            self._altitude = altitude

        carb.log_warn("New global coordinates set to: " + str(self._latitude) + ", " + str(self._longitude) + ", " + str(self._altitude))

    def initialize_world(self):
        """Apply simulation settings (physics dt) via SimulationManager."""
        physics_dt = self._world_settings.get("physics_dt", 1.0 / 250.0)
        SimulationManager.set_physics_dt(physics_dt)

    def get_vehicle(self, stage_prefix: str):
        """Method that returns the vehicle object given its 'stage_prefix', i.e., the name the vehicle was spawned with in the simulator.

        Args:
            stage_prefix (str): The name the vehicle will present in the simulator when spawned.

        Returns:
            Vehicle: Returns a vehicle object that was spawned with the given 'stage_prefix'
        """
        return self._vehicle_manager.vehicles[stage_prefix]

    def get_all_vehicles(self):
        """
        Method that returns a list of vehicles that are considered active in the simulator

        Returns:
            list: A list of all vehicles that are currently instantiated.
        """
        return self._vehicle_manager.vehicles

    def get_default_environments(self):
        """
        Method that returns a dictionary containing all the default simulation environments and their path
        """
        return SIMULATION_ENVIRONMENTS

    def generate_quadrotor_config_from_yaml(self, file: str):
        """_summary_

        Args:
            file (str): _description_

        Returns:
            _type_: _description_
        """

        # Load the quadrotor configuration data from the given yaml file
        with open(file) as f:
            data = yaml.safe_load(f)

        return self.generate_quadrotor_config_from_dict(data)

    def remove_vehicles(self):
        """
        Method that when invoked will remove all the vehicles from the scene, keeping the simulation environment.
        """

        # Stop the physics simulation first, which stops the vehicles' backends (and the PX4 processes they started)
        app_utils.stop()

        # Remove the vehicles' primitives from the stage, and the vehicles themselves
        stage = omni.usd.get_context().get_stage()
        for stage_prefix in list(self._vehicle_manager.vehicles.keys()):
            if stage.GetPrimAtPath(stage_prefix).IsValid():
                stage.RemovePrim(stage_prefix)
        self._vehicle_manager.remove_all_vehicles()

        # Call python's garbage collection
        gc.collect()
        carb.log_info("The vehicles have been removed from the scene")

    def clear_scene(self):
        """
        Method that when invoked will clear all vehicles and the simulation environment, leaving only an empty world with a physics environment.
        """

        # If the physics simulation was running, stop it first
        app_utils.stop()

        # Remove all the robots that were spawned
        self._vehicle_manager.remove_all_vehicles()

        # Call python's garbage collection
        gc.collect()

        # Create a new stage to clear the scene
        asyncio.ensure_future(stage_utils.create_new_stage_async())
        carb.log_info("Current scene and its vehicles has been deleted")

    async def load_environment_async(self, usd_path: str, backend: str = 'px4', force_clear: bool=False):
        """Method that loads a given world (specified in the usd_path) into the simulator asynchronously.

        Args:
            usd_path (str): The path where the USD file describing the world is located.
            force_clear (bool): Whether to perform a clear before loading the asset. Defaults to False.
            It should be set to True only if the method is invoked from an App (GUI mode).
        """

        carb.log_warn("Loading a new environment into the simulator. Please wait...")

        if force_clear:
            await stage_utils.create_new_stage_async()
            physics_dt = self._world_settings.get("physics_dt", 1.0 / 250.0)
            SimulationManager.set_physics_dt(physics_dt)

        # Load the USD asset that will be used for the environment
        try:
            self.load_world(usd_path)
        except Exception as e:
            carb.log_warn("Could not load the desired environment: " + str(e))

        carb.log_info("A new environment has been loaded successfully")

    def load_environment(self, usd_path: str, force_clear: bool=False):
        """Method that loads a given world (specified in the usd_path) into the simulator. If invoked from a python app,
        this method should have force_clear=False, as the world reset and stop are performed asynchronously by this method,
        and when we are operating in App mode, we want everything to run in sync.

        Args:
            usd_path (str): The path where the USD file describing the world is located.
            force_clear (bool): Whether to perform a clear before loading the asset. Defaults to False.
        """
        asyncio.ensure_future(self.load_environment_async(usd_path, force_clear))

    def load_world(self, usd_path: str, stage_prefix: str = "/World/layout"):
        """Method that loads a world (specified in the usd_path) into the current stage. If the world's scene carries
        latitude, longitude and altitude custom data, they become the global coordinates of the simulation's origin.
        If the world's folder holds a spawn.yaml, it gives where vehicles start (see spawn_pose):

            >>> x: 12.5               # m east of the world's origin
            >>> y: -30.0              # m north
            >>> z: 1.25               # height of the ground there, m
            >>> slope: [0.05, -0.02]  # optional: rise of the ground per metre east and north
            >>> heading: 90           # optional: which way vehicles face, degrees clockwise from north

        Args:
            usd_path (str): The path where the USD file describing the world is located.
            stage_prefix (str): Where in the stage to load the world. Defaults to /World/layout.
        """
        self.load_asset(usd_path, stage_prefix)

        data = omni.usd.get_context().get_stage().GetPrimAtPath(stage_prefix).GetCustomData()
        if all(key in data for key in ("latitude", "longitude", "altitude")):
            self.set_global_coordinates(float(data["latitude"]), float(data["longitude"]), float(data["altitude"]))

        self._spawn_point = (0.0, 0.0, 0.0, (0.0, 0.0), 90.0)
        spawn_file = os.path.join(os.path.dirname(os.path.abspath(usd_path)), "spawn.yaml")
        if os.path.isfile(spawn_file):
            with open(spawn_file) as f:
                spawn = yaml.safe_load(f)
            east, north = spawn.get("slope", (0.0, 0.0))
            self._spawn_point = (float(spawn["x"]), float(spawn["y"]), float(spawn["z"]), (float(east), float(north)),
                float(spawn.get("heading", 90.0)))

    def spawn_pose(self, offset=(0.0, 0.0, 0.0)):
        """Method that returns where to put a vehicle so that it stands on the ground at the loaded world's spawn
        point (its origin without a spawn.yaml), facing its heading (east without one), with its nose along that heading
        on the ground's slope.

        Args:
            offset (list): The vehicle's position when it stands on level ground at the origin.

        Returns:
            (np.ndarray, np.ndarray): The vehicle's position and its orientation as a quaternion [qx, qy, qz, qw].
        """
        x, y, z, (east, north), heading = self._spawn_point
        up = np.array([-east, -north, 1.0])
        up /= np.linalg.norm(up)
        h = np.radians(heading)
        nose = np.array([np.sin(h), np.cos(h), east * np.sin(h) + north * np.cos(h)])
        nose /= np.linalg.norm(nose)
        rotation = Rotation.from_matrix(np.column_stack([nose, np.cross(up, nose), up]))
        return np.array([x, y, z]) + rotation.apply(offset), rotation.as_quat()

    # The intensity of a dome or distant light that makes a white card as bright as a camera shows (1.0 in sky.yaml),
    # the turn about up that puts the left edge of a sky picture in the north, and the width of the sun (in deg)
    SKY_FULL_INTENSITY = 1140.0
    SKY_TURN = 90.0
    SUN_ANGLE = 0.53

    def load_sky(self, sky_folder: str):
        """Method that lights the stage with a sky: its picture as a dome light and its sun as a distant light. The
        lights already under /World are turned off, and pictures show light as it is (no film-like tone curve).

        The sky's folder holds sky.hdr, a picture of the whole sky (latitude-longitude), and sky.yaml:

            >>> sky:
            >>>   heading: 324.98              # compass direction of the left edge of sky.hdr (deg)
            >>>   scale: 0.296                 # from sky.hdr to brightness in a camera, where 1 is the most it shows
            >>> sun:
            >>>   azimuth: 180.0               # deg clockwise from north
            >>>   elevation: 28.3              # deg
            >>>   light: [1.66, 1.60, 1.41]    # how bright it makes a white card facing it (linear RGB); all 0 if hidden

        Args:
            sky_folder (str): The folder of the sky.
        """
        import carb.settings
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        with open(os.path.join(sky_folder, "sky.yaml")) as f:
            data = yaml.safe_load(f)
        sky, sun = data["sky"], data["sun"]

        stage = omni.usd.get_context().get_stage()
        carb.settings.get_settings().set("/rtx/post/tonemap/op", 1)
        world = stage.GetPrimAtPath("/World")
        if world.IsValid():
            for prim in Usd.PrimRange(world):
                if prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DistantLight):
                    prim.SetActive(False)

        dome = UsdLux.DomeLight.Define(stage, "/Sky")
        dome.CreateTextureFileAttr(Sdf.AssetPath(os.path.join(sky_folder, "sky.hdr")))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        dome.CreateIntensityAttr(self.SKY_FULL_INTENSITY * float(sky["scale"]))
        UsdGeom.Xformable(dome).AddRotateZOp().Set(self.SKY_TURN - float(sky["heading"]))

        light = [float(v) for v in sun["light"]]
        strength = max(light)
        if strength > 0.0:
            distant = UsdLux.DistantLight.Define(stage, "/Sun")
            distant.CreateIntensityAttr(self.SKY_FULL_INTENSITY * strength)
            distant.CreateColorAttr(Gf.Vec3f(*(v / strength for v in light)))
            distant.CreateAngleAttr(self.SUN_ANGLE)
            # Unturned, a distant light shines straight down
            distant.AddRotateXYZOp().Set(Gf.Vec3f(90.0 - float(sun["elevation"]), 0.0, 180.0 - float(sun["azimuth"])))

    def configure_vehicle_from_folder(self, usd_file: str, config, vehicle_id: int = 0) -> dict:
        """Method that configures a vehicle from the config.py in the folder of its USD file, if there is one. Its
        configure_vehicle(config, vehicle_id) function sets up the vehicle's MultirotorConfig (thrust curve, drag,
        sensors, ...) and returns the settings of its PX4 backend (PX4MavlinkBackendConfig keys, such as the
        px4_vehicle_model and the scaling of the rotors' inputs).

        Args:
            usd_file (str): The USD file of the vehicle.
            config (MultirotorConfig): The configuration to set up.
            vehicle_id (int): The id of the vehicle. Defaults to 0.

        Returns:
            dict: The settings of the vehicle's PX4 backend; empty if the folder has no config.py.
        """
        module = self._vehicle_config_module(usd_file)
        if module is None:
            return {}
        if not callable(getattr(module, "configure_vehicle", None)):
            raise RuntimeError(module.__file__ + ": no configure_vehicle(config, vehicle_id)")

        return module.configure_vehicle(config, vehicle_id) or {}

    def vehicle_standing_position(self, usd_file: str):
        """Method that returns a vehicle's position when it stands on level ground at the origin: INIT_POS in the
        config.py in the folder of its USD file, or the origin if there is none.

        Args:
            usd_file (str): The USD file of the vehicle.

        Returns:
            list: The position [x, y, z] (m).
        """
        module = self._vehicle_config_module(usd_file)
        return [float(v) for v in getattr(module, "INIT_POS", (0.0, 0.0, 0.0))]

    @staticmethod
    def _vehicle_config_module(usd_file: str):
        """The config.py in the folder of a vehicle's USD file, loaded as a module; None if there is none."""
        folder = os.path.dirname(os.path.abspath(usd_file))
        path = os.path.join(folder, "config.py")
        if not os.path.isfile(path):
            return None
        spec = importlib.util.spec_from_file_location("pegasus_vehicle_" + os.path.basename(folder), path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def load_nvidia_environment(self, environment_asset: str = "Hospital/hospital.usd"):
        """
        Method that is used to load NVidia internally provided USD stages into the simulaton World

        Args:
            environment_asset (str): The name of the nvidia asset inside the /Isaac/Environments folder. Default to Hospital/hospital.usd.
        """

        # Get the nvidia assets root path
        nvidia_assets_path = nucleus.get_assets_root_path()

        # Define the environments path inside the NVidia assets
        environments_path = "/Isaac/Environments"

        # Get the complete usd path
        usd_path = nvidia_assets_path + environments_path + "/" + environment_asset

        # Try to load the asset into the world
        self.load_asset(usd_path, "/World/layout")

    def load_asset(self, usd_asset: str, stage_prefix: str):
        """
        Method that will attempt to load an asset into the current simulation world, given the USD asset path.

        Args:
            usd_asset (str): The path where the USD file describing the world is located.
            stage_prefix (str): The name the vehicle will present in the simulator when spawned.
        """
        stage = omni.usd.get_context().get_stage()

        # Try to check if there is already a prim with the same stage prefix in the stage
        if stage.GetPrimAtPath(stage_prefix):
            raise Exception("A primitive already exists at the specified path")

        # Create the stage primitive and load the usd into it
        prim = stage.DefinePrim(stage_prefix)
        success = prim.GetReferences().AddReference(usd_asset)

        if not success:
            raise Exception("The usd asset" + usd_asset + "is not load at stage path " + stage_prefix)

    def set_viewport_camera(self, camera_position, camera_target):
        """Sets the viewport camera to given position and makes it point to another target position.

        Args:
            camera_position (list): A list with [X, Y, Z] coordinates of the camera in ENU inertial frame.
            camera_target (list): A list with [X, Y, Z] coordinates of the target that the camera should point to in the ENU inertial frame.
        """
        try:
            from omni.kit.viewport.utility import get_active_viewport
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            viewport = get_active_viewport()
            if viewport:
                camera_state = ViewportCameraState(viewport)
                camera_state.set_position_world(camera_position, True)
                camera_state.set_target_world(camera_target, True)
        except Exception as e:
            carb.log_warn(f"Could not set viewport camera: {e}")

    def set_world_settings(self, physics_dt=None, stage_units_in_meters=None, rendering_dt=None, device=None):
        """
        Set the current world settings to the pre-defined settings. TODO - finish the implementation of this method.
        For now these new setting will never override the default ones.
        """
        # Set the physics engine update rate
        if physics_dt is not None:
            self._world_settings["physics_dt"] = physics_dt

        # Set the units of the simulator to meters
        if stage_units_in_meters is not None:
            self._world_settings["stage_units_in_meters"] = stage_units_in_meters

        # Set the render engine update rate (might not be the same as the physics engine)
        if rendering_dt is not None:
            self._world_settings["rendering_dt"] = rendering_dt

        if device is not None:
            self._world_settings["device"] = device

    def _get_px4_path_from_config(self):
        """
        Method that reads the configured PX4 installation directory from the extension configuration file

        Returns:
            str: A string with the path to the px4 configuration directory or empty string ''
        """

        px4_dir = ""

        # Open the configuration file. If it fails, just return the empty path
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)
            px4_dir = os.path.expanduser(data.get("px4_dir", None))
        except:
            carb.log_warn("Could not retrieve px4_dir from: " + str(CONFIG_FILE))

        return px4_dir

    def _get_ardupilot_path_from_config(self):
        """
        Method that reads the configured ArduPilot installation directory from the extension configuration file

        Returns:
            str: A string with the path to the ardupilot configuration directory or empty string ''
        """

        ardupilot_dir = ""

        # Open the configuration file. If it fails, just return the empty path
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)
            ardupilot_dir = os.path.expanduser(data.get("ardupilot_dir", None))
        except:
            carb.log_warn("Could not retrieve ardupilot_dir from: " + str(CONFIG_FILE))

        return ardupilot_dir

    def _get_px4_default_airframe_from_config(self):
        """
        Method that reads the configured PX4 default airframe from the extension configuration file

        Returns:
            str: A string with the path to the PX4 default airframe or empty string ''
        """
        px4_default_airframe = ""

        # Open the configuration file. If it fails, just return the empty path
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)
            px4_default_airframe = os.path.expanduser(data.get("px4_default_airframe", None))
        except:
            carb.log_warn("Could not retrieve px4_default_airframe from: " + str(CONFIG_FILE))

        return px4_default_airframe

    def _get_ardupilot_default_airframe_from_config(self):
        """
        Method that reads the configured Ardupilot default airframe from the extension configuration file

        Returns:
            str: A string with the path to the Ardupilot default airframe or empty string ''
        """
        ardupilot_default_airframe = ""

        # Open the configuration file. If it fails, just return the empty path
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)
            ardupilot_default_airframe = os.path.expanduser(data.get("ardupilot_default_airframe", None))
        except:
            carb.log_warn("Could not retrieve ardupilot_default_airframe from: " + str(CONFIG_FILE))

        return ardupilot_default_airframe


    def _get_global_coordinates_from_config(self):
        """Method that reads the default latitude, longitude and altitude from the extension configuration file

        Returns:
            (float, float, float): A tuple of 3 floats with the latitude, longitude and altitude to use as the origin of the world
        """

        latitude = 0.0
        longitude = 0.0
        altitude = 0.0

        # Open the configuration file. If it fails, just return the empty path
        try:
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

                # Try to read the coordinates from the configuration file
                global_coordinates = data.get("global_coordinates", {})
                latitude = global_coordinates.get("latitude", 0.0)
                longitude = global_coordinates.get("longitude", 0.0)
                altitude = global_coordinates.get("altitude", 0.0)
        except:
            carb.log_warn("Could not retrieve the global coordinates from: " + str(CONFIG_FILE))

        return (latitude, longitude, altitude)

    def set_px4_path(self, path: str):
        """Method that allows a user to save a new px4 directory in the configuration files of the extension.

        Args:
            absolute_path (str): The new path of the px4-autopilot installation directory
        """

        # Save the new path for current use during this simulation
        self._px4_path = os.path.expanduser(path)

        # Save the new path in the configurations file for the next simulations
        try:

            # Open the configuration file and the all the configurations that it contains
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

            # Open the configuration file. If it fails, just warn in the console
            with open(CONFIG_FILE, 'w') as f:
                data["px4_dir"] = path
                yaml.dump(data, f)
        except:
            carb.log_warn("Could not save px4_dir to: " + str(CONFIG_FILE))

        carb.log_warn("New px4_dir set to: " + str(self._px4_path))

    def set_ardupilot_path(self, path: str):
        """Method that allows a user to save a new ArduPilot directory in the configuration files of the extension.

        Args:
            absolute_path (str): The new path of the ArduPilot installation directory
        """

        # Save the new path for current use during this simulation
        self._ardupilot_path = os.path.expanduser(path)

        # Save the new path in the configurations file for the next simulations
        try:

            # Open the configuration file and the all the configurations that it contains
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

            # Open the configuration file. If it fails, just warn in the console
            with open(CONFIG_FILE, 'w') as f:
                data["ardupilot_dir"] = path
                yaml.dump(data, f)
        except:
            carb.log_warn("Could not save ardupilot_dir to: " + str(CONFIG_FILE))

        carb.log_warn("New ardupilot_dir set to: " + str(self._ardupilot_path))

    def set_px4_default_airframe(self, airframe: str):
        """Method that allows a user to save a new px4 default airframe for the extension.

        Args:
            absolute_path (str): The new px4 default airframe
        """

        # Save the new path for current use during this simulation
        self._px4_default_airframe = airframe

        # Save the new path in the configurations file for the next simulations
        try:

            # Open the configuration file and the all the configurations that it contains
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

            # Open the configuration file. If it fails, just warn in the console
            with open(CONFIG_FILE, 'w') as f:
                data["px4_default_airframe"] = airframe
                yaml.dump(data, f)
        except:
            carb.log_warn("Could not save px4_default_airframe to: " + str(CONFIG_FILE))

        carb.log_warn("New px4_default_airframe set to: " + str(self._px4_default_airframe))

    def set_ardupilot_default_airframe(self, airframe: str):
        """Method that allows a user to save a new ArduPilot default airframe for the extension.

        Args:
            airframe (str): The new ArduPilot default airframe
        """

        # Save the new airframe for current use during this simulation
        self._ardupilot_default_airframe = airframe

        # Save the new airframe in the configurations file for the next simulations
        try:

            # Open the configuration file and the all the configurations that it contains
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

            # Open the configuration file. If it fails, just warn in the console
            with open(CONFIG_FILE, 'w') as f:
                data["ardupilot_default_airframe"] = airframe
                yaml.dump(data, f)
        except:
            carb.log_warn("Could not save ardupilot_default_airframe to: " + str(CONFIG_FILE))

        carb.log_warn("New ardupilot_default_airframe set to: " + str(self._ardupilot_default_airframe))

    def set_default_global_coordinates(self):
        """
        Method that sets the latitude, longitude and altitude from the pegasus interface to the
        default global coordinates specified in the extension configuration file
        """
        self._latitude, self._longitude, self._altitude = self._get_global_coordinates_from_config()

    def set_new_default_global_coordinates(self, latitude: float=None, longitude: float=None, altitude: float=None):

        # Set the current global coordinates to the new default global coordinates
        self.set_global_coordinates(latitude, longitude, altitude)

        # Update the default global coordinates in the configuration file
        try:
            # Open the configuration file and the all the configurations that it contains
            with open(CONFIG_FILE, 'r') as f:
                data = yaml.safe_load(f)

            # Open the configuration file. If it fails, just warn in the console
            with open(CONFIG_FILE, 'w') as f:

                if latitude is not None:
                    data["global_coordinates"]["latitude"] = latitude

                if longitude is not None:
                    data["global_coordinates"]["longitude"] = longitude

                if altitude is not None:
                    data["global_coordinates"]["altitude"] = altitude

                # Save the updated configurations
                yaml.dump(data, f)
        except:
            carb.log_warn("Could not save the new global coordinates to: " + str(CONFIG_FILE))

        carb.log_warn("New global coordinates set to: latitude=" + str(latitude) + ", longitude=" + str(longitude) + ", altitude=" + str(altitude))


    def __new__(cls):
        """Allocates the memory and creates the actual PegasusInterface object is not instance exists yet. Otherwise,
        returns the existing instance of the PegasusInterface class.

        Returns:
            VehicleManger: the single instance of the VehicleManager class
        """

        # Use a lock in here to make sure we do not have a race condition
        # when using multi-threading and creating the first instance of the Pegasus extension manager
        with cls._lock:
            if cls._instance is None:
                cls._instance = object.__new__(cls)

        return PegasusInterface._instance

    def __del__(self):
        """Destructor for the object. Destroys the only existing instance of this class."""
        PegasusInterface._instance = None
        PegasusInterface._is_initialized = False
