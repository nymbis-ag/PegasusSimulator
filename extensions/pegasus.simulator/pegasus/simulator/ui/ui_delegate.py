"""
| File: ui_delegate.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: Definition of the UiDelegate which is an abstraction layer betweeen the extension UI and code logic features
"""

# External packages
import asyncio

# Omniverse extensions
import carb
import omni.ui as ui

# Extension Configurations
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS, SKIES, WORLD_SETTINGS
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface

# Vehicle Manager to spawn Vehicles
from pegasus.simulator.logic.backends import PX4MavlinkBackend, PX4MavlinkBackendConfig
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig


class UIDelegate:
    """
    Object that will interface between the logic/dynamic simulation part of the extension and the Widget UI
    """

    # Where the UI spawns its vehicle, and the vehicle's id (so its PX4 instance, and its MAVLink ports)
    VEHICLE_PRIM = "/World/quadrotor"
    VEHICLE_ID = 0

    def __init__(self):

        # The window that will be bound to this delegate
        self._window = None

        # Get an instance of the pegasus simulator
        self._pegasus_sim: PegasusInterface = PegasusInterface()

        # The drop-down menus of the environments, skies and vehicles, and the names they list
        self._scene_dropdown: ui.AbstractItemModel = None
        self._scene_names = list(SIMULATION_ENVIRONMENTS.keys())
        self._sky_dropdown: ui.AbstractItemModel = None
        self._sky_names = list(SKIES.keys())
        self._vehicle_dropdown: ui.AbstractItemModel = None
        self._vehicles_names = list(ROBOTS.keys())

    def set_window_bind(self, window):
        self._window = window

    def set_scene_dropdown(self, scene_dropdown_model: ui.AbstractItemModel):
        self._scene_dropdown = scene_dropdown_model

    def set_sky_dropdown(self, sky_dropdown_model: ui.AbstractItemModel):
        self._sky_dropdown = sky_dropdown_model

    def set_vehicle_dropdown(self, vehicle_dropdown_model: ui.AbstractItemModel):
        self._vehicle_dropdown = vehicle_dropdown_model

    """
    ---------------------------------------------------------------------
    Callbacks to handle user interaction with the extension widget window
    ---------------------------------------------------------------------
    """

    def on_load_scene(self):
        """
        Method that should be invoked when the button to load the selected environment is pressed
        """
        selected_world = self._selected(self._scene_dropdown, self._scene_names)
        if selected_world is None:
            return

        async def async_load_scene():
            self._status("Loading the environment " + selected_world + "...")
            self._pegasus_sim.set_world_settings(**WORLD_SETTINGS["px4"])
            await self._pegasus_sim.load_environment_async(SIMULATION_ENVIRONMENTS[selected_world], force_clear=True)
            self._status(
                "Loaded the environment " + selected_world + f" at latitude {self._pegasus_sim.latitude:.6f}, "
                f"longitude {self._pegasus_sim.longitude:.6f}, altitude {self._pegasus_sim.altitude:.1f} m"
            )

        # Load the environment async so that the UI does not freeze
        asyncio.ensure_future(async_load_scene())

    def on_clear_scene(self):
        """
        Method that should be invoked when the button to clear the environment is pressed
        """
        self._pegasus_sim.clear_scene()
        self._status("Cleared the environment")

    def on_load_sky(self):
        """
        Method that should be invoked when the button to load the selected sky is pressed
        """
        selected_sky = self._selected(self._sky_dropdown, self._sky_names)
        if selected_sky is None:
            return
        self._pegasus_sim.load_sky(SKIES[selected_sky])
        self._status("Loaded the sky " + selected_sky)

    def on_load_vehicle(self):
        """
        Method that should be invoked when the button to load the selected vehicle is pressed. The vehicle replaces
        the one loaded before, starts standing on the environment's spawn point, and is set up by the config.py in its
        folder if it has one. PX4 is started for it, with the airframe its config.py gives (or the default one).
        """
        selected_robot = self._selected(self._vehicle_dropdown, self._vehicles_names)
        if selected_robot is None:
            return
        usd_file = ROBOTS[selected_robot]

        async def async_load_vehicle():
            # Replace the vehicle loaded before
            if self._pegasus_sim.vehicle_manager.vehicles:
                self._pegasus_sim.remove_vehicles()

            # Ensure physics dt is configured before spawning a vehicle
            self._pegasus_sim.initialize_world()

            # The vehicle's configuration and the settings of its PX4 backend, from its config.py
            config_multirotor = MultirotorConfig()
            px4_settings = self._pegasus_sim.configure_vehicle_from_folder(usd_file, config_multirotor, UIDelegate.VEHICLE_ID)
            config_multirotor.backends = [PX4MavlinkBackend(config=PX4MavlinkBackendConfig({
                "px4_vehicle_model": self._pegasus_sim.px4_default_airframe,
                **px4_settings,
                "vehicle_id": UIDelegate.VEHICLE_ID,
                "px4_autolaunch": True,
                "px4_dir": self._pegasus_sim.px4_path,
            }))]

            # Spawn it standing on the environment's spawn point
            position, orientation = self._pegasus_sim.spawn_pose(self._pegasus_sim.vehicle_standing_position(usd_file))
            Multirotor(UIDelegate.VEHICLE_PRIM, usd_file, UIDelegate.VEHICLE_ID, position, orientation, config=config_multirotor)
            self._status("Loaded the vehicle " + selected_robot + "; press Play to start it and its PX4")

        # Run the actual vehicle spawn async so that the UI does not freeze
        asyncio.ensure_future(async_load_vehicle())

    def on_remove_vehicles(self):
        """
        Method that should be invoked when the button to delete the vehicle is pressed
        """
        self._pegasus_sim.remove_vehicles()
        self._status("Deleted the vehicle")

    """
    ---------------------------------------------------------------------
    Auxiliary methods
    ---------------------------------------------------------------------
    """

    @staticmethod
    def _selected(dropdown: ui.AbstractItemModel, names: list):
        """The name selected in a drop-down menu, or None if it lists none"""
        if dropdown is None or not names:
            return None
        return names[dropdown.get_item_value_model().as_int]

    def _status(self, text: str):
        """Log the outcome of an action and show it in the window"""
        carb.log_info(text)
        if self._window is not None:
            self._window.set_status(text)
