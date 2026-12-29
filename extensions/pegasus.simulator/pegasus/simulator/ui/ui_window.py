"""
| File: ui_window.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: Definition of WidgetWindow which contains all the UI code that defines the extension GUI
"""

__all__ = ["WidgetWindow"]

# External packages
import asyncio

# Omniverse general API
import omni.kit.app
import omni.ui as ui

from pegasus.simulator.ui.ui_delegate import UIDelegate
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS, SKIES, WINDOW_TITLE


class WidgetWindow(ui.Window):
    """
    The extension's window: one selection panel to load a simulation environment, light it with a sky, and load a
    vehicle into it (which starts on the environment's spawn point, with its PX4 started for it). All the actions are
    handled by the UIDelegate.
    """

    # Design constants for the widgets
    WINDOW_WIDTH = 325
    WINDOW_HEIGHT = 450
    GENERAL_SPACING = 5

    # The share of the viewport's width the window takes, docked on its left
    DOCK_RATIO = 0.33

    def __init__(self, delegate: UIDelegate, **kwargs):
        """
        Constructor for the Window UI widget of the extension. Receives as input a UIDelegate that implements
        all the callbacks to handle button clicks, drop-down menu actions, etc. (abstracting the interface between
        the logic of the code and the ui)
        """

        # Setup the base widget window
        super().__init__(
            WINDOW_TITLE, width=WidgetWindow.WINDOW_WIDTH, height=WidgetWindow.WINDOW_HEIGHT, visible=True, **kwargs
        )
        asyncio.ensure_future(self._dock_left_of_viewport())

        # Setup the delegate that will bridge between the logic and the UI
        self._delegate = delegate

        # Bind the UI delegate to this window
        self._delegate.set_window_bind(self)

        # The label that shows what the last action did
        self._status_label: ui.Label = None

        # Build the actual window UI
        self._build_window()

    def destroy(self):

        # Clear the world and the stage correctly
        self._delegate.on_clear_scene()

        # It will destroy all the children
        super().destroy()

    async def _dock_left_of_viewport(self):
        """
        Dock the window as a panel on the left of the viewport, once the workspace has laid out its windows
        """
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        viewport = ui.Workspace.get_window("Viewport")
        if viewport is not None:
            self.dock_in(viewport, ui.DockPosition.LEFT, WidgetWindow.DOCK_RATIO)
            self.focus()

    def set_status(self, text: str):
        """
        Method that shows the outcome of the last action in the window's status line
        """
        if self._status_label is not None:
            self._status_label.text = text

    def _build_window(self):

        # Define the UI of the widget window
        with self.frame:
            with ui.ScrollingFrame():
                with ui.VStack(height=0, spacing=WidgetWindow.GENERAL_SPACING):
                    with ui.CollapsableFrame(title="Selection Panel", collapsed=False):
                        with ui.VStack(height=0, spacing=WidgetWindow.GENERAL_SPACING):
                            self._status_label = ui.Label("Ready", word_wrap=True)
                            ui.Separator(height=2)
                            self._environment_selection()
                            self._sky_selection()
                            ui.Separator(height=2)
                            self._vehicle_selection()

    def _environment_selection(self):
        """
        The drop-down menu of the simulation environments, with buttons to load the selected one and to clear it
        """
        ui.Label("Environment")
        dropdown_menu = ui.ComboBox(0, *SIMULATION_ENVIRONMENTS.keys())
        self._delegate.set_scene_dropdown(dropdown_menu.model)
        ui.Button("Load Environment", clicked_fn=self._delegate.on_load_scene)
        ui.Button("Clear Environment", clicked_fn=self._delegate.on_clear_scene)

    def _sky_selection(self):
        """
        The drop-down menu of the skies, with a button to light the stage with the selected one
        """
        ui.Label("Skybox")
        dropdown_menu = ui.ComboBox(0, *SKIES.keys())
        self._delegate.set_sky_dropdown(dropdown_menu.model)
        ui.Button("Load Skybox", clicked_fn=self._delegate.on_load_sky, enabled=bool(SKIES))

    def _vehicle_selection(self):
        """
        The drop-down menu of the vehicles, with buttons to load the selected one and to delete it
        """
        ui.Label("Vehicle")
        dropdown_menu = ui.ComboBox(0, *ROBOTS.keys())
        self._delegate.set_vehicle_dropdown(dropdown_menu.model)
        with ui.HStack(spacing=WidgetWindow.GENERAL_SPACING):
            ui.Button("Load Vehicle", clicked_fn=self._delegate.on_load_vehicle)
            ui.Button("Delete Vehicle", clicked_fn=self._delegate.on_remove_vehicles)
