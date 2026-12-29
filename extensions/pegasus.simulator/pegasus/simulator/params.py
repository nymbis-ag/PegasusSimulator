"""
| File: params.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: File that defines the base configurations for the Pegasus Simulator.
"""
import os
from pathlib import Path

import isaacsim.storage.native as nucleus

# Extension configuration
EXTENSION_NAME = "Pegasus Simulator"
WINDOW_TITLE = "Pegasus Simulator"
MENU_PATH = "PX4 Isaac/" + WINDOW_TITLE
DOC_LINK = "https://docs.omniverse.nvidia.com"
EXTENSION_OVERVIEW = "This extension shows how to incorporate drones into Isaac Sim"

# Get the current directory of where this extension is located
EXTENSION_FOLDER_PATH = Path(os.path.dirname(os.path.realpath(__file__)))
ROOT = str(EXTENSION_FOLDER_PATH.parent.parent.parent.resolve())

# Get the configurations file path
CONFIG_FILE = ROOT + "/pegasus.simulator/config/configs.yaml"

# Define the Extension Assets Path
ASSET_PATH = ROOT + "/pegasus.simulator/pegasus/simulator/assets"
ROBOTS_ASSETS = ASSET_PATH + "/Robots"

# Folders of vehicles, worlds and skies outside the extension, named by environment variables as ':'-separated
# lists of folders. Each vehicle is a folder <name>/ holding <name>.usd (and optionally config.py, see
# PegasusInterface.configure_vehicle_from_folder), each world a folder <name>/ holding <name>.usd, and each sky
# a folder <name>/ holding sky.hdr and sky.yaml (see PegasusInterface.load_sky)
VEHICLES_PATH_VARIABLE = "PEGASUS_VEHICLES_PATH"
WORLDS_PATH_VARIABLE = "PEGASUS_WORLDS_PATH"
SKIES_PATH_VARIABLE = "PEGASUS_SKIES_PATH"


def find_in_folders(variable: str, *files: str) -> dict:
    """Finds the assets in the folders named by an environment variable.

    Args:
        variable (str): The environment variable that holds a ':'-separated list of folders.
        files (str): The files each asset's folder must hold, where {name} stands for the folder's name.

    Returns:
        dict: The path of each asset's folder by its name, the first folder in the list winning when two have one
        of the same name.
    """
    assets = {}
    for folder in os.environ.get(variable, "").split(":"):
        if not folder or not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if name not in assets and all(os.path.isfile(os.path.join(path, f.format(name=name))) for f in files):
                assets[name] = path
    return assets


# Define the built in robots of the extension
ROBOTS = {
    "Iris": ROBOTS_ASSETS + "/Iris/iris.usd",
    "Pegasus": ROBOTS_ASSETS + "/Pegasus/pegasus.usd",
    "PegasusOptimized": ROBOTS_ASSETS + "/Pegasus/pegasus_optimized.usdc"
} #, "Flying Cube": ROBOTS_ASSETS + "/iris_cube.usda"}

# Add the vehicles in the vehicles' folders to the list, before the built in ones
ROBOTS = {
    **{name: os.path.join(path, name + ".usd") for name, path in find_in_folders(VEHICLES_PATH_VARIABLE, "{name}.usd").items()},
    **ROBOTS,
}

# Setup the default simulation environments path
NVIDIA_ASSETS_PATH = str(nucleus.get_assets_root_path())
ISAAC_SIM_ENVIRONMENTS = "/Isaac/Environments"
NVIDIA_SIMULATION_ENVIRONMENTS = {
    "Default Environment": "Grid/default_environment.usd",
    "Black Gridroom": "Grid/gridroom_black.usd",
    "Curved Gridroom": "Grid/gridroom_curved.usd",
    "Hospital": "Hospital/hospital.usd",
    "Office": "Office/office.usd",
    "Simple Room": "Simple_Room/simple_room.usd",
    "Warehouse": "Simple_Warehouse/warehouse.usd",
    "Warehouse with Forklifts": "Simple_Warehouse/warehouse_with_forklifts.usd",
    "Warehouse with Shelves": "Simple_Warehouse/warehouse_multiple_shelves.usd",
    "Full Warehouse": "Simple_Warehouse/full_warehouse.usd",
    "Flat Plane": "Terrains/flat_plane.usd",
    "Rough Plane": "Terrains/rough_plane.usd",
    "Slope Plane": "Terrains/slope.usd",
    "Stairs Plane": "Terrains/stairs.usd",
}

OMNIVERSE_ENVIRONMENTS = {
    "Exhibition Hall": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/NVIDIA/Assets/Scenes/Templates/Interior/ZetCG_ExhibitionHall.usd"
}

PEGASUS_ENVIRONMENTS = {
    "Box Room": ASSET_PATH + "/Worlds/Box/Box.usd",
    "Box with Cylinders": ASSET_PATH + "/Worlds/BoxWithCylinders/BoxWithCylinders_optimized.usdc"
}

SIMULATION_ENVIRONMENTS = {}

# Add the worlds in the worlds' folders to the list, before the built in ones
for name, path in find_in_folders(WORLDS_PATH_VARIABLE, "{name}.usd").items():
    SIMULATION_ENVIRONMENTS[name] = os.path.join(path, name + ".usd")

# Add the Isaac Sim assets to the list
for asset in NVIDIA_SIMULATION_ENVIRONMENTS:
    SIMULATION_ENVIRONMENTS[asset] = (
        NVIDIA_ASSETS_PATH + ISAAC_SIM_ENVIRONMENTS + "/" + NVIDIA_SIMULATION_ENVIRONMENTS[asset]
    )

# Add the omniverse assets to the list
for asset in OMNIVERSE_ENVIRONMENTS:
    SIMULATION_ENVIRONMENTS[asset] = OMNIVERSE_ENVIRONMENTS[asset]

# Add the Pegasus assets to the list
for asset in PEGASUS_ENVIRONMENTS:
    SIMULATION_ENVIRONMENTS[asset] = PEGASUS_ENVIRONMENTS[asset]

# The skies in the skies' folders
SKIES = find_in_folders(SKIES_PATH_VARIABLE, "sky.hdr", "sky.yaml")

BACKENDS = {
    "px4": "px4",
    "ardupilot": "ardupilot",
    "ros2": "ros2"
}

# Define the default settings for the simulation environment
WORLD_SETTINGS = {
    'px4': {
        "physics_dt": 1.0 / 250.0,
        "stage_units_in_meters": 1.0,
        "rendering_dt": 1.0 / 60.0,
        "device": "cpu"
    },
    'ardupilot': {
        "physics_dt": 1.0 / 800.0, # Reach communication of 250hz with ardupilot sitl
        "stage_units_in_meters": 1.0,
        "rendering_dt": 1.0 / 120.0,
        "device": "cpu"
    },
    'ros2': {
        "physics_dt": 1.0 / 250.0,
        "stage_units_in_meters": 1.0,
        "rendering_dt": 1.0 / 60.0,
        "device": "cpu"
    }
}
DEFAULT_WORLD_SETTINGS = WORLD_SETTINGS['px4']

# Define where the thumbnail of the vehicle is located
THUMBNAILS = {
    "Iris": ROBOTS_ASSETS + "/Iris/iris_thumbnail.png",
    "Pegasus": ROBOTS_ASSETS + "/Pegasus/pegasus_thumbnail.png",
    "PegasusOptimized": ROBOTS_ASSETS + "/Pegasus/pegasus_thumbnail.png"
}

# Define where the thumbail of the world is located
WORLD_THUMBNAIL = ASSET_PATH + "/Worlds/Empty_thumbnail.png"

BACKENDS_THUMBMAILS_PATH = ASSET_PATH + "/Backends"
BACKENDS_THUMBMAILS = {
    "px4": BACKENDS_THUMBMAILS_PATH + "/px4_logo.png",
    "ardupilot": BACKENDS_THUMBMAILS_PATH + "/ardupilot_logo.png",
    "ros2": BACKENDS_THUMBMAILS_PATH + "/ros2_logo.png"
}
