"""
The project's data paths, and the naming of the rendered layers (written by render-overlay.py,
read by the viewer, viewer/bd_viewer.py). Relative paths are from the repo root.
"""
import os

# Base data at t = T0
T0_DIR = "data_t0"
GEOID_URL = "https://cdn.proj.org/fr_ign_RAF20.tif"
GEOID_GRID = f"{T0_DIR}/fr_ign_RAF20.tif"
CITYJSON = f"{T0_DIR}/toulouse.city.json"
PC_COPC = f"{T0_DIR}/PC.copc.laz"                 # LiDAR point cloud, altitude (NGF)

# Default t = T1 inputs and outputs
T1_INPUT_DIR = "/home/MCHu/Documents/projects/Toulouse_EO"
T1_INTERNAL = f"{T1_INPUT_DIR}/Ori-Compense-Figee5/AutoCal_Foc-123900_Cam-UCE.xml"
T1_EXTERNAL = f"{T1_INPUT_DIR}/Ori-Compense-Figee5"
T1_OUTPUT_DIR = "data_t1"
LAYERS_DIR = f"{T1_OUTPUT_DIR}/layers"

# Single-image test case
TEST_T1_DIR = "data_t1_test"
INTERNAL_XML = f"{TEST_T1_DIR}/internal.xml"
EXTERNAL_XML = f"{TEST_T1_DIR}/external.xml"
IMAGE = f"{TEST_T1_DIR}/oriented.tif"
FOOTPRINT_CSV = f"{TEST_T1_DIR}/footprint.csv"
CENTRE_CSV = f"{TEST_T1_DIR}/centre.csv"
TEST_LAYERS_DIR = f"{TEST_T1_DIR}/layers"

# Pre-rendered layers of one image: written by render-overlay.py, shown by the viewer
PHOTO = "photo"                                 # the base image
SURFACES, SHADE = "surfaces", "shaded"          # SHADE darkens the surfaces (multiply)
LAYERS = (SURFACES, SHADE, "footprint", "edges")    # drawn over it, bottom to top
IDS = "ids"                                     # not drawn: which object each pixel shows


def layer_path(layers_dir, image, layer):
    """<layers_dir>/<image name without extension>/<layer>.tif"""
    stem = os.path.splitext(os.path.basename(image))[0]
    return os.path.join(layers_dir, stem, f"{layer}.tif")


def ids_info_path(layers_dir, image):
    """<layers_dir>/<image name without extension>/ids.json: the objects of the IDS layer."""
    return os.path.splitext(layer_path(layers_dir, image, IDS))[0] + ".json"
