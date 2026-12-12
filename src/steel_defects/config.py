"""Project-wide constants: paths, column schema, random seed."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "reports" / "figures"
TABLES = PROJECT_ROOT / "reports" / "tables"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Official UCI source (dataset id 198)
UCI_URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
RAW_DATA_FILE = "Faults.NNA"
RAW_NAMES_FILE = "Faults27x7_var"

# Column order as documented by UCI (Faults27x7_var). Used only as a fallback
# when the names file is absent; data.py checks the two agree.
FEATURES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas",
    "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity", "Minimum_of_Luminosity",
    "Maximum_of_Luminosity", "Length_of_Conveyer", "TypeOfSteel_A300",
    "TypeOfSteel_A400", "Steel_Plate_Thickness", "Edges_Index", "Empty_Index",
    "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
    "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
]
TARGETS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
TARGET = "Fault"

# Feature groups (used for plotting and later for the app's input form)
BINARY_FEATURES = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
# Engineered indices documented as ratios in [0, 1] (checked, not assumed)
UNIT_INTERVAL_FEATURES = [
    "Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
    "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index", "SigmoidOfAreas",
]
