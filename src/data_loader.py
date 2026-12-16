from pathlib import Path

import fastf1
import pandas as pd


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "f1_cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

fastf1.Cache.enable_cache(str(CACHE_DIR))


# =========================================================
# DRIVER MAPPING
# =========================================================

DRIVER_MAPPING = {
    "Oscar Piastri": "PIA",
    "George Russell": "RUS",
    "Lando Norris": "NOR",
    "Max Verstappen": "VER",
    "Lewis Hamilton": "HAM",
    "Charles Leclerc": "LEC",
    "Isack Hadjar": "HAD",
    "Andrea Kimi Antonelli": "ANT",
    "Yuki Tsunoda": "TSU",
    "Alexander Albon": "ALB",
    "Esteban Ocon": "OCO",
    "Nico Hülkenberg": "HUL",
    "Fernando Alonso": "ALO",
    "Lance Stroll": "STR",
    "Carlos Sainz Jr.": "SAI",
    "Pierre Gasly": "GAS",
    "Oliver Bearman": "BEA",
    "Jack Doohan": "DOO",
    "Gabriel Bortoleto": "BOR",
    "Liam Lawson": "LAW",
}


# =========================================================
# QUALIFYING DATA
# =========================================================

def get_qualifying_data():
    """
    Return the 2025 Chinese GP qualifying data.
    """

    qualifying = pd.DataFrame(
        {
            "Driver": [
                "Oscar Piastri",
                "George Russell",
                "Lando Norris",
                "Max Verstappen",
                "Lewis Hamilton",
                "Charles Leclerc",
                "Isack Hadjar",
                "Andrea Kimi Antonelli",
                "Yuki Tsunoda",
                "Alexander Albon",
                "Esteban Ocon",
                "Nico Hülkenberg",
                "Fernando Alonso",
                "Lance Stroll",
                "Carlos Sainz Jr.",
                "Pierre Gasly",
                "Oliver Bearman",
                "Jack Doohan",
                "Gabriel Bortoleto",
                "Liam Lawson",
            ],
            "QualifyingTime (s)": [
                90.641,
                90.723,
                90.793,
                90.817,
                90.927,
                91.021,
                91.079,
                91.103,
                91.638,
                91.706,
                91.625,
                91.632,
                91.688,
                91.773,
                91.840,
                91.992,
                92.018,
                92.092,
                92.141,
                92.174,
            ],
        }
    )

    qualifying["DriverCode"] = qualifying["Driver"].map(
        DRIVER_MAPPING
    )

    return qualifying


# =========================================================
# FASTF1 DATA
# =========================================================

def load_race_data(year=2025, grand_prix="China"):
    """
    Load race lap and sector data using FastF1.
    """

    print(f"Loading {year} {grand_prix} GP race data...")

    session = fastf1.get_session(
        year,
        grand_prix,
        "R",
    )

    session.load()

    laps = session.laps[
        [
            "Driver",
            "LapTime",
            "Sector1Time",
            "Sector2Time",
            "Sector3Time",
        ]
    ].copy()

    # Remove laps where timing data is missing
    laps.dropna(
        subset=[
            "LapTime",
            "Sector1Time",
            "Sector2Time",
            "Sector3Time",
        ],
        inplace=True,
    )

    # Convert timedelta values into seconds
    time_columns = [
        "LapTime",
        "Sector1Time",
        "Sector2Time",
        "Sector3Time",
    ]

    for column in time_columns:
        laps[f"{column} (s)"] = (
            laps[column].dt.total_seconds()
        )

    print(f"Loaded {len(laps)} valid laps.")

    return laps