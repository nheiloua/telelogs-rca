# Tests de base : on verifie que les petits calculs donnent les bons resultats.
# Lancer avec : python -m pytest

import sys
from pathlib import Path

# Permettre d'importer baseline_model.py depuis le dossier parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline_model import (
    compute_features,
    distance_km,
    read_table,
    total_downtilt,
    vertical_beamwidth,
)


# Une mini question inventee, au meme format que TeleLogs (2 secondes de mesures, 2 antennes)
DRIVE_HEADER = (
    "Timestamp|Longitude|Latitude|GPS Speed (km/h)|5G KPI PCell RF Serving PCI|"
    "5G KPI PCell RF Serving SS-RSRP [dBm]|5G KPI PCell RF Serving SS-SINR [dB]|"
    "5G KPI PCell Layer2 MAC DL Throughput [Mbps]|"
    + "|".join(f"Measurement PCell Neighbor Cell Top Set(Cell Level) Top {k} PCI" for k in range(1, 6)) + "|"
    + "|".join(f"Measurement PCell Neighbor Cell Top Set(Cell Level) Top {k} Filtered Tx BRSRP [dBm]" for k in range(1, 6)) + "|"
    "5G KPI PCell Layer1 DL RB Num (Including 0)"
)
FAKE_QUESTION = "\n".join([
    "User plane drive test data as follows:",
    "",
    DRIVE_HEADER,
    "2025-05-07 15:23:52|128.1880|32.5790|20|100|-80.0|10.0|900.0|200|-|-|-|-|-90.0|-|-|-|-|200.0",
    "2025-05-07 15:23:53|128.1881|32.5790|55|100|-85.0|5.0|400.0|200|-|-|-|-|-88.0|-|-|-|-|100.0",
    "",
    "Engeneering parameters data as follows:",
    "",
    "gNodeB ID|Cell ID|Longitude|Latitude|Mechanical Azimuth|Mechanical Downtilt|Digital Tilt|"
    "Digital Azimuth|Beam Scenario|Height|PCI|TxRx Mode|Max Transmit Power|Antenna Model",
    "0001|1|128.1880|32.5800|0|6|255|0|DEFAULT|30.0|100|64T64R|34.9|NR AAU 2",
    "0002|2|128.1900|32.5790|0|4|4|0|SCENARIO_9|25.0|200|64T64R|34.9|NR AAU 2",
])


# La valeur 255 d'inclinaison numerique veut dire "6 degres par defaut"
def test_total_downtilt_default_value():
    antenna = {"Mechanical Downtilt": "6", "Digital Tilt": "255"}
    assert total_downtilt(antenna) == 12


# Largeur du faisceau selon le Beam Scenario (regles donnees dans les questions)
def test_vertical_beamwidth():
    assert vertical_beamwidth({"Beam Scenario": "DEFAULT"}) == 6
    assert vertical_beamwidth({"Beam Scenario": "SCENARIO_9"}) == 12
    assert vertical_beamwidth({"Beam Scenario": "SCENARIO_12"}) == 25


# 0,01 degre de latitude fait environ 1,1 km
def test_distance_km():
    assert abs(distance_km(128.0, 32.0, 128.0, 32.01) - 1.1057) < 0.001


# Le tableau de mesures doit donner 2 lignes, avec les bonnes valeurs
def test_read_table():
    measures = read_table(FAKE_QUESTION, "Timestamp")
    antennas = read_table(FAKE_QUESTION, "gNodeB ID")
    assert len(measures) == 2
    assert len(antennas) == 2
    assert measures[1]["GPS Speed (km/h)"] == "55"


# Les chiffres calcules : la vitesse max et les RB des moments lents
def test_compute_features():
    features = compute_features(FAKE_QUESTION)
    assert features[0] == 55     # vitesse max
    assert features[1] == 100    # RB moyens quand le debit est sous 600 Mbps
