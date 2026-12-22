# Etape 2 du projet : un modele de machine learning classique (pas de LLM).
# Idee : chaque cause de panne se lit dans les tableaux de mesures.
# On calcule quelques chiffres par question (vitesse, distance, etc.),
# puis une foret aleatoire apprend a reconnaitre la cause a partir de ces chiffres.

import json
import math
import time
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Noms des colonnes du tableau de mesures (on les ecrit une seule fois ici)
THROUGHPUT = "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
SERVING_PCI = "5G KPI PCell RF Serving PCI"
SERVING_RSRP = "5G KPI PCell RF Serving SS-RSRP [dBm]"
SPEED = "GPS Speed (km/h)"
RESOURCE_BLOCKS = "5G KPI PCell Layer1 DL RB Num (Including 0)"
NEIGHBOR_PCI = "Measurement PCell Neighbor Cell Top Set(Cell Level) Top {} PCI"
NEIGHBOR_RSRP = "Measurement PCell Neighbor Cell Top Set(Cell Level) Top {} Filtered Tx BRSRP [dBm]"


# Lire un tableau "a|b|c" dans le texte de la question et le transformer en liste de dictionnaires
def read_table(question, first_column_name):
    lines = question.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(first_column_name + "|"))
    column_names = lines[start].split("|")
    table = []
    for line in lines[start + 1:]:
        if "|" not in line:
            break
        table.append(dict(zip(column_names, line.split("|"))))
    return table


# Convertir un texte en nombre ("-" veut dire "pas de valeur")
def to_number(text):
    if text == "-":
        return None
    return float(text)


# Distance en kilometres entre deux points GPS (approximation suffisante a cette echelle)
def distance_km(lon1, lat1, lon2, lat2):
    dx = (lon2 - lon1) * 111.32 * math.cos(math.radians(lat1))
    dy = (lat2 - lat1) * 110.57
    return math.hypot(dx, dy)


# Distance entre une antenne et la voiture a un instant donne
def antenna_to_car_km(antenna, measure):
    return distance_km(float(antenna["Longitude"]), float(antenna["Latitude"]),
                       float(measure["Longitude"]), float(measure["Latitude"]))


# Angle d'inclinaison total d'une antenne (255 veut dire la valeur par defaut : 6 degres)
def total_downtilt(antenna):
    digital_tilt = float(antenna["Digital Tilt"])
    if digital_tilt == 255:
        digital_tilt = 6
    return float(antenna["Mechanical Downtilt"]) + digital_tilt


# Largeur verticale du faisceau selon le "Beam Scenario" (regles donnees dans la question)
def vertical_beamwidth(antenna):
    scenario = antenna["Beam Scenario"]
    if not scenario.startswith("SCENARIO_"):
        return 6
    number = int(scenario.split("_")[1])
    if number <= 5:
        return 6
    if number <= 11:
        return 12
    return 25


# Distance ou le centre du faisceau touche le sol (une antenne tres inclinee "vise" tres pres)
def beam_center_reach_km(antenna):
    tilt = total_downtilt(antenna)
    if tilt <= 0:
        return 10
    return float(antenna["Height"]) / math.tan(math.radians(tilt)) / 1000


# Jusqu'ou le faisceau touche le sol, moins la distance de la voiture (negatif = voiture hors du faisceau)
def beam_reach_margin_km(antenna, measure):
    lower_edge_angle = total_downtilt(antenna) - vertical_beamwidth(antenna) / 2
    if lower_edge_angle <= 0:
        return 10
    reach_km = float(antenna["Height"]) / math.tan(math.radians(lower_edge_angle)) / 1000
    return reach_km - antenna_to_car_km(antenna, measure)


# Calculer les chiffres qui decrivent une question (un chiffre par indice de cause)
def compute_features(question):
    measures = read_table(question, "Timestamp")
    antennas = {int(a["PCI"]): a for a in read_table(question, "gNodeB ID")}

    # On regarde surtout les secondes ou le debit tombe sous 600 Mbps
    slow_measures = [m for m in measures if float(m[THROUGHPUT]) < 600] or measures

    # Debit moyen obtenu quand chaque antenne sert la voiture
    throughput_by_pci = {}
    for m in measures:
        throughput_by_pci.setdefault(int(m[SERVING_PCI]), []).append(float(m[THROUGHPUT]))

    # C5 : nombre de changements d'antenne (handovers)
    pcis = [int(m[SERVING_PCI]) for m in measures]
    handover_count = sum(1 for before, after in zip(pcis, pcis[1:]) if before != after)

    # Indices calcules seconde par seconde pendant les moments lents
    distances, reach_margins, downtilts, beyond_center, same_pci_mod30 = [], [], [], [], []
    strong_far_neighbors, strong_same_site_neighbors = [], []
    neighbor_gaps, best_neighbor_throughputs = [], []

    for m in slow_measures:
        serving_pci = int(m[SERVING_PCI])
        serving_rsrp = float(m[SERVING_RSRP])
        serving_antenna = antennas.get(serving_pci)

        # C2 et C1 : distance de l'antenne et portee de son faisceau
        if serving_antenna:
            distances.append(antenna_to_car_km(serving_antenna, m))
            reach_margins.append(beam_reach_margin_km(serving_antenna, m))
            downtilts.append(total_downtilt(serving_antenna))
            beyond_center.append(antenna_to_car_km(serving_antenna, m) > beam_center_reach_km(serving_antenna))

        # Liste des voisins mesures a cette seconde : (PCI, puissance)
        neighbors = []
        for k in range(1, 6):
            if m[NEIGHBOR_PCI.format(k)] != "-":
                neighbors.append((int(m[NEIGHBOR_PCI.format(k)]), to_number(m[NEIGHBOR_RSRP.format(k)])))

        # C6 : un voisin a-t-il le meme PCI modulo 30 que l'antenne qui sert ?
        same_pci_mod30.append(any(pci != serving_pci and pci % 30 == serving_pci % 30 for pci, _ in neighbors))

        # C3 et C4 : voisins presque aussi forts (moins de 3 dB d'ecart), sur le meme site ou ailleurs
        far_count, same_site_count = 0, 0
        for pci, rsrp in neighbors:
            neighbor_antenna = antennas.get(pci)
            if rsrp is None or rsrp <= serving_rsrp - 3 or not serving_antenna or not neighbor_antenna:
                continue
            if neighbor_antenna["gNodeB ID"] == serving_antenna["gNodeB ID"]:
                same_site_count += 1
            else:
                far_count += 1
        strong_far_neighbors.append(far_count)
        strong_same_site_neighbors.append(same_site_count)

        # C3 : ecart de puissance avec le meilleur voisin, et debit qu'offrent les voisins
        neighbor_gaps.append(neighbors[0][1] - serving_rsrp if neighbors and neighbors[0][1] is not None else -30)
        other_throughputs = [sum(throughput_by_pci[pci]) / len(throughput_by_pci[pci])
                             for pci, _ in neighbors if pci in throughput_by_pci and pci != serving_pci]
        best_neighbor_throughputs.append(max(other_throughputs) if other_throughputs else 0)

    def average(values):
        return sum(values) / len(values) if values else 0

    return [
        max(float(m[SPEED]) for m in measures),                      # C7 : vitesse max
        average([float(m[RESOURCE_BLOCKS]) for m in slow_measures]),  # C8 : RB moyens
        max(distances) if distances else 0,                          # C2 : distance max
        average(reach_margins),                                      # C1 : portee du faisceau
        min(reach_margins) if reach_margins else 0,                  # C1 : pire portee
        average(downtilts),                                          # C1 : inclinaison de l'antenne
        average(beyond_center),                                      # C1 : voiture plus loin que le centre du faisceau
        average([float(m[SERVING_RSRP]) for m in slow_measures]),    # C1 : force du signal
        handover_count,                                              # C5 : handovers
        average(same_pci_mod30),                                     # C6 : meme PCI mod 30
        average(strong_far_neighbors),                               # C4 : voisins forts ailleurs
        average(strong_same_site_neighbors),                         # C3 : voisins forts sur le site
        average(neighbor_gaps),                                      # C3 : ecart moyen avec le meilleur voisin
        max(neighbor_gaps),                                          # C3 : plus grand ecart avec le meilleur voisin
        average(best_neighbor_throughputs),                          # C3 : debit des voisins
    ]


# Charger un fichier de donnees et le transformer en (chiffres, bonnes reponses)
def load_split(file_path):
    with open(file_path, encoding="utf-8") as json_file:
        rows = json.load(json_file)
    features = [compute_features(row["question"]) for row in rows]
    answers = [row["answer"] for row in rows]
    return features, answers


# Programme principal : entrainer, tester et afficher les resultats
def main():
    # Preparer les donnees d'entrainement et de test
    train_features, train_answers = load_split("data/train.json")
    test_features, test_answers = load_split("data/test.json")

    # Entrainer la foret aleatoire (500 arbres de decision qui votent)
    start = time.time()
    model = RandomForestClassifier(n_estimators=500, random_state=0)
    model.fit(train_features, train_answers)
    print(f"Entrainement : {time.time() - start:.1f} secondes")

    # Predire les 864 questions de test et mesurer le taux de bonnes reponses
    start = time.time()
    predictions = model.predict(test_features)
    print(f"Prediction des {len(test_answers)} questions : {time.time() - start:.2f} secondes")
    print(f"Precision sur le test : {accuracy_score(test_answers, predictions) * 100:.2f} %")

    # Comparaison avec les scores publies (TeleLogs, test pass@1)
    print("\nReferences publiees :")
    print("  Qwen3-32B (LLM generaliste)        : 33.77 %")
    print("  Qwen2.5-RCA-32B (Huawei, fine-tune) : 95.86 %")
    print("  OTel-LLM-8.3B (AT&T, classifieur)   : environ 99 %")

    # Matrice de confusion : ligne = vraie cause, colonne = cause predite
    labels = [f"C{i}" for i in range(1, 9)]
    print("\nMatrice de confusion (lignes = vraie cause, colonnes = prediction) :")
    print("      " + "  ".join(f"{label:>4}" for label in labels))
    for label, row in zip(labels, confusion_matrix(test_answers, predictions, labels=labels)):
        print(f"{label:>4}  " + "  ".join(f"{count:>4}" for count in row))

    # Lister les erreurs, pour savoir ou le modele se trompe
    errors = Counter((true, predicted) for true, predicted in zip(test_answers, predictions) if true != predicted)
    print("\nErreurs les plus frequentes (vraie cause -> prediction) :")
    for (true, predicted), count in errors.most_common():
        print(f"  {true} -> {predicted} : {count} fois")


# Lancer le programme principal seulement quand on execute ce fichier directement
# (pas quand les tests importent ses fonctions)
if __name__ == "__main__":
    main()
