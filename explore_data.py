# Etape 1 du projet : comprendre les donnees TeleLogs.
# Ce script ne fait aucun modele. Il affiche seulement ce qu'il y a dans les donnees.
# Les fichiers train.json et test.json doivent etre dans le dossier "data".

import json
from collections import Counter


# Ouvrir un fichier JSON et renvoyer la liste des lignes (chaque ligne = une question + une reponse)
def load_split(file_path):
    with open(file_path, encoding="utf-8") as json_file:
        return json.load(json_file)


# Charger les deux parties : "train" pour entrainer, "test" pour verifier
dataset = {
    "train": load_split("data/train.json"),
    "test": load_split("data/test.json"),
}

# Afficher la taille de chaque partie et le nom des colonnes
print("Parties du jeu de donnees :")
for split_name, rows in dataset.items():
    print(f"  {split_name} : {len(rows)} lignes, colonnes : {list(rows[0].keys())}")

# Prendre la premiere ligne de "train" pour la regarder en entier
first_row = dataset["train"][0]

# Afficher la question complete et sa bonne reponse
print("\n========== EXEMPLE DE QUESTION ==========")
print(first_row["question"])
print("\n========== BONNE REPONSE ==========")
print(first_row["answer"])

# Enregistrer cet exemple dans un fichier texte, pour pouvoir le relire tranquillement
with open("exemple_question.txt", "w", encoding="utf-8") as output_file:
    output_file.write(first_row["question"])
    output_file.write("\n\nBONNE REPONSE : " + str(first_row["answer"]))

# Compter combien de fois chaque reponse (C1 a C8) apparait dans chaque partie
print("\n========== REPARTITION DES REPONSES ==========")
for split_name, rows in dataset.items():
    answer_counts = Counter(row["answer"] for row in rows)
    print(f"{split_name} : {dict(sorted(answer_counts.items()))}")

# Mesurer la longueur des questions (en nombre de caracteres)
print("\n========== LONGUEUR DES QUESTIONS ==========")
for split_name, rows in dataset.items():
    lengths = [len(row["question"]) for row in rows]
    average_length = sum(lengths) // len(lengths)
    print(f"{split_name} : min {min(lengths)}, moyenne {average_length}, max {max(lengths)} caracteres")
