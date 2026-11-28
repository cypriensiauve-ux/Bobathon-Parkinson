# Bobathon ESILV – Probabl x IBM : soumission finale (équipe mobutu)

## Résultat
- Classement privé (officiel) : **3e**, RMSE **2,003**
- Score public : 2,264
- Équipe Kaggle : mobutu (21 soumissions)

## Soumission désignée (Kaggle)
- Fichier : `bob_06_final.csv` (copie dans ce dossier)
- Soumise par : grégory anamoutou, le 14/10/2026
- Sélectionnée pour le score final : oui (1/1)
- Description Kaggle : https://skore.probabl.ai/mobutu/bobathon-esilv/estimators/82325
- Empreinte SHA-256 du CSV :
  `5aab8833bfb2e880e2343da5c2efa23929195c4e9eb479c33d29e3ca1c0e114e`
- Format : en-tête `Index,target`, 11 013 lignes (une par visite de X_test.csv)

## EstimatorReport (Skore Hub)
- Workspace / projet : mobutu / bobathon-esilv
- Clé du rapport : `bob_06_final`
- Créé le : 14/10/2026 à 10:30 (heure affichée par Skore Hub ; dans la fenêtre 08:15–12:00)
- Auteur : gregosanamou…l.com (compte de Grégory)
- Learner : `TrajectoryRegressor`

## Script source (écrit par Bob)
- Fichier : `bob_pipeline.py` (copie dans ce dossier), `RUN_NAME = "bob_06_final"`
- Empreinte SHA-256 :
  `92c677bcaafb9e25e8d0a7efe54fe5499d0f41c1078126f3e67ac6623de9bb22`
- Modèle : `TrajectoryRegressor` = correction des biais par évaluateur (facteurs affinés
  une seconde fois dans `fit`) + features de réponse au traitement / trajectoire patient /
  modèle bayésien, puis 5 HistGradientBoosting (seeds 0–4) × 0,6 + ExtraTrees × 0,4,
  lissage par patient, prédictions bornées à [0, 132]
- Rapport skore : pli 1 d'un GroupKFold(5) sur `patient_id` (8 918 visites de validation)
- Seeds fixées : HGB 0–4, ExtraTrees 0, tirages bayésiens 12345

## Reproduire le CSV
Depuis la racine du projet (données dans `data/` : X_train.csv, y_train.csv,
X_test.csv, sample_submission.csv), avec le Python du `.venv` du projet :

    python bobathon_archive/bob_pipeline.py --no-cv --no-skore

(sur la machine d'origine : `.venv\Scripts\python.exe scripts\bob_pipeline.py --no-cv --no-skore`)

- `--no-skore` : évite de renvoyer un rapport sur Skore Hub sous la même clé
- `--no-cv` : saute la validation croisée, qui n'intervient pas dans le CSV
- Sortie : `submissions/bob_06_final.csv` (écrase un fichier du même nom s'il existe)

## Test de reproduction n°1 (15/10/2026, MacBook Air de Cyprien, terminal Bob)
- Environnement : macOS arm64, Python 3.13 (.venv), numpy 2.5.3, pandas 3.0.6,
  scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, skore 0.26.0
- Sortie : 11 013 lignes, mean = 36,760, min = 0,000, max = 95,883
- Empreinte : `d0fe1b2385da3c654e2f39ea58b545d14aa2a9dbc4abe3ba203fba1ed647439c`
  → différente du CSV soumis (pas identique octet pour octet)
- Comparaison valeur par valeur avec le CSV soumis :
  corrélation 0,99998 ; écart moyen 0,07 ; écart-type entre fichiers (RMSE) 0,11 ;
  99,6 % des visites à moins de 0,5 point ; écart max 1,51
- Interprétation : même modèle. numpy, pandas, scikit-learn et scipy sont dans les mêmes
  versions que sur la machine d'origine ; les écarts viennent donc de la plateforme
  (macOS arm64 et Python 3.13, contre Windows et Python 3.12.10 à l'origine).
  Sur la machine d'origine, la reproduction est exacte (test n°2)

## Machine d'origine (PC Windows de l'ami, C:\Users\admin-30343\bobathon-esilv)
- `scripts\bob_pipeline.py` modifié pour la dernière fois le 14/10/2026 à 09:54:16,
  donc AVANT la création du rapport (10:30) : script non retouché après la soumission
- `submissions\bob_06_final.csv` sur ce PC : SHA-256 `5AAB8833…0E114E`,
  identique au CSV soumis sur Kaggle
- Le CSV soumis a des fins de ligne Windows (CRLF) : il a été écrit sous Windows,
  ce qui est cohérent avec ce PC

## Test de reproduction n°2 (15/10/2026, machine d'origine Windows, .venv du projet)
- Commande : `.venv\Scripts\python.exe scripts\bob_pipeline.py --no-cv --no-skore`
- Environnement : scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1
  (Python 3.12.10 d'après l'historique Bob du 14/10)
- Sortie : 11 013 lignes, mean = 36,756, min = 0,000, max = 96,630
  (identiques au CSV soumis : mean 36,756, max 96,630)
- Empreinte : `48DF0986CBF9A11B9D8EC8FD576A684EC5B7A4924DCF3A95882F6B073FEEDB64`
  → différente de l'original (`5AAB8833…`) à cause des dernières décimales
- Comparaison valeur par valeur avec le CSV soumis :
  Index identiques ; écart max 3,6e-14 ; écart moyen 1,1e-15 ;
  84,85 % des valeurs strictement identiques
- **Conclusion : reproduction VALIDÉE.** Les seules différences (≤ 4e-14) sont du
  bruit d'arrondi des calculs en virgule flottante, sans effet sur le score

## Historique Bob (exports dans `bob_history/`, clé API Skore masquée)
Workspace Bob : `c:\Users\admin-30343\bobathon-esilv` (PC Windows de l'ami), 14/10/2026, heure de Paris.
Heures tirées de l'horodatage interne de chaque message. Dans la discussion 1, les messages
d'avant 08:37 portent aussi une date d'enregistrement groupée à 08:37:19.
- `discussion_1_BOB.json` (tâche 6c380ff8…, créée à 08:03) : 08:06 → 09:40
  - 08:11 : Bob crée `scripts/bob_pipeline.py` (write_file)
  - 08:17 → 09:40 : Bob fait évoluer le fichier étape par étape (correction des évaluateurs,
    états de réponse au traitement, features de trajectoire, features bayésiennes,
    vectorisation numpy), avec apply_diff / insert_content / write_file et des
    commandes PowerShell qu'il lance lui-même
- `discussion_2_BOB.json` (tâche 0b4d468b…) : 09:44 → 09:54
  - 09:46 → 09:47 : Bob applique 4 changements (constantes, Z2, hyperparamètres, ExtraTrees + mélange)
  - 09:53 : consigne finale « RUN_NAME = "bob_06_final" » + affinage du facteur évaluateur
  - 09:54:17 : Bob applique la modification (apply_diff), cohérent avec la date du fichier (09:54:16)
- Lancement : par l'équipe, dans le terminal intégré de Bob IDE (déclaré par l'équipe), avec la
  commande indiquée par Bob dans la discussion 1 : `.venv\Scripts\python.exe scripts/bob_pipeline.py`.
  Options exactes non enregistrées ; le rapport skore a bien été envoyé (créé à 10:30).
  L'équipe lançait elle-même les scripts plutôt que via l'agent, pour économiser les tokens et donc les
  Bob Coins (chaque commande lancée par l'agent et chaque lecture de ses longs logs en consomment)
- Les exports d'origine (non masqués) restent sur le PC de l'ami : ne pas les partager tels quels

## État du dossier
- [x] Script source écrit par Bob
- [x] Machine d'origine identifiée (PC Windows de l'ami)
- [x] Test de reproduction sur la machine d'origine : validé (écart max 3,6e-14)
- [x] Historique Bob du 14/10 archivé (2 conversations)

Rangement facultatif hors dossier : sur le PC Windows, remettre `bob_06_final_ORIGINAL.csv`
sous le nom `submissions\bob_06_final.csv` (la reproduction l'a remplacé)
