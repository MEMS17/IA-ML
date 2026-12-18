# Intelligence artificielle et machine learning

Ce cours présente les étapes d’un projet de machine learning, de la formulation du problème à l’évaluation du modèle. Chaque partie se termine par un exercice et un QCM pour vérifier ta compréhension.

## Sommaire

- [Partie 1.1 • Du problème au premier modèle](#partie-11--du-problème-au-premier-modèle)
  - [IA, ML et deep learning](#1-comment-une-machine-apprend-elle)
  - [Données, tâches et apprentissage](#2-que-donne-t-on-au-modèle)
  - [Pipeline et préparation](#4-comment-organiser-un-projet)
  - [Choix du modèle](#5-quel-modèle-essayer)
  - [Évaluation](#6-comment-savoir-si-le-modèle-est-utile)
  - [TP sur les SMS](#7-tp--détecter-les-sms-indésirables)
  - [QCM](#qcm-11)
- [Partie 1.2 • Construire et interpréter un pipeline](#partie-12--construire-et-interpréter-un-pipeline)
  - [QCM 1.2](#qcm-12)
- [Partie 2.1 • Des groupes de données aux réseaux de neurones](#partie-21--des-groupes-de-données-aux-réseaux-de-neurones)
  - [2.1.5 Du neurone au MLP](#215-du-neurone-au-mlp)
  - [2.1.7 Du pixel à la décision avec un CNN](#217-du-pixel-à-la-décision-avec-un-cnn)
  - [QCM 2.1](#qcm-21)
- [Partie 2.2 • Choisir et comparer deux architectures](#partie-22--choisir-et-comparer-deux-architectures)
  - [2.2.6 Présenter une comparaison de modèles en images](#226-présenter-une-comparaison-de-modèles-en-images)
  - [QCM 2.2](#qcm-22)
- [Partie 3.1 • Des séquences aux Transformers](#partie-31--des-séquences-aux-transformers)
  - [3.1.2 Pourquoi l’ordre change le problème](#312-pourquoi-lordre-change-le-problème)
  - [3.1.3 RNN simple, LSTM, GRU et bidirectionnel](#313-rnn-simple-lstm-gru-et-bidirectionnel)
  - [3.1.5 Le mécanisme d’attention](#315-le-mécanisme-dattention)
  - [3.1.6 Encodeur, décodeur ou les deux](#316-encodeur-décodeur-ou-les-deux)
  - [3.1.7 Utiliser un modèle avec Hugging Face](#317-utiliser-un-modèle-avec-hugging-face)
  - [3.1.8 Évaluer les résultats et préparer la démonstration](#318-évaluer-les-résultats-et-préparer-la-démonstration)
  - [QCM 3.1](#qcm-31)
- [Partie 3.2 • Automatiser les essais et les suivre avec MLflow](#partie-32--automatiser-les-essais-et-les-suivre-avec-mlflow)
  - [3.2.3 Choisir une stratégie selon le budget](#323-choisir-une-stratégie-selon-le-budget)
  - [3.2.4 Retrouver un résultat avec MLflow](#324-retrouver-un-résultat-avec-mlflow)
  - [3.2.5 Du script Python au modèle enregistré](#325-du-script-python-au-modèle-enregistré)
  - [3.2.6 Place de MLflow dans un projet de données](#326-place-de-mlflow-dans-un-projet-de-données)
  - [QCM 3.2](#qcm-32)
- [Partie 4.1 • Choisir et évaluer une solution IA](#partie-41--choisir-et-évaluer-une-solution-ia)
  - [4.1.1 Cadrer le projet avant de choisir un modèle](#411-cadrer-le-projet-avant-de-choisir-un-modèle)
  - [4.1.3 Comparer une baseline et un Transformer](#413-comparer-une-baseline-et-un-transformer)
  - [4.1.4 Classes fixes, zero-shot et fine-tuning](#414-classes-fixes-zero-shot-et-fine-tuning)
  - [4.1.6 Générer, traduire et transcrire](#416-générer-traduire-et-transcrire)
  - [4.1.7 Du document à la réponse avec le RAG](#417-du-document-à-la-réponse-avec-le-rag)
  - [4.1.8 De l’entraînement au suivi avec MLflow](#418-de-lentraînement-au-suivi-avec-mlflow)
  - [QCM 4.1](#qcm-41)
- [Partie 4.2 • Comprendre et comparer les classifieurs](#partie-42--comprendre-et-comparer-les-classifieurs)
  - [4.2.4 Du réglage au modèle sauvegardé](#424-du-réglage-au-modèle-sauvegardé)
  - [QCM 4.2](#qcm-42)
- [Partie 4.3 • Découvrir des associations et segmenter les clients](#partie-43--découvrir-des-associations-et-segmenter-les-clients)
  - [4.3.2 Lire une règle avec trois indicateurs](#432-lire-une-règle-avec-trois-indicateurs)
  - [4.3.4 Deux pipelines pour une campagne bancaire](#434-deux-pipelines-pour-une-campagne-bancaire)
  - [QCM 4.3](#qcm-43)

## Partie 1.1 • Du problème au premier modèle

Imagine que ton téléphone reçoive le SMS « Bravo, tu as gagné un cadeau ! ». Faut-il le ranger dans les indésirables ? Et si c’est un ami qui t’annonce le résultat d’un concours ?

À la fin de cette partie, tu sauras expliquer ce qu’un modèle peut apprendre à partir d’anciens SMS, comment le tester et pourquoi un score de 95 % peut cacher un échec complet.

### 1. Comment une machine apprend-elle

Un **système à règles** applique des consignes écrites à l’avance. Par exemple, « si le message contient *cadeau*, le bloquer ». On voit déjà le problème avec « Merci pour ton cadeau ».

En **machine learning** (ML, apprentissage automatique), on fournit des exemples. Un algorithme cherche des régularités utiles pour résoudre une tâche. Le résultat de cet apprentissage est un **modèle**.

```text
Entraînement
Anciens SMS + réponses connues ──► algorithme ──► modèle entraîné
                                                       │
Prédiction (inférence)                                 ▼
Nouveau SMS ──────────────────────────────────────► modèle ──► spam ?
```

Le modèle peut apprendre que « cadeau » associé à « cliquez » est plus suspect que « cadeau » associé à « merci ». Il peut aussi se tromper. **Généraliser**, c’est réussir sur des exemples encore jamais vus.

```text
Intelligence artificielle (IA)
├── Systèmes à règles, recherche de solutions…
└── Machine learning (ML)
    ├── Méthodes classiques, par exemple les arbres de décision
    └── Deep learning (DL), réseaux de neurones profonds
```

L’**IA** regroupe les techniques permettant à une machine de réaliser des tâches comme reconnaître, raisonner ou planifier. Le **deep learning** apprend des représentations en plusieurs couches. Dans une image, certaines couches peuvent repérer des contours, d’autres des formes puis des parties d’objets.

Dans un réseau de neurones, trois mots reviennent souvent.

- L’**architecture** décrit la façon dont les couches sont reliées.
- L’**algorithme d’apprentissage** indique comment ajuster les paramètres pour réduire les erreurs.
- Les **paramètres** sont les valeurs apprises, comme les poids des connexions. Deux réseaux de même architecture entraînés sur des exemples différents peuvent donner des réponses différentes.

### 2. Que donne-t-on au modèle

Un **jeu de données** (*dataset*) rassemble des exemples. Voici trois observations fictives.

| Message | Longueur en mots | Réponse connue |
|---|---:|---|
| On mange ensemble demain ? | 4 | normal |
| Cliquez pour gagner un cadeau | 5 | spam |
| Merci pour ton cadeau | 4 | normal |

- Une **observation** correspond ici à une ligne, donc à un SMS.
- **X** désigne les entrées disponibles au moment de la prédiction. On peut transformer le texte en caractéristiques (*features*) comme la longueur ou la présence de certains mots.
- **y** désigne la cible qu’on veut prédire. En classification, chaque réponse connue est une **étiquette** (*label*). Ici, les classes sont *spam* et *normal*, souvent appelé *ham*.
- **ŷ**, à lire « y chapeau », désigne la prédiction. On la compare à y pour mesurer l’erreur.

#### Les grandes familles de données

| Données | Exemple | Ce qui compte |
|---|---|---|
| Tabulaires | Surface, ville, prix d’un logement | Sens, unités et relations entre colonnes |
| Textuelles | SMS, articles | Mots, ordre, contexte et négation |
| Visuelles | Photos, vidéos | Position des objets, formes et mouvement |
| Signaux | Voix, vibrations | Amplitude, fréquences et évolution |
| Séries temporelles | Ventes par jour | Ordre des dates, tendance et saisonnalité |

Ces familles se recoupent. Un enregistrement audio est aussi une série de mesures dans le temps. Un **graphe** représente des relations, par exemple des intersections (sommets) reliées par des routes (arêtes).

Le **NLP** ou **TAL** traite le langage. La **vision par ordinateur** analyse les images et les vidéos. Un système **multimodal** combine plusieurs formes d’information, par exemple la photo d’un produit et une question écrite sur ce produit.

### 3. Que veut-on obtenir

Garde le même site marchand et change uniquement la question. Tu changes alors de tâche.

| Question | Tâche | Sortie attendue |
|---|---|---|
| Le client va-t-il revenir ? | Classification | Une classe, oui ou non |
| Combien va-t-il dépenser ? | Régression | Une quantité, par exemple 42 € |
| Quels clients se ressemblent ? | Clustering ou regroupement | Des groupes à interpréter |
| Quels articles sont souvent achetés ensemble ? | Règles d’association | Une relation fréquente entre achats |
| Quelle commande paraît inhabituelle ? | Détection d’anomalies | Un score ou une alerte |
| Quel produit proposer ? | Recommandation | Une liste ordonnée |
| Comment visualiser 80 caractéristiques sur un plan ? | Réduction de dimension | Deux coordonnées par client |
| Comment rédiger une fiche produit ? | Génération | Un nouveau texte |

**Astuce.** Un nombre peut être une catégorie. Prédire un code postal parmi plusieurs codes connus relève de la classification. Prédire une distance en kilomètres relève de la régression.

#### D’où vient le signal pour apprendre ?

```text
Exemples avec la réponse attendue     → supervisé
Exemples sans réponse fournie         → non supervisé
Peu de réponses + beaucoup d’exemples
sans réponse pour la même tâche       → semi-supervisé
Actions suivies de récompenses        → renforcement
```

- **Supervisé.** On montre des fruits avec leur nom. Le modèle apprend à prédire ce nom à partir de la couleur, de la taille et de la forme. Deux classes donnent une classification binaire, trois ou plus une classification multiclasse.
- **Non supervisé.** On fournit uniquement les mesures des fruits. Un regroupement peut séparer les petits fruits des gros. Les groupes obtenus ne correspondent pas forcément aux espèces. C’est à nous de leur donner un sens.
- **Semi-supervisé.** On exploite par exemple 200 SMS étiquetés et 10 000 SMS sans étiquette pour améliorer le même filtre.
- **Renforcement.** Un agent observe une situation, agit et reçoit une récompense. Il apprend une stratégie pour maximiser le cumul des récompenses, par exemple atteindre la sortie d’un labyrinthe en peu de déplacements.

Une tâche peut se résoudre de plusieurs façons. Avec un historique de fraudes confirmées, on peut entraîner un classificateur. Sans étiquettes, on peut repérer les transactions atypiques. Une transaction inhabituelle mérite une vérification, elle ne prouve aucune fraude.

### 4. Comment organiser un projet

Un **pipeline** est une suite d’étapes reproductibles. À l’échelle du projet, on suit le chemin ci-dessous. Dans le code, l’objet `Pipeline` de scikit-learn automatise surtout les transformations et le modèle.

```text
Définir le besoin → collecter et vérifier → réserver le test
                                                  │
                    ┌─────────────────────────────▼──────┐
                    │ Explorer → préparer → entraîner    │
                    │     ▲                       │      │
                    │     └── analyser les erreurs ◄─────┤
                    │          de validation             │
                    └──────────────────┬─────────────────┘
                                       ▼
                       Test final → déploiement → suivi
```

#### Cadrer et explorer

Commence par préciser qui utilisera la réponse, à quel moment et quelle erreur coûte le plus cher. Un filtre qui supprime automatiquement des SMS doit être particulièrement prudent avec les messages légitimes.

Vérifie la provenance des données, leur représentativité, les doublons, les unités et la qualité des étiquettes. Puis explore le jeu d’entraînement avec des statistiques et des graphiques.

| Outil | Question à laquelle il répond |
|---|---|
| Moyenne et médiane | Quelle valeur résume la série ? |
| Variance et écart-type | Les valeurs sont-elles dispersées autour de la moyenne ? |
| Histogramme | Où les valeurs se concentrent-elles ? |
| Nuage de points | Comment le prix évolue-t-il avec la surface ? |
| Corrélation de Pearson | Les deux variables évoluent-elles ensemble de façon linéaire ? |

Pour des salaires de 2 000, 2 100 et 10 000 €, la moyenne vaut 4 700 € et la médiane 2 100 €. Le salaire élevé tire la moyenne vers le haut. La variance mesure une dispersion au carré. Sa racine, l’écart-type, se lit dans l’unité d’origine, ici en euros. Une corrélation faible peut masquer une relation courbe. Une corrélation forte ne démontre pas une cause.

#### Séparer les données

| Ensemble | Rôle | Analogie |
|---|---|---|
| Entraînement (*train*) | Apprendre les paramètres | Exercices avec corrigé |
| Validation | Comparer les réglages et les modèles | Examen blanc |
| Test | Estimer la performance après les choix | Examen final |

On peut réserver 20 % au test et faire une **validation croisée** sur les 80 % restants. Avec cinq blocs, on apprend sur quatre et on valide sur le cinquième, en changeant de bloc à chaque tour. On regarde la moyenne et la variation des scores.

Pour les SMS, une séparation **stratifiée** conserve approximativement les proportions des classes. Évite de répartir des copies du même SMS entre entraînement et test. Pour prévoir des ventes futures, entraîne sur le passé et évalue sur une période plus récente.

> **Fuite de données.** Si tu calcules une moyenne de remplacement sur tout le fichier avant de le découper, le test influence déjà l’apprentissage. Calcule cette moyenne sur l’entraînement de chaque tour, puis réutilise-la telle quelle en validation. Même principe pour le vocabulaire du texte.

#### Préparer sans perdre le sens

**Cas de la piscine.** Dans un fichier immobilier, la superficie de la piscine est vide. Avant de remplacer la valeur, cherche ce que le vide signifie.

```text
Surface de piscine manquante
├── Absence de piscine confirmée → 0 m²
├── Piscine présente, taille inconnue → estimer ou garder la valeur manquante
└── Présence inconnue → vérifier la source et conserver cette incertitude
```

Remplacer tous les vides par la moyenne inventerait des piscines. Supprimer toutes les lignes incomplètes pourrait éliminer la majorité des maisons sans piscine. **Imputer** signifie remplacer une valeur manquante par une estimation. Justifie la méthode et mesure son effet.

| Opération | Exemple et précaution |
|---|---|
| Encodage | Transformer la ville en colonnes oui/non pour éviter un faux ordre entre villes |
| Standardisation | Soustraire la moyenne et diviser par l’écart-type si celui-ci est non nul |
| Mise à l’échelle min-max | Ramener les valeurs d’entraînement entre 0 et 1 avec `(x − min) / (max − min)` si les bornes diffèrent |
| Création de caractéristiques | Calculer l’ancienneté du logement à la date de vente |
| Nettoyage du texte | Tester les minuscules et conserver les indices utiles comme « pas » dans « pas satisfait » |
| Augmentation de données | Ajouter au jeu d’entraînement des variantes plausibles, par exemple un logo légèrement flou ou incliné |

L’échelle compte quand le modèle compare des distances. Une différence de 10 000 € risque de dominer une différence de deux pièces. Les arbres, qui posent des questions sur une variable à la fois, sont généralement moins sensibles à ce problème.

### 5. Quel modèle essayer

Commence par une **référence simple** (*baseline*). Pour les SMS, prédis toujours la classe majoritaire. Pour un prix, essaie la moyenne d’entraînement. Mesure ensuite ce que chaque modèle apporte sur les mêmes données.

| Modèle | Intuition |
|---|---|
| Régression linéaire | Combine les caractéristiques avec des coefficients pour estimer une quantité |
| Régression logistique | Estime une probabilité de classe. Un seuil permet ensuite de décider |
| Naive Bayes multinomial | Compare les indices fournis par les mots pour chaque classe en supposant leur indépendance conditionnelle |
| SVM linéaire, par exemple LinearSVC | Cherche une frontière qui sépare les classes avec une grande marge |
| Arbre de décision | Enchaîne des questions comme « surface supérieure à 60 m² ? » |
| Random Forest | Combine le vote ou la moyenne de nombreux arbres diversifiés |
| Gradient boosting, par exemple XGBoost | Ajoute des arbres successifs qui cherchent à corriger les erreurs précédentes |
| K-means | Regroupe les observations autour de K centres selon leur distance |
| Apriori | Cherche des ensembles d’articles fréquents pour construire des règles d’association |

Pour une règle « pommes → poires », regarde quelle part des paniers contient les deux fruits (*support*) et quelle part des acheteurs de pommes prend aussi des poires (*confiance*). Compare cette dernière à la fréquence habituelle d’achat des poires. Si tout le monde achète déjà des poires, la règle apporte peu.

Un **hyperparamètre** est un réglage choisi avant l’apprentissage, comme la profondeur maximale d’un arbre. Une **recherche sur grille** (*GridSearchCV*) teste les combinaisons proposées par validation croisée. Son résultat dépend des candidats et de la métrique choisis.

#### Quand on passe aux réseaux de neurones

| Architecture | Idée à retenir |
|---|---|
| MLP, perceptron multicouche | Plusieurs couches combinent les caractéristiques d’entrée |
| CNN, réseau convolutif | Des filtres repèrent des motifs locaux dans une image |
| RNN, réseau récurrent | Un état transmet de l’information d’une étape de la séquence à la suivante |
| LSTM | Des mécanismes de contrôle aident le réseau récurrent à retenir ou oublier de l’information |
| Transformer | L’attention relie les éléments pertinents du contexte, même éloignés |

Un **LLM** est un grand modèle de langage. Pour générer du texte, un modèle autorégressif découpe le contexte en unités appelées **tokens** (mots, fragments de mots ou ponctuation), estime les probabilités du prochain token, en choisit un et recommence. La prédiction répétée permet donc de générer une suite. Plusieurs architectures peuvent générer du contenu.

En vision, **classifier** indique ce que montre l’image. **Détecter** localise aussi chaque objet dans un cadre, comme avec YOLO. **Segmenter** attribue une catégorie aux pixels. Un **ViT** (*Vision Transformer*) traite l’image comme une suite de petites zones.

L’**apprentissage par transfert** réutilise un modèle préentraîné. Pour reconnaître des logos, on peut geler les couches existantes (leurs poids restent fixes) et entraîner une nouvelle couche de sortie. On peut ensuite ajuster une partie ou l’ensemble des poids préentraînés sur ses images. C’est le **fine-tuning**. Le volume de données, le temps de calcul, la mémoire et le matériel disponible, notamment le GPU, orientent ce choix.

### 6. Comment savoir si le modèle est utile

#### Classification et matrice de confusion

Sur 100 SMS, 95 sont normaux. Répondre toujours « normal » donne **95 % d’exactitude et zéro spam détecté**. Pour comprendre les erreurs, désignons *spam* comme classe positive et observons un autre filtre.

| Réalité ↓ / Prédiction → | Spam | Normal |
|---|---:|---:|
| Spam | 4 vrais positifs (VP) | 1 faux négatif (FN) |
| Normal | 2 faux positifs (FP) | 93 vrais négatifs (VN) |

| Mesure | Question | Calcul |
|---|---|---|
| Exactitude (*accuracy*) | Quelle part de toutes les décisions est correcte ? | (4 + 93) / 100 = 97 % |
| Précision | Parmi les SMS bloqués, combien sont des spams ? | VP / (VP + FP) = 4/6 ≈ 67 % |
| Rappel (*recall*) | Parmi les vrais spams, combien ont été bloqués ? | VP / (VP + FN) = 4/5 = 80 % |
| F1 | Quel compromis entre précision et rappel ? | 2 VP / (2 VP + FP + FN) = 8/11 ≈ 73 % |

**Mémo.** La précision part des alertes émises. Le rappel part des cas réels. Le *support* d’une classe dans un rapport de classification correspond au nombre d’exemples réels de cette classe, ici 5 pour le spam.

Si on baisse le seuil de blocage, on attrape généralement davantage de spams, au risque de bloquer plus de messages légitimes. La courbe **ROC** montre le rappel en fonction du taux de faux positifs, FP / (FP + VN), selon le seuil. Pour une classe rare, examine aussi la courbe précision-rappel.

#### Régression et taille des erreurs

Deux logements se vendent 200 et 300 milliers d’euros. Le modèle prédit 210 et 280. Les **résidus** (réel − prédit) valent −10 et +20. Leur signe indique une surestimation puis une sous-estimation.

| Mesure | Calcul | Lecture |
|---|---|---|
| MAE, erreur absolue moyenne | (10 + 20) / 2 = 15 | Écart moyen de 15 000 € |
| MSE, erreur quadratique moyenne | (10² + 20²) / 2 = 250 | Les grosses erreurs pèsent davantage |
| RMSE, racine de la MSE | √250 ≈ 15,81 | Retour à l’unité initiale, environ 15 811 € |
| R², coefficient de détermination | 1 − (10² + 20²) / (50² + 50²) = 0,90 | Réduction de 90 % de la somme des erreurs au carré par rapport à la moyenne des deux prix |

Pourquoi 50 ? La moyenne des prix réels vaut 250. Chaque prix est à 50 de cette moyenne. Un R² de 1 correspond à des prédictions parfaites, 0 à une égalité avec cette référence et une valeur négative à un résultat moins bon. **R² ne donne pas un pourcentage de prédictions correctes.**

#### Diagnostiquer et suivre

- **Sous-apprentissage.** Les résultats sont faibles même sur l’entraînement. Vérifie les informations disponibles et la capacité du modèle.
- **Surapprentissage.** Le modèle réussit très bien sur l’entraînement et beaucoup moins en validation. Essaie de réduire sa complexité ou d’obtenir des exemples plus variés.
- **Interprétabilité.** Examine des erreurs concrètes et les caractéristiques influentes. Si le prix semble dépendre d’un identifiant, vérifie la collecte. Une importance élevée ne démontre pas un effet causal.

Après le test final, on peut déployer le pipeline derrière une API. Docker regroupe le programme et ses dépendances dans une image. Kubernetes peut gérer l’exécution des conteneurs. Les pratiques de **MLOps** couvrent notamment la reproductibilité, le déploiement et la surveillance.

Si les SMS contiennent davantage de liens, la distribution des entrées change. Si une expression autrefois typique du spam devient courante dans les SMS légitimes, la relation entre le texte et la classe change. C’est une **dérive de concept**. Surveille les erreurs sur des exemples récents étiquetés pour décider quand réentraîner. Un modèle qui répond en temps réel ne met pas forcément ses poids à jour. L’**apprentissage en ligne** consiste à les ajuster progressivement avec les nouvelles données.

### 7. TP • Détecter les SMS indésirables

**Objectif.** Construire dans un notebook un classificateur de SMS et évaluer ses prédictions. Les exemples chiffrés de la section précédente sont fictifs. Le code ci-dessous calculera les scores de ton fichier.

#### Du texte aux nombres

```text
« gagne un cadeau » → TF-IDF → vecteur de nombres → classificateur → spam ou normal
```

**TF** mesure la présence ou la fréquence d’un terme dans un document. **IDF** réduit le poids des termes présents dans beaucoup de documents. Si « un » figure presque partout et « gagne » dans peu de SMS, « gagne » peut recevoir un poids supérieur. C’est ensuite le classificateur qui apprend si cet indice est associé au spam.

Le TF-IDF par mots isolés perd l’ordre des mots. Ajouter des paires consécutives (*bigrammes*) permet de représenter « pas satisfait » comme une unité.

#### Cellule 1 • Lire et vérifier

Il faut Python, pandas, scikit-learn et un fichier `sms.tsv` dans le dossier du notebook. Le format supposé est une étiquette puis une tabulation puis le SMS, sans ligne d’en-tête. Les étiquettes attendues sont `ham` et `spam`. Avec une URL, utilise le lien direct vers les données.

```python
import pandas as pd

df = pd.read_csv("sms.tsv", sep="\t", header=None, names=["label", "message"])
print(df.head())
print(df.isna().sum())
print(df["label"].value_counts(normalize=True))

df = df.dropna(subset=["label", "message"]).drop_duplicates()
assert set(df["label"]) == {"ham", "spam"}
assert df.groupby("message")["label"].nunique().max() == 1, "Étiquettes contradictoires"
```

Ici, on écarte les lignes sans texte ou sans réponse pour cet exercice supervisé. Sur un vrai projet, note combien de lignes disparaissent et vérifie si une classe est davantage touchée.

#### Cellule 2 • Réserver le test

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2,
    stratify=df["label"], random_state=42
)
```

Le nombre 42 fixe le tirage pour retrouver la même séparation à données identiques. Il n’améliore pas le modèle.

#### Cellule 3 • Comparer sur l’entraînement

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, make_scorer

pipeline = Pipeline([
    ("texte", TfidfVectorizer()),
    ("modele", MultinomialNB())
])
grille = {
    "texte__ngram_range": [(1, 1), (1, 2)],
    "modele": [MultinomialNB(), LogisticRegression(max_iter=1000), LinearSVC()]
}
recherche = GridSearchCV(
    pipeline, grille, cv=5,
    scoring=make_scorer(f1_score, pos_label="spam")
)
recherche.fit(X_train, y_train)
print(recherche.best_params_)
print("F1 spam moyen en validation", recherche.best_score_)
```

On compare trois modèles et deux représentations du texte, soit six combinaisons. Avec cinq blocs, cela représente 30 entraînements de validation. Le pipeline recalcule le vocabulaire à chaque tour. La recherche réentraîne ensuite la combinaison retenue sur tout le jeu d’entraînement. Il faut au moins cinq exemples de chaque classe dans ce jeu pour que chaque bloc puisse en contenir.

#### Cellule 4 • Évaluer une fois les choix arrêtés

```python
from sklearn.metrics import classification_report, confusion_matrix

predictions = recherche.predict(X_test)
ordre = ["spam", "ham"]
print(confusion_matrix(y_test, predictions, labels=ordre))
print(classification_report(y_test, predictions, labels=ordre, zero_division=0))
```

La première ligne de la matrice correspond aux vrais spams. La première colonne correspond aux SMS prédits comme spams. Dans le rapport, *macro avg* donne le même poids à chaque classe et *weighted avg* tient compte de leurs effectifs.

**À écrire sous les résultats dans le notebook.** Explique le choix du F1, relève le nombre de messages légitimes bloqués et examine un exemple mal classé s’il y en a. Pour comparer des nettoyages, consigne les réglages et les scores de validation dans un tableau ou avec MLflow. Garde le test final pour la fin de l’expérience.

### Exercice 1.1

Sur 50 SMS, 10 sont des spams. Le filtre bloque 12 messages, dont 8 vrais spams. Dessine la matrice de confusion, puis calcule la précision, le rappel et l’exactitude. Explique en une phrase ce que subissent les utilisateurs en cas de faux positif.

### QCM 1.1

Choisis une seule réponse par question. Pour l’exercice, détaille tes calculs.

1. **On veut estimer la durée d’un trajet en minutes. Quelle tâche choisir ?**  
   A. Classification · B. Régression · C. Clustering

2. **On regroupe des clients selon leurs achats, sans catégories prédéfinies. Quel apprentissage utilise-t-on ?**  
   A. Non supervisé · B. Supervisé · C. Par renforcement

3. **Pour prédire le prix d’une maison, quelle est la cible ?**  
   A. La surface · B. Le nombre de pièces · C. Le prix de vente

4. **La surface de piscine est vide. Quelle est la première chose à faire ?**  
   A. Mettre zéro · B. Vérifier le sens de cette absence · C. Mettre la moyenne

5. **Quand faut-il apprendre le vocabulaire TF-IDF en validation croisée ?**  
   A. Sur tout le fichier · B. Sur le test final · C. Sur la partie entraînement de chaque tour

6. **Tu veux savoir quelle proportion des messages bloqués est réellement indésirable. Quelle mesure regarder ?**  
   A. La précision du spam · B. Le rappel du spam · C. Le R²

7. **Le score atteint 99 % sur l’entraînement et 62 % en validation. Que soupçonner en premier ?**  
   A. Une généralisation parfaite · B. Un surapprentissage · C. Un manque de données de test uniquement

8. **Que signifie geler une couche pendant l’entraînement ?**  
   A. La supprimer · B. Remettre ses poids à zéro · C. Conserver ses poids actuels

9. **À quoi sert le jeu de test final ?**  
   A. Estimer la performance après les choix · B. Choisir les réglages à chaque essai · C. Construire le vocabulaire

10. **Les mêmes expressions deviennent moins révélatrices du spam au fil du temps. Quel phénomène cela illustre-t-il ?**  
    A. Une standardisation · B. Une dérive de concept · C. Une augmentation de données

## Partie 1.2 • Construire et interpréter un pipeline

**Pourquoi deux pipelines différents ?** Pour reconnaître un spam, il faut transformer des mots en nombres et prédire une catégorie. Pour estimer un prix, il faut combiner des surfaces et des catégories puis prédire une quantité. La démarche reste commune. Les transformations et la manière de mesurer les erreurs changent.

### 1.2.1 Du SMS au rapport de classification

Imagine trois SMS et un vocabulaire réduit à quatre mots. Avant de pondérer les mots avec TF-IDF, comptons leurs occurrences.

| SMS | merci | cadeau | cliquez | demain |
|---|---:|---:|---:|---:|
| Merci pour le cadeau | 1 | 1 | 0 | 0 |
| Cliquez pour votre cadeau | 0 | 1 | 1 | 0 |
| À demain | 0 | 0 | 0 | 1 |

Dans un vrai vocabulaire de milliers de mots, chaque SMS en contient très peu. On parle de **matrice creuse**. On peut économiser de la mémoire en stockant les valeurs non nulles et leurs positions. TF-IDF modifie les poids selon la fréquence des mots dans le message et dans le corpus. Un mot fréquent dans presque tous les documents distingue peu les classes.

Le vocabulaire se construit sur les textes d’entraînement. Un mot inédit est ignoré par un vectoriseur à vocabulaire fixe. Si aucun mot du nouveau SMS n’est connu, le vecteur est nul et le modèle dispose de très peu d’indices. Voilà pourquoi il faut lire quelques exemples mal classés.

**Exemple de lecture d’un rapport.** Sur 20 spams réels, le filtre en bloque 12 et laisse passer les 8 autres. Aucun message normal n’est bloqué.

- La précision de la classe spam vaut 12/12 = 100 %. Toutes les alertes sont justifiées.
- Le rappel vaut 12/20 = 60 %. Quatre spams sur dix passent encore.
- Le F1 vaut 2 × 12 / (2 × 12 + 0 + 8) = 75 %. Il combine précision et rappel.

Un rapport affiche ces mesures pour **chaque classe**. La moyenne *macro* donne le même poids à chacune. La moyenne *weighted* pondère par le nombre d’exemples réels. Quand 95 % des SMS sont normaux, regarde toujours la ligne du spam avant de conclure.

### 1.2.2 Préparer un tableau immobilier

La première question à poser devant une colonne vide est « que voulait dire la personne qui a saisi cette donnée ? ». Un taux de valeurs manquantes alerte, mais aucun seuil universel ne décide à lui seul de supprimer une colonne.

| Situation | Décision possible | Justification |
|---|---|---|
| Surface de garage vide, absence de garage confirmée | Inscrire 0 m² | La surface est réellement nulle |
| Année de construction du garage absente | Distinguer « sans garage » et « année inconnue » | Une année 0 crée un âge fictif |
| Largeur de façade inconnue | Essayer la médiane de l’entraînement | Elle résiste mieux que la moyenne à quelques très grandes valeurs |
| Quartier non renseigné | Créer une catégorie « inconnu » | On conserve la ligne sans inventer un quartier |
| Identifiant unique de vente | Le garder pour les contrôles | Il permet de retrouver une ligne sans décrire la maison |

**Le type informatique peut tromper.** Un code de quartier stocké sous forme d’entier reste une catégorie. L’écart entre les codes 10 et 20 ne mesure aucune distance géographique. Une surface, elle, est quantitative.

```text
                               ┌─ Surfaces → imputation → standardisation ─┐
Tableau → ColumnTransformer ───┤                                           ├→ matrice → modèle
                               └─ Quartiers → imputation → encodage ───────┘
          └──────────────────────────── Pipeline complet ────────────────────────────┘
```

**ColumnTransformer** distribue les colonnes entre plusieurs traitements et rassemble les résultats. **Pipeline** enchaîne les étapes. On peut donc mettre un petit pipeline dans chaque branche, puis intégrer le tout à un pipeline plus grand.

Cet exemple suppose un tableau contenant les colonnes `surface` et `quartier`.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

quantites = Pipeline([
    ("vides", SimpleImputer(strategy="median")),
    ("echelle", StandardScaler())
])
categories = Pipeline([
    ("vides", SimpleImputer(strategy="constant", fill_value="inconnu")),
    ("encodage", OneHotEncoder(handle_unknown="ignore"))
])
preparation = ColumnTransformer([
    ("num", quantites, ["surface"]),
    ("cat", categories, ["quartier"])
])
modele_prix = Pipeline([
    ("preparation", preparation),
    ("regression", LinearRegression())
])
```

Si le test contient un quartier inédit, l’encodeur ci-dessus met à zéro les indicateurs du quartier. Il ne crée aucune colonne supplémentaire. Le modèle garde le format attendu, même si sa prédiction pour ce quartier peut être moins fiable.

### 1.2.3 Apprendre, comparer et réutiliser

| Appel | Ce qui se passe |
|---|---|
| `fit` sur un transformateur | Il apprend par exemple une médiane ou un vocabulaire |
| `transform` | Il applique ce qu’il a appris |
| `fit_transform` | Il apprend puis transforme les mêmes données |
| `pipeline.fit(X_train, y_train)` | Il ajuste les transformations et entraîne le modèle final |
| `pipeline.predict(X_test)` | Il réutilise les transformations et produit les prédictions |

**Pourquoi englober la préparation dans la validation croisée ?** Si tu standardises les 1 696 matchs avant de former les blocs, la moyenne de chaque colonne contient déjà des informations sur les futurs blocs de validation. En confiant le pipeline complet à la recherche, chaque tour réapprend ses propres transformations.

- **K-Fold** fait tourner le rôle du bloc de validation. Une variante stratifiée conserve approximativement la proportion des classes.
- **Validation chronologique** entraîne sur le passé et valide sur la période suivante. Pour le tennis de table, tous les matchs d’un même jour restent ensemble faute d’horaires.
- **GridSearchCV** essaie toutes les combinaisons prévues. **RandomizedSearchCV** en tire un nombre limité, utile si la grille est trop vaste.

Pour prédire le résultat de matchs de tennis de table, trois algorithmes avec trois configurations chacun donnent neuf candidats. Cinq tours produisent 45 entraînements. Le réentraînement du meilleur candidat sur tout le jeu d’entraînement porte le total à 46. La référence simple doit être évaluée sur les mêmes matchs que chaque candidat.

### 1.2.4 Quand on prédit un prix

Quelques biens très chers peuvent étirer la distribution des prix vers la droite. On peut essayer de prédire le **logarithme** du prix pour réduire le poids des très grands écarts. C’est une hypothèse à vérifier sur la validation.

| Transformation appliquée à la cible | Retour à l’unité initiale |
|---|---|
| `np.log(prix)` pour un prix positif | `np.exp(prediction)` |
| `np.log1p(prix)`, soit log(1 + prix) | `np.expm1(prediction)` |

Attention à l’ordre des opérations. On reconvertit chaque prédiction, puis on calcule la MAE et la RMSE face aux prix réels. Prendre l’exponentielle d’une MAE calculée en logarithmes ne donne pas une erreur moyenne en euros. Un R² calculé sur les logarithmes décrit aussi cette échelle.

Un **résidu** vaut prix réel moins prix prédit. Pour un bien vendu 240 000 € et estimé 225 000 €, il vaut +15 000 €. Le modèle sous-estime ce bien.

| Ce que montre le graphique des résidus en fonction du prix prédit | Piste d’interprétation |
|---|---|
| Nuage autour de zéro sans forme visible | Pas de tendance évidente sur cet axe |
| Résidus surtout positifs pour les biens chers | Sous-estimation possible du haut de gamme |
| Nuage qui s’élargit en éventail | Les erreurs deviennent plus dispersées quand le prix augmente |
| Quelques points isolés | Examiner ces ventes et les unités avant toute suppression |

Un histogramme des résidus complète ce contrôle. Deux erreurs de +20 000 € et −20 000 € donnent une erreur signée moyenne nulle, mais une MAE de 20 000 €. Pour réutiliser le travail, conserver la préparation avec le modèle et documenter la transformation de la cible.

### Exercice 1.2

Une maison vaut 180 000 €. Le modèle prédit 195 000 € après retour à l’échelle initiale. Calcule le résidu et l’erreur absolue. Explique pourquoi il serait risqué de réapprendre l’encodage des quartiers sur la prochaine maison.

### QCM 1.2

1. **Toutes les alertes sont justes, mais le filtre laisse passer la moitié des spams. Quelle mesure vaut 100 % pour le spam ?**  
   A. Le rappel · B. La précision · C. Le F1
2. **Qui dirige les colonnes vers les traitements adaptés ?**  
   A. ColumnTransformer · B. La matrice de confusion · C. La variable cible
3. **À quel moment apprendre la médiane pendant la validation croisée ?**  
   A. Une fois sur tout le fichier · B. Sur le test · C. Sur la partie apprentissage de chaque tour
4. **Quel calcul inverse log1p ?**  
   A. exp · B. expm1 · C. Une standardisation
5. **Que signifie un résidu négatif avec la convention du cours ?**  
   A. Le modèle surestime · B. Il sous-estime · C. Le prix réel est négatif

## Partie 2.1 • Des groupes de données aux réseaux de neurones

### 2.1.1 Choisir la tâche avant la méthode

Considère une boutique qui possède les achats de ses clients. La même table peut répondre à plusieurs questions.

| Question | Ce que l’on possède | Tâche |
|---|---|---|
| Qui va revenir le mois prochain ? | Pour les mois passés, on connaît le retour de chaque client | Classification supervisée |
| Quels comportements d’achat se ressemblent ? | Aucune catégorie de client imposée | Regroupement non supervisé |
| Quelles transactions méritent une vérification ? | Peu ou pas de fraudes confirmées | Détection d’anomalies |
| Comment représenter 25 variables sur un écran ? | Un tableau trop large pour un nuage de points classique | Réduction de dimension |

**Sans étiquette ne veut pas dire sans évaluation.** On peut mesurer la séparation des groupes, leur stabilité et leur utilité concrète. Si les classes réelles sont disponibles pour une démonstration, on peut les mettre de côté puis les comparer aux groupes une fois l’apprentissage terminé.

Une classe rare en apprentissage supervisé pose un autre problème. On peut lui donner davantage de poids dans la fonction de perte pour que ses erreurs comptent plus. On vérifie ensuite ce que l’on gagne en rappel et ce que l’on perd éventuellement en précision.

### 2.1.2 K-means et le choix du nombre de groupes

Prenons six clients dont les dépenses sont de 10, 12, 14, 80, 82 et 84 €. Nous cherchons deux groupes. Imaginons que les centres initiaux soient 10 et 80.

```text
1. Affecter chaque client au centre le plus proche
   Groupe 1 → 10, 12, 14          Groupe 2 → 80, 82, 84
2. Recalculer les centres par moyenne
   Nouveau centre → 12            Nouveau centre → 82
3. Réaffecter les clients et recommencer jusqu’à stabilisation
```

Le **centroïde** est la moyenne des points du groupe. Il ne correspond pas nécessairement à un client réel. Avec plusieurs colonnes, l’échelle modifie les distances. Si le revenu est en euros et le score de dépense sur 100, standardiser évite que les écarts de revenu dominent mécaniquement.

**KNN et K-means** se ressemblent par leur nom. Avec KNN, K désigne les voisins dont on utilise les réponses connues. Avec K-means, K désigne les groupes à construire sans réponse connue.

#### Comment choisir K ?

- **Inertie**. Additionne les distances au carré entre chaque point et son centre. Dans l’exemple, les deux groupes contribuent chacun 4 + 0 + 4, soit 16 au total. Ajouter des centres permet de réduire cette quantité. Un minimum seul favoriserait trop de groupes.
- **Méthode du coude**. Trace l’inertie selon K. Si elle passe de 900 à 410, puis 160, 145 et 138 pour K allant de 1 à 5, le gain ralentit après 3. C’est une piste, parfois le coude est peu visible.
- **Silhouette**. Pour chaque point, compare la distance moyenne aux autres membres de son groupe, notée a, à la plus petite distance moyenne vers un autre groupe, notée b. Le score vaut (b − a) / max(a, b) lorsque le dénominateur est positif. Avec a = 2 et b = 8, il vaut 0,75.

| Silhouette | Lecture intuitive |
|---|---|
| Proche de 1 | Le point est nettement plus proche de son groupe |
| Proche de 0 | Il se trouve près d’une frontière |
| Négative | Il est en moyenne plus proche d’un autre groupe |

Comparer plusieurs K sur les mêmes variables. Vérifier ensuite les effectifs et les profils moyens en unités d’origine. Un numéro de groupe est arbitraire. Le groupe 2 n’est pas supérieur au groupe 1.

### 2.1.3 Autres façons de repérer une structure

**DBSCAN** recherche des zones denses. Le rayon `eps` définit le voisinage et `min_samples` fixe le nombre minimal d’observations pour former un point central, point lui-même compris dans scikit-learn. Les zones denses connectées forment un groupe. Les points voisins peuvent rejoindre sa bordure. Les points isolés portent l’étiquette −1. Un rayon trop petit laisse beaucoup de bruit, un rayon trop grand peut fusionner plusieurs groupes.

**Classification ascendante hiérarchique**. Chaque client commence seul. On fusionne les groupes les plus proches selon un critère de liaison. Le dendrogramme garde l’historique des fusions.

```text
Distance de fusion
  8       ┌───────────────┐
          │               │
  4   · · │ · · · · · · · │ · ·  coupe à 4 → deux groupes
  2     ┌─┴─┐             │
  1     │   │           ┌─┴─┐
  0     A   B           C   D
```

Couper plus bas conserve davantage de groupes. Sur des données de revenu et de dépense, une interprétation possible serait « revenus élevés, dépenses faibles ». Il faut d’abord regarder les chiffres du groupe pour lui donner ce nom.

**ACP ou PCA**. Elle construit des axes qui combinent les variables et conservent le plus de variance possible. Deux axes permettent de dessiner un nuage de points. Vérifie la part de variance conservée avant de conclure que des groupes se chevauchent vraiment. La projection peut masquer une séparation visible dans les dimensions d’origine.

**Pour du texte**, on transforme les documents en vecteurs, par exemple avec TF-IDF. La similarité cosinus compare leur direction. Deux vecteurs non nuls proportionnels ont un cosinus de 1 même si l’un est plus long. Des vecteurs sans termes communs ont un cosinus de 0 avec cette représentation. Des synonymes sans mot partagé peuvent donc sembler éloignés.

### 2.1.4 Détecter des anomalies avec Isolation Forest

Pour les montants 18, 19, 20, 21, 22 et 950 €, une coupure à 300 € suffit à isoler 950. Il faut souvent plusieurs coupures pour isoler 20 au milieu de ses voisins.

**Isolation Forest** construit plusieurs arbres avec des coupures aléatoires. Une observation isolée en peu de coupures en moyenne paraît atypique. Les arbres servent ici à isoler des observations. Dans une forêt aléatoire supervisée, ils apprennent à prédire une cible à partir d’exemples étiquetés, comme les résultats de matchs.

- `contamination` permet de fixer un seuil selon une proportion attendue d’anomalies quand on fournit une valeur numérique. Choisir 2 % ne prouve pas que 2 % des observations soient réellement anormales.
- Dans scikit-learn, `predict` renvoie 1 pour un point considéré comme normal et −1 pour une anomalie. Un score `decision_function` négatif signale une observation au-delà du seuil d’anomalie.
- Vérifie les cas signalés avec le contexte. Un achat de 950 € peut être légitime. Avec des exemples annotés, mesure la précision et le rappel. Sans eux, fais examiner un échantillon de cas signalés et de cas ordinaires.

### 2.1.5 Du neurone au MLP

Reprenons le tennis de table. Imaginons deux entrées déjà transformées, un écart de niveau x₁ = 2 et un écart de solidité x₂ = 1. Un neurone combine les entrées avec ses poids, ajoute un biais, puis applique une fonction d’activation.

```text
x₁ = 2  ×  poids 0,4  ─┐
                        ├→ somme + biais → activation → sortie
x₂ = 1  ×  poids 0,3  ─┘
                  0,8 + 0,3 − 0,1 = 1
```

Ces poids sont fictifs. Avec ReLU, la sortie vaut 1. Avec une sigmoïde, elle vaut environ 0,73. Ce nombre ne devient une estimation de probabilité de victoire que si le réseau a été conçu et entraîné pour cette tâche.

Un **MLP** (*Multi-Layer Perceptron*) enchaîne des couches denses. Dans une couche dense, chaque neurone reçoit toutes les sorties de la couche précédente. Une couche de trois neurones alimentée par cinq entrées apprend 5 × 3 poids et 3 biais, soit 18 paramètres.

| Activation | Effet | Usage courant |
|---|---|---|
| Seuil | Bascule de 0 à 1 | Illustration d’une décision binaire |
| ReLU | Garde les valeurs positives et remplace les négatives par 0 | Couches cachées |
| Tanh | Ramène la valeur entre −1 et 1 | Certaines couches cachées ou récurrentes |
| Sigmoïde | Ramène la valeur entre 0 et 1 | Sortie binaire à un neurone |
| Softmax | Transforme plusieurs scores en probabilités dont la somme vaut 1 | Une classe parmi plusieurs |

Sans activation non linéaire entre couches denses, on pourrait regrouper toutes leurs opérations en une seule transformation affine. Les activations permettent de représenter des relations plus complexes.

### 2.1.6 Comment un réseau apprend

```text
Lot d’exemples → prédictions → comparaison aux réponses → perte
       ▲                                                  │
       │                                      rétropropagation
       │                                                  ▼
   lot suivant ← poids mis à jour par l’optimiseur ← gradients
```

1. **Propagation avant.** Les données traversent les couches.
2. **Perte ou loss.** Elle mesure le coût des erreurs. Pour la bonne classe, une probabilité de 0,01 est davantage pénalisée que 0,49 avec l’entropie croisée, même si les deux décisions binaires sont fausses au seuil de 0,5.
3. **Rétropropagation.** On calcule comment chaque poids influence la perte. Ces variations sont décrites par les gradients.
4. **Optimiseur.** Adam ou SGD utilisent ces indications pour ajuster les poids. Un taux d’apprentissage trop grand peut rendre l’entraînement instable, un taux trop faible peut le ralentir.

Un **batch** est un lot. Une **époque** correspond à un passage sur le jeu d’entraînement. Avec 100 images, des lots de 32 et le dernier lot conservé, on traite 32 + 32 + 32 + 4 images. Cela donne 4 mises à jour par époque, donc 40 en 10 époques si chaque lot entraîne une mise à jour.

| Tâche | Sortie typique | Perte compatible |
|---|---|---|
| Prix libre sur une échelle continue | 1 neurone linéaire | MSE ou MAE |
| Deux classes codées 0 et 1 | 1 neurone sigmoïde | Binary cross-entropy |
| Une classe parmi K, étiquette entière | K neurones softmax | Sparse categorical cross-entropy |
| Une classe parmi K, étiquette one-hot | K neurones softmax | Categorical cross-entropy |

Pour trois classes, l’entier 2 et le vecteur [0, 0, 1] peuvent représenter la même catégorie si les indices commencent à zéro. La forme de la cible détermine quelle variante de la perte utiliser. Une sigmoïde seule ne convient pas pour prédire directement un prix en euros non borné.

En Keras, **compile** fixe l’optimiseur, la perte et les métriques. **fit** entraîne, **evaluate** mesure la performance avec les réponses connues et **predict** produit des sorties pour de nouvelles entrées.

### 2.1.7 Du pixel à la décision avec un CNN

Une image en niveaux de gris contient une intensité par pixel. Une image RGB contient trois canaux, rouge, vert et bleu. En format canaux en dernier, un lot de 32 photos RGB de 64 × 64 pixels a pour forme **(32, 64, 64, 3)**. Aplatir chaque image immédiatement donnerait 12 288 valeurs. Un CNN conserve les voisinages spatiaux pendant l’extraction des motifs.

**Convolution.** Un petit filtre glisse sur l’image. À chaque position, on multiplie les valeurs de la zone par les poids correspondants et on additionne le tout avec un biais. Prenons un biais nul.

```text
Zone de pixels     Filtre          Réponse
   1   4            −1   1
   2   5            −1   1         −1 + 4 − 2 + 5 = 6
```

Ce filtre réagit à un contraste gauche-droite. Dans le réseau, les poids des filtres sont appris. Le même filtre réutilisé à plusieurs endroits produit une **carte de caractéristiques**. Plusieurs filtres permettent de repérer plusieurs motifs.

**Max pooling.** On garde la valeur maximale de chaque petite zone. Sur les quatre pixels ci-dessus, le maximum vaut 5. On réduit ainsi la taille spatiale tout en conservant les réponses fortes. Le pooling peut aussi faire perdre de petits détails.

Exemple de CNN pour trois classes avec des convolutions qui conservent la hauteur et la largeur et un pooling 2 × 2 de pas 2.

```text
Image RGB                      64 × 64 × 3
  ↓ 16 filtres 3 × 3 + ReLU    64 × 64 × 16
  ↓ MaxPooling                 32 × 32 × 16
  ↓ 32 filtres 3 × 3 + ReLU    32 × 32 × 32
  ↓ MaxPooling                 16 × 16 × 32
  ↓ Flatten                    8 192 valeurs
  ↓ Dense + ReLU               32 valeurs
  ↓ Dense + Softmax            3 probabilités
```

**Flatten** change la forme sans apprendre de poids. **Dense** combine les valeurs pour décider. **Dropout** désactive aléatoirement une partie des sorties pendant l’entraînement afin de limiter certaines dépendances. **Batch Normalization** normalise des activations internes et apprend un ajustement. En inférence, elle utilise les statistiques accumulées. Ces deux couches ont des fonctions différentes.

### Exercice 2.1

Un lot contient 16 images RGB de 32 × 32 pixels. Une convolution à 8 filtres conserve la taille spatiale, puis un max pooling divise hauteur et largeur par deux. Écris les trois formes successives, puis le nombre de valeurs par image après Flatten.

### QCM 2.1

1. **Quel algorithme cherche des groupes autour de K centres ?**  
   A. KNN · B. K-means · C. Isolation Forest
2. **Une silhouette proche de zéro suggère quoi ?**  
   A. Une frontière entre groupes · B. Une séparation parfaite · C. Une erreur certaine
3. **Quelle observation Isolation Forest juge-t-il généralement atypique ?**  
   A. Celle au plus grand identifiant · B. Celle qui a le plus de voisins · C. Celle qui s’isole en peu de coupures
4. **Combien de lots faut-il pour 65 images avec des lots de 32, dernier lot conservé ?**  
   A. 2 · B. 3 · C. 32
5. **Quelle opération apprend à détecter des motifs locaux ?**  
   A. Flatten · B. Le max pooling · C. La convolution
6. **Pour quatre classes exclusives avec étiquettes entières, quelle sortie convient ?**  
   A. Quatre sorties softmax et perte catégorielle sparse · B. Une sortie linéaire et MAE · C. Quatre sorties sans perte

## Partie 2.2 • Choisir et comparer deux architectures

### 2.2.1 Partir de la structure des données

Demande-toi quelle information tu perdrais en mélangeant les éléments de l’entrée. Mélanger les pixels détruit les formes. Mélanger les mots d’une phrase peut inverser son sens. Dans une table de clients, changer l’ordre des lignes ne change généralement pas le profil de chaque client.

| Ce qui compte | Exemple | Architecture à envisager |
|---|---|---|
| Relations entre caractéristiques d’un vecteur | Surface, ancienneté, quartier | MLP ou modèle classique comme référence |
| Voisinage spatial | Bords et formes d’une feuille | CNN |
| Ordre et contexte | Suite de mots ou mesures successives | RNN, LSTM, GRU ou Transformer selon la tâche |

Les réseaux récurrents transmettent un état au fil de la séquence. Les LSTM et GRU utilisent des mécanismes pour contrôler ce qui est retenu ou oublié. Le Transformer utilise l’attention pour relier des éléments du contexte. Il existe aussi des Transformers pour les images.

Le choix dépend également du nombre d’images étiquetées, de la proximité avec les données de préentraînement, de la mémoire, du temps et du matériel. Il n’existe pas de nombre universel d’exemples garantissant un bon réseau.

### 2.2.2 Définir une classification d’images

Avec une photo d’une feuille, on peut poser plusieurs questions.

| Question | Tâche | Annotation nécessaire |
|---|---|---|
| De quelle espèce provient cette feuille ? | Classification | Une étiquette pour la photo |
| Où sont les feuilles sur la photo ? | Détection | Un rectangle par objet |
| Quels pixels appartiennent à chaque feuille ? | Segmentation | Un masque de pixels |
| Cette plante sera-t-elle encore vivante dans 30 jours ? | Prédiction d’un événement futur | Une observation de suivi à 30 jours |

Une photo annotée « feuille saine au moment de la photo » ne donne pas l’état de la plante un mois après. La question du projet doit correspondre aux réponses réellement disponibles.

### 2.2.3 Charger automatiquement un dossier d’images

Prenons un dossier fictif avec trois catégories de fleurs.

```text
fleurs/
├── rose/
│   ├── photo_01.jpg
│   └── photo_02.jpg
├── tulipe/
│   └── photo_03.jpg
└── tournesol/
    └── photo_04.jpg
```

Le nom du sous-dossier fournit la classe. Il y a deux opérations distinctes. D’abord obtenir et décompresser l’archive publique si nécessaire. Ensuite, parcourir automatiquement les sous-dossiers pour construire les lots d’images et leurs étiquettes. Par exemple, avec TensorFlow/Keras, on peut lire le dossier ainsi.

```python
import tensorflow as tf

images = tf.keras.utils.image_dataset_from_directory(
    "fleurs", image_size=(128, 128), batch_size=32, label_mode="int"
)
print(images.class_names)
for lot, etiquettes in images.take(1):
    print(lot.shape, etiquettes.shape)
```

Cet extrait illustre la lecture d’un dossier. Avant d’entraîner, il faut aussi préparer les ensembles de validation et de test. Conserver la correspondance entre indices et noms de classes. Si la sortie vaut `[0.10, 0.75, 0.15]`, le deuxième nom de la liste des classes est la prédiction.

**Contrôle visuel.** Afficher quelques images avec leur étiquette. Vérifier les fichiers illisibles, les effectifs par classe, les doublons, les images déformées par le redimensionnement et les arrière-plans trop caractéristiques. Un réseau pourrait reconnaître la table sur laquelle les feuilles ont été photographiées.

**Éviter une fuite.** Si une fleur apparaît sur cinq photos presque identiques, garder ces vues dans le même ensemble lorsque le sujet est identifiable. Réserver les transformations aléatoires à l’entraînement. Une rotation ou un zoom doit préserver le sens de l’étiquette.

### 2.2.4 Deux modèles pour la même question

```text
                   Mêmes photos, mêmes classes, même découpage
                         /                             \
          CNN construit à la main              Modèle préentraîné
          Pixels préparés pour le CNN          Préparation attendue par le modèle
          Filtres appris sur ces images             Filtres déjà appris, base gelée
          Couche de classification             Nouvelle couche de classification
                         \                             /
                    Validation puis test sur les mêmes images
```

**Premier modèle.** Les poids commencent avec une initialisation aléatoire. Sur des pixels compris entre 0 et 255, une couche de remise à l’échelle qui divise par 255 donne des valeurs entre 0 et 1. On entraîne quelques blocs convolution, activation et pooling puis la partie qui attribue une classe.

**Deuxième modèle.** Un CNN préentraîné, par exemple MobileNetV2, possède déjà des filtres appris sur un autre jeu d’images. On retire la sortie conçue pour les anciennes classes, on gèle la base et on entraîne une nouvelle sortie adaptée à nos catégories. Une moyenne par carte de caractéristiques (*GlobalAveragePooling2D*) peut convertir les cartes en un petit vecteur avant la classification.

**Attention au format attendu.** Vérifie la taille, les canaux et l’échelle des pixels pour chaque modèle. Par exemple, le prétraitement Keras de MobileNetV2 transforme des pixels de [0, 255] vers [−1, 1]. Lui fournir des pixels déjà divisés par 255 les concentrerait tous près de −1. Pour comparer équitablement, on garde les mêmes photos et on adapte la préparation à chaque réseau.

**Transfert et ajustement fin.** Extraire des caractéristiques avec une base gelée est déjà un transfert. Dégeler ensuite certaines couches et les ajuster avec un faible taux d’apprentissage constitue un *fine-tuning*. Cette étape est facultative ici.

### 2.2.5 Lire les courbes et défendre une comparaison

| Évolution observée | Hypothèse à vérifier | Action possible |
|---|---|---|
| Les pertes d’entraînement et de validation diminuent ensemble | Le réseau progresse sur les deux ensembles | Continuer en surveillant la validation |
| La perte d’entraînement baisse et celle de validation remonte | Surapprentissage possible | Retenir une époque antérieure selon la validation |
| Les deux pertes restent fortes | Apprentissage insuffisant, données ou réglages inadaptés | Vérifier les étiquettes, les pixels et la sortie |
| Très bon score dès le départ | Transfert efficace ou tâche facile, mais aussi fuite possible | Contrôler les doublons entre ensembles |

**Exemple fictif.** Sur 100 images, un CNN réussit 82 prédictions et le modèle transféré 86. Sur les 10 tulipes, ils en reconnaissent respectivement 8 et 4. Le second gagne quatre points d’exactitude globale mais le rappel des tulipes passe de 80 % à 40 %. Le meilleur choix dépend de ce qui compte dans l’usage envisagé.

Pour comparer, présente l’exactitude, les scores par classe et les matrices de confusion avec le même ordre de classes. Regarde aussi quelques erreurs concrètes. Si le temps de calcul intervient dans ton choix, mesure-le sur le même matériel. Garde le test pour l’évaluation finale après avoir choisi les réglages sur la validation.

#### Combien de données faut-il pour apprendre ?

Il n’existe pas de seuil de données ou de paramètres qui définisse le deep learning. Le mot « profond » renvoie à la succession de couches qui apprennent des représentations. Le volume nécessaire dépend de la diversité des exemples, de la difficulté de la tâche et des connaissances déjà acquises par le modèle.

| Ce que l’on change | Effet direct |
|---|---|
| Ajouter des photos de nouvelles feuilles | Diversifier les exemples, si elles apportent des situations différentes |
| Augmenter le nombre d’époques | Revoir davantage de fois les mêmes données |
| Augmenter la taille des lots | Traiter davantage d’images par mise à jour et généralement utiliser plus de mémoire |
| Augmenter le nombre de filtres d’une convolution | Apprendre davantage de motifs et augmenter le nombre de paramètres de cette couche |

**Exemple.** Une convolution classique de 16 filtres de 3 × 3 appliqués à une image RGB, avec un biais par filtre, apprend (3 × 3 × 3 + 1) × 16 = **448 paramètres**. Elle en apprend autant avec 100 photos qu’avec 10 000. Ajouter des images donne davantage d’exemples pour ajuster ces paramètres.

**Reconnaître le problème.** Sur des classes équilibrées, imaginons deux entraînements fictifs.

| Entraînement | Validation | Piste à examiner |
|---|---|---|
| 49 % | 47 % | Sous-apprentissage possible. Vérifier les étiquettes, les pixels, le temps d’apprentissage et la capacité du réseau. |
| 99 % | 62 % | Surapprentissage possible, surtout si la perte de validation remonte. Vérifier aussi si les images de validation sont très différentes. |

Un petit jeu de données augmente le risque de mémorisation. Pour poser un diagnostic, compare les courbes et examine les erreurs. Une base préentraînée peut aider sur un sujet précis en réutilisant des motifs appris ailleurs.

**Photos et feuilles.** Cinq angles d’une même feuille donnent cinq photos, mais un seul spécimen. Garder les cinq vues ensemble évite que le réseau reconnaisse les taches particulières d’une feuille déjà vue pendant l’entraînement. C’est une protection contre la fuite de données. Le surapprentissage, lui, peut se produire même si la séparation est correcte.

### 2.2.6 Présenter une comparaison de modèles en images

Un notebook de classification d’images doit permettre de comprendre la démarche et de reproduire la comparaison, même si les performances sont modestes.

1. Formuler une tâche de **classification d’images** sur un jeu public organisé par classes.
2. Montrer le chargement automatique et les prétraitements, au minimum la préparation des pixels.
3. Construire un CNN simple avec convolution, pooling et couches complémentaires adaptées.
4. Importer au moins un modèle préentraîné pour le même sujet. TensorFlow ou PyTorch sont admis.
5. Évaluer les deux modèles, comparer leurs résultats et expliquer les choix et les limites dans un notebook organisé.

Pour aller plus loin, on peut comparer plusieurs modèles préentraînés, explorer davantage d’hyperparamètres ou utiliser des callbacks pour suivre et arrêter automatiquement l’entraînement.

### Exercice 2.2

Tu disposes de 600 photos de 100 plantes, avec six vues de chaque plante et une étiquette d’espèce. Propose un découpage qui teste la reconnaissance de plantes jamais vues. Explique pourquoi il faut effectuer ce découpage avant de produire des variantes des photos.

### QCM 2.2

1. **Que fournit le nom du sous-dossier dans un chargement par classe ?**  
   A. La résolution · B. Le poids du modèle · C. L’étiquette
2. **Que signifie geler une base préentraînée ?**  
   A. Conserver ses poids pendant l’entraînement de la nouvelle sortie · B. Supprimer ses filtres · C. Réinitialiser ses poids
3. **Pourquoi vérifier la préparation des pixels du modèle importé ?**  
   A. Pour changer le nombre de classes · B. Pour respecter l’échelle attendue · C. Pour augmenter le jeu de test
4. **Que faut-il conserver entre les deux expériences ?**  
   A. Exactement la même architecture · B. Les mêmes poids initiaux · C. Les mêmes images de test et la même définition des classes
5. **La perte d’entraînement baisse tandis que la perte de validation augmente. Quelle hypothèse examiner ?**  
   A. Un surapprentissage · B. Une amélioration certaine · C. Une absence de données de test

## Partie 3.1 • Des séquences aux Transformers

**Fil conducteur.** Un CNN peut reconnaître des motifs dans une image. Pour comprendre un texte ou prévoir une température, il faut aussi tenir compte de l’ordre des observations. Comment un réseau peut-il utiliser ce qui vient avant, et parfois après, pour interpréter une donnée ?

### 3.1.1 Des images aux modèles préentraînés

Dans un essai de classification de feuilles de tomates, MobileNetV2 a correctement classé 81 feuilles sur 90, contre 65 pour le CNN maison. Pour comprendre ce que nous avons réellement entraîné, distinguons trois termes.

| Terme | Sens | Exemple des feuilles de tomates |
|---|---|---|
| Architecture | Organisation des couches et de leurs connexions | MobileNetV2 avec un coefficient de largeur de 0,35 |
| Checkpoint | État sauvegardé à un moment donné, notamment les poids appris | Poids issus du préentraînement sur ImageNet |
| Modèle utilisé | Architecture avec ses paramètres et sa sortie adaptée à la tâche | Base MobileNetV2 et sortie à trois classes |

Une même architecture peut donc donner des résultats différents selon les poids chargés et les données sur lesquelles on l’adapte.

```text
Poids préentraînés
    ├── Classes déjà adaptées au besoin → prédiction directe
    └── Nouvelles classes → remplacer la sortie
                             ↓
                  Geler la base et entraîner la tête
                             ↓
                  Si nécessaire, dégeler quelques couches
                  et poursuivre avec un faible taux d’apprentissage
```

Dans cet exemple, on entraîne la **tête de classification** en gardant la base gelée. Le **fine-tuning** irait plus loin en ajustant aussi des poids préentraînés. En Keras, après avoir modifié les couches entraînables, on recompile le modèle avant de reprendre l’entraînement. Un taux d’apprentissage écrit `1e-3` vaut 0,001. Passer à `1e-5` le divise par 100. Ce sont des exemples de réglages.

**Comment juger si le dégel aide ?** Comparer les deux phases sur les mêmes données de validation. Si l’exactitude d’entraînement monte tandis que la perte de validation augmente durablement, les nouveaux réglages peuvent dégrader la généralisation. On garde le test pour la fin.

### 3.1.2 Pourquoi l’ordre change le problème

« Le chien poursuit le chat » et « Le chat poursuit le chien » contiennent les mêmes mots. Un comptage de mots isolés donne les mêmes valeurs, alors que le poursuivant a changé. De même, deux semaines peuvent avoir la même température moyenne avec des évolutions opposées.

| Donnée | Une étape de la séquence | Exemple de sortie |
|---|---|---|
| Texte | Un mot ou un fragment de mot | Sentiment de la phrase |
| Audio | Un court intervalle du signal | Transcription |
| Série temporelle | Une mesure à une date donnée | Valeur du jour suivant |

Un **RNN** (*Recurrent Neural Network*, réseau récurrent) lit une séquence étape par étape. Il conserve un vecteur appelé **état caché**, qui résume une partie de ce qu’il a déjà lu.

```text
Mesure du lundi     Mesure du mardi     Mesure du mercredi
       ↓                    ↓                    ↓
h₀ → [RNN] → h₁ ────────→ [RNN] → h₂ ────────→ [RNN] → h₃ → prévision du jeudi
```

À chaque étape, le réseau réutilise les mêmes poids. Il combine l’entrée actuelle et l’état précédent. En notation simplifiée, **hₜ = tanh(Wₓ xₜ + Wₕ hₜ₋₁ + b)**. Tu peux lire cette formule comme la combinaison de la mesure actuelle, du résumé du passé et d’un biais, suivie d’une activation.

Pour un lot d’images, le tenseur d’entrée a la forme *(lot, hauteur, largeur, canaux)*. Pour un RNN qui reçoit 32 semaines de sept jours avec température et humidité, la forme est **(32, 7, 2)**, soit *(lot, étapes, caractéristiques)*.

**Créer des exemples avec une fenêtre glissante.** À partir de cinq températures successives, on utilise trois jours pour prédire le quatrième.

| Entrée X | Cible y |
|---|---:|
| 15, 17, 18 | 20 |
| 17, 18, 20 | 19 |

On décale la fenêtre d’un jour. Comme pour la prédiction du résultat d’un match, on vérifie que chaque prédiction utilise uniquement les informations disponibles à sa date. Un bon point de comparaison consiste à prédire pour demain la température d’aujourd’hui.

### 3.1.3 RNN simple, LSTM, GRU et bidirectionnel

Au cours d’une longue séquence, un RNN simple peut perdre une information utile du début. Pendant l’apprentissage, le signal qui indique comment modifier les poids peut aussi devenir très faible en remontant les étapes. C’est le **problème de disparition du gradient**.

Le **LSTM** ajoute un état de mémoire et des portes qui règlent la circulation de l’information. Imagine la phrase « J’aimais ce restaurant, mais depuis le changement de chef, je n’y retourne plus ». Le mot « mais » et la fin de la phrase modifient l’interprétation du début.

| Porte du LSTM | Question intuitive |
|---|---|
| Oubli | Quelle part de l’ancienne mémoire garder ? |
| Entrée | Quelle nouvelle information enregistrer ? |
| Sortie | Quelle part de la mémoire actualisée transmettre à l’état caché ? |

Ces portes prennent des valeurs graduelles apprises. Le **GRU** utilise une porte de mise à jour et une porte de réinitialisation. À taille d’état égale, il possède généralement moins de paramètres qu’un LSTM. Les performances se comparent sur la tâche visée.

Un **réseau bidirectionnel** combine deux lectures de la même séquence.

```text
Lecture avant    →   Il    ouvre    un    compte    bancaire   →
Lecture arrière  ←   Il    ouvre    un    compte    bancaire   ←
                                             ↑
                     Le mot suivant aide à interpréter « compte ».
```

Pour analyser une phrase complète déjà disponible, les deux directions sont utiles. Pour prévoir jeudi, on peut lire les données de lundi à mercredi dans les deux sens. Introduire la mesure réelle de jeudi dans les entrées serait une fuite de données.

**Exemple Keras.** Pour prédire une température à partir d’une semaine de deux mesures par jour, le dernier état peut alimenter une sortie numérique.

```python
from tensorflow import keras
from tensorflow.keras import layers

modele_meteo = keras.Sequential([
    keras.Input(shape=(7, 2)),
    layers.LSTM(16),
    layers.Dense(1)
])
modele_meteo.compile(optimizer="adam", loss="mse", metrics=["mae"])
```

Le 16 correspond à la taille de l’état caché. Le 7 indique le nombre de jours. Pour comparer une autre cellule, on peut remplacer `layers.LSTM(16)` par `layers.GRU(16)` et conserver les mêmes fenêtres et périodes de validation. La MAE se lit en degrés si la cible est exprimée en degrés.

### 3.1.4 Des mots aux vecteurs contextuels

Compare « Je dépose mon argent à la banque » et « Je consulte une banque de données ». Le mot « banque » est identique. Le contexte en modifie le sens.

```text
Phrase → tokenizer → tokens → identifiants → vecteurs + information de position
                                                        ↓
                                               Blocs Transformer
                                                        ↓
                                       Un vecteur contextualisé par position
```

1. **Tokenisation.** Le tokenizer découpe le texte en unités du vocabulaire. Un mot peut devenir plusieurs tokens.
2. **Identifiants.** Chaque token reçoit un numéro dans le vocabulaire. Un numéro plus élevé ne lui donne aucune importance particulière.
3. **Embedding.** Un identifiant permet de retrouver un vecteur appris. L’information de position permet au réseau de prendre en compte l’ordre.
4. **Contextualisation.** Les couches combinent les informations disponibles autour du token. Le vecteur final de « banque » peut donc différer entre les deux phrases.

Pour traiter plusieurs phrases ensemble, le **padding** ajoute des positions de remplissage aux séquences courtes. Le **masque d’attention** indique quelles positions doivent être ignorées. La **troncature** coupe une séquence trop longue et peut supprimer un passage essentiel.

#### Comparer deux représentations

La similarité cosinus compare la direction de deux vecteurs non nuls. Elle vaut leur produit scalaire divisé par le produit de leurs normes. Avec u = (1, 0) et v = (3, 4), on obtient 3 / (1 × 5) = 0,6.

Dans une expérience avec BERT, on repère les tokens du mot étudié dans chaque phrase, puis on compare leurs vecteurs de sortie. Si le mot est découpé en fragments, on peut prendre la moyenne des vecteurs de ses fragments. Pour comparer des phrases entières, il faut une représentation de phrase adaptée.

> Un cosinus de 0,6 ne signifie pas « 60 % de chances que ces mots aient le même sens ». Compare plusieurs paires de référence avec le même modèle et la même méthode d’extraction.

### 3.1.5 Le mécanisme d’attention

Imagine la phrase « La feuille présente des taches parce qu’elle est malade ». Pour représenter « elle », le réseau peut accorder du poids à « feuille », même si plusieurs mots les séparent.

Chaque token fournit trois vecteurs appris. La **requête** (*query*) sert à chercher des informations, la **clé** (*key*) à calculer la compatibilité avec cette requête et la **valeur** (*value*) contient l’information à combiner.

```text
Requête de « elle » → comparaison avec les clés → softmax → poids
                                                            ↓
                                    somme pondérée des vecteurs de valeur
```

Exemple fictif avec trois positions et des valeurs réduites à un seul nombre pour rendre le calcul lisible.

| Position | Poids d’attention | Valeur | Contribution |
|---|---:|---:|---:|
| feuille | 0,70 | 10 | 7 |
| taches | 0,20 | 5 | 1 |
| malade | 0,10 | 2 | 0,2 |

Les poids totalisent 1. La combinaison donne **8,2**. Dans un vrai modèle, on combine des vecteurs à plusieurs dimensions. Cette illustration explique le calcul. Elle ne mesure pas ce qu’un modèle réel a appris.

- **Self-attention**. Les requêtes, clés et valeurs proviennent de la même séquence.
- **Attention multi-tête**. Plusieurs calculs d’attention utilisent des projections différentes. Ils peuvent apprendre des relations complémentaires.
- **Attention causale**. Une position ne peut pas consulter les tokens suivants. Cette contrainte permet d’apprendre à prédire la suite sans voir la réponse.
- **Attention croisée**. Dans un modèle encodeur-décodeur, le décodeur consulte les représentations produites par l’encodeur.

Un bloc Transformer associe aussi des couches denses de type MLP, des connexions résiduelles et de la normalisation. Les connexions résiduelles ajoutent l’entrée d’un sous-bloc à sa sortie pour faciliter la circulation de l’information. Contrairement à la lecture récurrente, l’attention peut traiter plusieurs positions en parallèle pendant l’entraînement. La génération autorégressive, elle, produit la suite progressivement.

### 3.1.6 Encodeur, décodeur ou les deux

**Première question à se poser.** Quelle sortie veut-on obtenir ? Un label, une suite de tokens ou une transformation du contenu fourni ?

| Famille | Fonctionnement typique | Exemples de modèles | Exemple de tâche |
|---|---|---|---|
| Encodeur seul | Représente le contenu avec son contexte | BERT, ViT pour la vision | Classer un avis ou une image, identifier des entités |
| Décodeur seul | Prédit le prochain token à partir du contexte disponible | GPT-2 | Continuer le début d’un récit |
| Encodeur-décodeur | Représente la source puis génère une sortie en la consultant | T5, BART | Traduire ou résumer |

```text
Encodeur            « Livraison parfaite » → représentation → positif
Décodeur            « La feuille » → présente → des → taches → …
Encodeur-décodeur   « La feuille est verte » → encodeur → décodeur → « The leaf is green »
```

Le **prompt** est bien une entrée pour un décodeur seul. Il est lu dans la séquence qui sert à prédire la suite. Un décodeur seul peut aussi traduire ou résumer. Pour identifier l’architecture, vérifie la fiche du modèle plutôt que de te fier uniquement à la tâche.

**Pourquoi BERT peut-il compléter un mot avec un encodeur ?** Dans « La tomate pousse dans le [MASK] », le modèle dispose des mots autour du trou. Une tête spécialisée classe les tokens du vocabulaire susceptibles d’occuper cette position. Un modèle causal, lui, prédit le prochain token à partir du préfixe.

#### Et pour les images de feuilles ?

Un **Vision Transformer (ViT)** découpe l’image en petits carrés appelés *patchs*. Avec 224 × 224 pixels et des patchs de 16 × 16 sans chevauchement, on obtient 14 × 14 = **196 patchs**. Chaque patch RGB contient 16 × 16 × 3 = 768 valeurs avant projection. Certains modèles ajoutent un token de classification, ce qui donne alors 197 positions.

Le CNN extrait des motifs locaux par convolution. Le ViT peut relier des zones éloignées par attention. Pour comparer un ViT à MobileNetV2 sur les mêmes images de feuilles, il faudrait une sortie adaptée aux trois classes de feuilles et reprendre le même découpage. Un modèle entraîné à reconnaître des objets courants ne connaît pas forcément nos maladies.

### 3.1.7 Utiliser un modèle avec Hugging Face

Un **Transformer** est une architecture. Un **modèle préentraîné** possède déjà des poids appris. Un **LLM** est un grand modèle de langage. Le terme Transformer s’applique aussi à des modèles de vision ou d’audio.

**Avant de choisir un modèle**, lire sa fiche (*model card*). Vérifier l’auteur, la provenance des poids, la tâche d’entraînement, les langues, les classes, la licence, les limites, le format d’entrée et les ressources nécessaires. Une bonne performance publiée sur un autre domaine ne garantit rien sur nos propres exemples.

| Outil | Ce qu’il fait |
|---|---|
| `pipeline` de Transformers | Enchaîne préparation, inférence et présentation des résultats pour une tâche |
| `AutoTokenizer` | Charge le tokenizer compatible avec le checkpoint texte |
| `AutoImageProcessor` | Prépare les images selon les conventions du modèle |
| `AutoModel` | Donne accès aux représentations du réseau de base |
| `AutoModelForMaskedLM` | Prédit les tokens masqués |
| `AutoModelForCausalLM` | Prédit la suite d’un texte |
| `AutoModelForSeq2SeqLM` | Génère une séquence à partir d’une séquence source avec un encodeur et un décodeur |

Un pipeline scikit-learn s’ajuste aux données d’entraînement avec `fit`. Ici, un pipeline peut exécuter directement un checkpoint déjà entraîné. Le même mot « pipeline » désigne dans les deux cas un enchaînement d’opérations.

#### Mini-démo de remplissage d’un masque

Exemple pédagogique facultatif à exécuter dans un environnement avec Transformers et PyTorch. Le premier lancement télécharge le modèle. La phrase est en anglais pour correspondre au checkpoint choisi.

```python
from transformers import pipeline

completer = pipeline("fill-mask", model="google-bert/bert-base-uncased")
phrase = f"The plant needs {completer.tokenizer.mask_token} to grow."
for proposition in completer(phrase, top_k=3):
    print(proposition["token_str"], round(proposition["score"], 3))
```

On demande les trois tokens les mieux classés. Remplace « plant » par « car » et regarde si les propositions changent. Le score indique la préférence du modèle pour un token dans ce contexte. Plusieurs réponses peuvent être plausibles.

**Classification zero-shot.** On propose au modèle des étiquettes candidates, par exemple « agriculture », « sport » et « informatique », sans l’ajuster sur des exemples de notre propre jeu pour ces classes. Le choix des mots peut influencer la décision. Il faut donc vérifier les erreurs sur des exemples connus.

#### Régler la génération

- **Longueur**. `max_new_tokens` limite le nombre de nouveaux tokens produits.
- **Température**. Avec échantillonnage, une température basse concentre les choix sur les tokens déjà probables. Une valeur plus élevée diversifie les choix. Une température basse ne garantit pas la véracité.
- **Répétition**. `no_repeat_ngram_size=2` empêche de répéter une même paire de tokens dans la séquence concernée. Ce réglage peut aussi empêcher une répétition nécessaire.

### 3.1.8 Évaluer les résultats et préparer la démonstration

Pour un classificateur, nous savons comparer les prédictions aux étiquettes. En génération, plusieurs formulations peuvent être justes. Il faut définir à l’avance un **référentiel** avec des exemples, des réponses acceptables et des critères d’erreur.

| Tâche | Évaluation possible | Limite à surveiller |
|---|---|---|
| Classification d’images ou de sentiments | Exactitude, F1 par classe, matrice de confusion | Une bonne moyenne peut masquer une classe mal reconnue |
| Mot masqué | Présence de la réponse attendue parmi les k premières propositions | Plusieurs mots peuvent convenir |
| Traduction | BLEU, comparaison de groupes de mots avec des références | Une reformulation correcte peut obtenir un score faible |
| Résumé | ROUGE, recouvrement avec un résumé de référence | Des mots communs ne garantissent pas la fidélité aux faits |
| Génération libre | Grille de lecture sur la pertinence, la cohérence et l’exactitude | Un texte fluide peut contenir des affirmations inventées |

Exemple de contrôle de fidélité. Sur les images de feuilles, MobileNetV2 a réussi **81 prédictions sur 90**. Un résumé qui écrit « 81 % de réussite » reprend les bons chiffres, mais change le sens. Il faut vérifier le calcul, ici 90 %.

Un autre modèle peut aider à évaluer une réponse (*LLM as a judge*). Pour savoir si ses notes sont fiables, comparer ses jugements à ceux de personnes compétentes sur un échantillon. Pour des questions documentaires, le **RAG** recherche des extraits et les fournit au générateur. Vérifier séparément que les bons documents ont été retrouvés et que la réponse respecte ces documents.

#### Mettre en pratique les trois familles de Transformers

Pour explorer les trois familles de Transformers, choisis une tâche par famille et varie les types de données. Pour approfondir la comparaison, mesure aussi l’effet du fine-tuning sur une même tâche.

| Piste de démonstration | Entrée | Résultat à examiner |
|---|---|---|
| Encodeur, classification par ViT | Photographies correspondant aux classes du modèle | Classe prédite et erreurs |
| Décodeur, continuation avec GPT-2 | Début d’une phrase en anglais | Cohérence et répétitions de la suite |
| Encodeur-décodeur, traduction | Courtes phrases dans la langue source du modèle | Conservation du sens, des noms et des nombres |

Pour chaque essai, préciser le besoin, justifier le checkpoint, vérifier sa provenance, montrer l’entrée et la sortie, puis commenter une réussite et une limite. Pour comparer plusieurs modèles, leur donner la même tâche et les mêmes exemples avec le prétraitement attendu par chacun. Comparer directement le F1 d’un classificateur au BLEU d’un traducteur n’aurait pas de sens.

### Exercice 3.1

Tu disposes d’un relevé journalier d’humidité, de température et de luminosité dans une serre. Tu veux prédire la température du lendemain à partir des 7 derniers jours.

1. Quelle est la forme d’un lot de 16 fenêtres ? Combien de valeurs le réseau doit-il prédire par fenêtre ?
2. Un collègue propose de fournir aussi la luminosité réellement mesurée le lendemain. Explique le problème.
3. Propose une référence simple et une métrique exprimée en degrés.
4. Tu reçois maintenant la photo d’une feuille. Pour la classer avec un ViT, calcule le nombre de patchs de 16 × 16 dans une image de 128 × 128 sans chevauchement. Explique ce qu’il faut vérifier dans la fiche du modèle avant de l’utiliser.

### QCM 3.1

Choisis une seule réponse par question.

1. **Que conserve l’état caché d’un RNN ?**  
   A. Le fichier original complet · B. Une représentation des étapes déjà lues · C. La réponse réelle du lendemain
2. **À quoi sert la porte d’oubli du LSTM ?**  
   A. À régler la part de mémoire conservée · B. À supprimer des lignes du dataset · C. À mesurer la précision
3. **Pourquoi deux occurrences de « banque » peuvent-elles avoir des vecteurs finaux différents ?**  
   A. Le mot change automatiquement d’identifiant · B. Le lot contient deux phrases · C. Les contextes diffèrent
4. **Que fait le masque causal ?**  
   A. Il supprime la ponctuation · B. Il empêche de consulter les tokens suivants · C. Il gèle les poids
5. **Quelle famille décrit le mieux BERT dans la démonstration du mot masqué ?**  
   A. Encodeur seul · B. Décodeur seul · C. Encodeur-décodeur
6. **Que désigne un checkpoint ?**  
   A. Le nombre de couches · B. Une mesure d’exactitude · C. Un état sauvegardé du modèle
7. **Que faut-il vérifier avant de réutiliser un classificateur d’images ?**  
   A. Seulement le nombre de téléchargements · B. Les classes et le prétraitement attendus · C. Seulement la taille du fichier
8. **Un résumé a un bon score ROUGE. Quel contrôle reste utile ?**  
   A. Vérifier la fidélité des faits au document · B. Ajouter des tokens de remplissage · C. Supprimer la référence

## Partie 3.2 • Automatiser les essais et les suivre avec MLflow

Imagine que tu compares neuf configurations sur des données tabulaires, puis deux réseaux sur des images. **Comment choisir les prochains essais et comment retrouver exactement celui qui a donné le meilleur résultat ?**

| Besoin | Outil ou méthode | Exemple |
|---|---|---|
| Répéter les mêmes transformations dans le bon ordre | Pipeline | Standardiser les Elo avant de lancer le KNN |
| Explorer automatiquement des configurations | AutoML et recherche d’hyperparamètres | Comparer 3, 5 ou 10 voisins |
| Conserver les réglages, les scores et les fichiers de chaque essai | MLflow Tracking | Retrouver la matrice de confusion du CNN |
| Identifier une version précise d’un modèle à réutiliser | Registre de modèles | Charger la version retenue pour une application |

### 3.2.1 Définir ce que l’on cherche à améliorer

L’**AutoML** désigne l’automatisation de certaines décisions d’un projet de machine learning. Il peut aider à choisir un prétraitement, un algorithme ou ses réglages. La recherche d’hyperparamètres en est une application. Il reste à définir le problème, les données utilisables, les erreurs importantes et les ressources disponibles.

- Un **paramètre** est appris pendant l’entraînement. C’est le cas d’un coefficient de régression ou du poids d’un filtre convolutif.
- Un **hyperparamètre** est un réglage de l’apprentissage ou de l’architecture. On peut citer le nombre de voisins, la profondeur maximale d’un arbre ou le taux d’apprentissage.
- Une **configuration** fixe une valeur pour chacun des réglages testés.
- L’**objectif** est la mesure qui sert à départager les configurations. On cherche généralement à maximiser le F1 ou à minimiser une erreur comme la MAE.

**Pourquoi le choix de la mesure change-t-il le résultat ?** Imaginons deux filtres testés sur les mêmes SMS.

| Filtre | Précision sur le spam | Rappel du spam | F1 du spam |
|---|---:|---:|---:|
| A | 100 % | 50 % | 66,7 % |
| B | 80 % | 80 % | 80 % |

Avec la précision seule, A gagne. Avec le F1, B gagne. Si le filtre supprime directement les messages, on peut vouloir limiter en priorité les blocages injustifiés. Si une personne vérifie les alertes, on peut accepter davantage de faux positifs pour manquer moins de spams.

### 3.2.2 Construire une grille et lire les résultats

Une **grille** énumère les valeurs que l’on accepte de tester. Dans une forêt aléatoire, `n_estimators` fixe le nombre d’arbres et `max_depth` leur profondeur maximale. Ces deux réglages ont des rôles différents.

```text
Nombre d’arbres          Profondeurs autorisées     Configurations
100                 →    3, 6, 10                  3
200                 →    3, 6, 10                  3
                                                   ───
                                                   6
6 configurations × 5 tours de validation = 30 entraînements de comparaison
```

On **multiplie** les nombres de possibilités quand on combine les réglages d’un même modèle. On **additionne** les nombres de configurations quand on compare des grilles distinctes pour plusieurs modèles. Dans l’exemple du tennis de table, les trois grilles donnaient 3 + 3 + 3 = 9 possibilités, puis 9 × 5 = 45 entraînements. Le réentraînement final en ajoutait un.

**Régularisation de la régression logistique.** L1 peut ramener certains coefficients à zéro. L2 réduit les coefficients de grande amplitude. Elastic Net combine les deux approches. Dans la régression logistique de scikit-learn, plus `C` est petit, plus la régularisation est forte. Il faut vérifier que le solveur choisi accepte la pénalité demandée.

#### Mini-démo de classification binaire

On utilise le jeu de données `load_breast_cancer` de scikit-learn. Les deux étiquettes valent 0 et 1. Ici, on calcule le F1 de la **classe 1**. Le code affiche son nom pour éviter une interprétation inversée.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

donnees = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    donnees.data, donnees.target, test_size=0.2,
    stratify=donnees.target, random_state=42
)
print("Classe évaluée par le F1", donnees.target_names[1])

pipeline = Pipeline([
    ("echelle", StandardScaler()),
    ("modele", LogisticRegression(max_iter=1000))
])
recherche = GridSearchCV(
    pipeline, {"modele__C": [0.01, 0.1, 1, 10]},
    scoring="f1", cv=5, refit=True
)
recherche.fit(X_train, y_train)
print(recherche.best_params_)
print("F1 moyen en validation", recherche.best_score_)
```

Dans `modele__C`, le double tiret bas relie le nom de l’étape à son réglage. Le pipeline recalcule la moyenne et l’écart-type sur la partie apprentissage de chaque tour. Les quatre valeurs de C donnent 20 entraînements de comparaison et un réentraînement final.

| Attribut | Question à laquelle il répond |
|---|---|
| `best_params_` | Quels réglages ont obtenu la meilleure moyenne ? |
| `best_score_` | Quelle est cette moyenne de validation pour la métrique choisie ? |
| `best_estimator_` | Quel pipeline a été réentraîné sur toutes les données d’entraînement avec ces réglages ? |
| `cv_results_` | Quels résultats, écarts-types et temps de calcul ont été observés pour les autres configurations ? |

**Attention au mot test.** Dans `cv_results_`, la colonne `mean_test_score` désigne la moyenne sur les blocs de validation. Le jeu `X_test` réservé au départ n’a encore servi à aucune décision.

### 3.2.3 Choisir une stratégie selon le budget

Pour une grille de 100 combinaisons avec cinq tours, la recherche exhaustive demande 500 entraînements avant le réentraînement final. Si chaque entraînement dure une minute et que les calculs sont successifs, cela représente 8 h 20. Que faire si on ne dispose que d’une heure ?

| Méthode | Principe | Compromis |
|---|---|---|
| Grid Search | Tester toutes les combinaisons prévues | Lisible sur une petite grille, coûteux quand elle grandit |
| Random Search | Tirer un nombre fixé de combinaisons | Contrôle du nombre d’essais, certaines combinaisons restent inexplorées |
| Successive Halving | Commencer avec peu de ressources par candidat, puis conserver les meilleurs | Un candidat lent à progresser peut être éliminé trop tôt |
| Hyperband | Répéter des sélections successives avec plusieurs répartitions du budget initial | Explore différents compromis entre nombre de candidats et ressources par candidat |
| Optimisation bayésienne | Utiliser les résultats précédents pour proposer des essais prometteurs | Utile lorsque chaque entraînement est coûteux, sans garantie de trouver l’optimum global |

**Exemple simplifié de Successive Halving avec un facteur 3.** Ici, la ressource est le nombre d’époques accordées à chaque réseau.

```text
27 configurations ×  1 époque   → on en garde 9
 9 configurations ×  3 époques  → on en garde 3
 3 configurations ×  9 époques  → on en garde 1
 1 configuration  × 27 époques  → bilan final
```

Le facteur 3 réduit approximativement le nombre de candidats par trois à chaque palier. Selon la méthode, on peut aussi prendre comme ressource le nombre d’exemples ou d’arbres.

#### Les outils de recherche d’hyperparamètres

- **Optuna** organise une recherche appelée *study*. Chaque *trial* propose des réglages, lance une évaluation et renvoie un score. On indique le sens de l’optimisation et un budget. Un mécanisme de *pruning* peut interrompre des essais peu prometteurs si on lui communique des résultats intermédiaires.
- **FLAML** peut comparer plusieurs familles de modèles et leurs réglages sous une contrainte de temps. Un budget de 60 secondes donne le meilleur candidat trouvé pendant cette recherche, selon les données et le matériel utilisés.
- **KerasTuner** permet de faire varier le nombre de couches, les unités, les filtres, les activations ou le taux d’apprentissage. On définit les valeurs possibles et la métrique de validation à privilégier.

Dans l’exemple de classification des feuilles, **EarlyStopping** surveillait la perte de validation d’un réseau pendant son entraînement. Il pouvait arrêter cet essai ou restaurer ses meilleurs poids. Une recherche d’hyperparamètres comparerait, par exemple, plusieurs réseaux avec 16, 32 ou 64 filtres dans la première couche. Les deux mécanismes peuvent fonctionner ensemble.

### 3.2.4 Retrouver un résultat avec MLflow

Imagine deux entraînements nommés « essai final » et « essai final 2 ». Dans trois semaines, comment savoir lequel utilisait 224 pixels, lequel avait la meilleure perte de validation et où retrouver ses poids ? **MLflow Tracking** relie les réglages, les mesures et les fichiers à une exécution identifiable.

```text
Expérience : feuilles de tomates
├── Exécution 1 : CNN maison
│   ├── Paramètres : résolution, nombre de filtres, taille des lots
│   ├── Métriques : perte et exactitude par époque
│   └── Fichiers : courbes, matrice de confusion, modèle
└── Exécution 2 : MobileNetV2
    ├── Paramètres : poids de départ, base gelée, taille des lots
    ├── Métriques : perte et exactitude par époque
    └── Fichiers : courbes, matrice de confusion, modèle
```

| Terme | À retenir | Exemple |
|---|---|---|
| Expérience | Dossier logique regroupant des essais comparables | Classification des feuilles |
| Run | Une exécution particulière | CNN entraîné avec une graine donnée |
| Paramètre de suivi | Réglage enregistré pour cet essai | `batch_size = 32` |
| Métrique | Nombre mesuré, éventuellement à plusieurs étapes | Perte de validation à chaque époque |
| Tag | Information descriptive pour classer et filtrer | Source des données ou famille du modèle |
| Artefact | Fichier produit pendant l’exécution | Matrice de confusion au format PNG |
| Signature | Description des entrées et sorties attendues | Noms et types des colonnes, forme des prédictions |
| Registre | Ensemble de modèles nommés et versionnés | Version précise retenue pour une application |

**Le mot paramètre a deux sens ici.** Dans un réseau, on parle des poids appris. Dans le suivi d’expérience, on enregistre généralement sous « paramètres » les choix de configuration. Les poids appris sont conservés avec le modèle.

### 3.2.5 Du script Python au modèle enregistré

La démonstration guidée avance par étapes. On commence par un script de référence qui fonctionne, puis on ajoute le suivi. Garder les mêmes données et réglages permet de voir ce que MLflow apporte à l’expérience.

1. Préparer un dossier de projet, un environnement virtuel et les dépendances.
2. Exécuter le pipeline de référence et vérifier qu’il produit des prédictions.
3. Choisir l’expérience, donner un nom au run et enregistrer les réglages et métriques.
4. Ajouter les fichiers utiles, par exemple le rapport et la matrice de confusion.
5. Conserver le pipeline avec sa signature, retrouver le run et vérifier que le modèle rechargé reproduit ses prédictions.
6. Si le modèle doit être partagé ou réutilisé, identifier sa version dans le registre.

**Exemple local facultatif.** Ce bloc reprend les variables de la mini-démo précédente. Il nécessite MLflow en plus de scikit-learn. On suppose que le choix du modèle est terminé avant d’ouvrir le jeu de test.

```python
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

meilleur = recherche.best_estimator_
mlflow.set_experiment("classification-tabulaire")
with mlflow.start_run(run_name="logistique-selectionnee") as run:
    mlflow.set_tag("donnees", "sklearn.load_breast_cancer")
    mlflow.log_params(recherche.best_params_)
    mlflow.log_param("graine_separation", 42)
    mlflow.log_param("nombre_de_plis", recherche.n_splits_)
    mlflow.log_metric("f1_validation", recherche.best_score_)

    predictions = meilleur.predict(X_test)
    mlflow.log_metric("f1_test", f1_score(y_test, predictions))
    matrice = ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    mlflow.log_figure(matrice.figure_, "matrice.png")
    plt.close(matrice.figure_)

    exemple = X_train.head(3)
    signature = infer_signature(exemple, meilleur.predict(exemple))
    modele_sauve = mlflow.sklearn.log_model(
        meilleur, name="pipeline", signature=signature
    )
    print("Exécution", run.info.run_id)

recharge = mlflow.sklearn.load_model(modele_sauve.model_uri)
assert (recharge.predict(exemple) == meilleur.predict(exemple)).all()
```

Ici, le run résume la sélection finale. Pour garder une ligne par configuration, on peut aussi enregistrer les scores de validation de chaque candidat dans des runs distincts. Inutile de recalculer le score du test final pour chacun.

**Signature et modèle.** `infer_signature` déduit le format à partir d’exemples. C’est `log_model` qui enregistre le modèle. La signature ne contient pas tout le jeu d’apprentissage. Elle aide à repérer une colonne absente ou un type incompatible, sans détecter toutes les erreurs de sens, par exemple une surface saisie en pieds carrés au lieu de mètres carrés.

**Dans l’interface locale**, ouvrir la même destination de suivi que celle du script, sélectionner l’expérience, puis comparer les runs. Vérifier la métrique, la période des données et le découpage avant de trier. Le dernier run par date peut être moins performant qu’un essai précédent. L’enregistrement dans le registre permet d’identifier une version, mais sa mise à disposition dans une application demande une étape de déploiement.

### 3.2.6 Place de MLflow dans un projet de données

Dans un projet de données, plusieurs sources peuvent alimenter le même modèle. Les données passent alors par différentes étapes de préparation.

```text
Sources → Bronze → Silver → Gold → Entraînement → Modèle validé → API ou application
           brut    nettoyé   prêt         │              ↑
                                          └→ MLflow → version retenue
```

- **Bronze, Silver et Gold** désignent des niveaux de préparation. Un stockage objet comme MinIO peut héberger les fichiers. Parquet est un format en colonnes utile pour les traitements analytiques.
- **Orchestration**. Un outil comme Airflow planifie les tâches et leurs dépendances. Par exemple, lancer l’entraînement après les contrôles de qualité.
- **Suivi et versionnement**. MLflow conserve les essais et permet de retrouver le modèle sélectionné. Une API peut ensuite exposer ses prédictions et une application Streamlit les présenter.
- **CI/CD**. Des tests automatisés peuvent vérifier qu’un changement de code ne casse pas le chargement du modèle ou la forme des prédictions.

Ce schéma présente le contexte d’utilisation. La démonstration locale peut se limiter à un pipeline, un run, des métriques, un artefact et un modèle que l’on sait recharger.

### Exercice 3.2

Pour prédire le résultat de matchs de tennis de table, tu compares deux grilles. Pour le KNN, tu testes 3, 5 et 9 voisins. Pour Random Forest, tu testes 100 ou 200 arbres avec une profondeur de 3, 6 ou 10. Chaque configuration passe par cinq validations chronologiques.

1. Calcule le nombre de configurations puis le nombre d’entraînements avant et après le réentraînement final.
2. Si tu ne peux effectuer que 20 entraînements de comparaison, combien de configurations complètes peux-tu tester ? Propose une stratégie.
3. Donne deux paramètres, deux métriques et un artefact à enregistrer pour retrouver l’essai retenu.
4. Un modèle obtient 54 % en validation sur les matchs de juin à septembre. Un autre obtient 57 % sur les seuls matchs de juin. Explique pourquoi tu ne peux pas encore conclure que le second est meilleur.

### QCM 3.2

1. **Quel élément est appris pendant l’entraînement d’une régression logistique ?**  
   A. Le nombre de plis · B. Un coefficient du modèle · C. La liste des valeurs de C à tester
2. **Que représente le meilleur score de GridSearchCV avec cinq plis ?**  
   A. Le score du dernier pli · B. Le résultat sur le test final · C. La meilleure moyenne de validation selon la métrique choisie
3. **Pourquoi utiliser une recherche aléatoire sur une grande grille ?**  
   A. Pour limiter le nombre de configurations essayées · B. Pour garantir le meilleur résultat possible · C. Pour supprimer la validation
4. **Avec 27 candidats et un facteur de réduction de 3, combien restent après la première sélection idéale ?**  
   A. 24 · B. 9 · C. 3
5. **Que conserve-t-on comme artefact ?**  
   A. Le nombre de voisins · B. Le rappel moyen · C. Le fichier image de la matrice de confusion
6. **Quel est le rôle de la signature d’un modèle ?**  
   A. Décrire le format attendu des entrées et sorties · B. Sélectionner la meilleure époque · C. Remplacer les poids appris
7. **À quoi sert le registre de modèles ?**  
   A. À nettoyer les données · B. À retrouver les versions d’un modèle identifié · C. À créer automatiquement les étiquettes
8. **Que surveille EarlyStopping dans l’exemple des feuilles de tomates ?**  
   A. Le résultat du test final · B. Le nombre de photos téléchargées · C. La perte de validation pendant un entraînement

## Partie 4.1 • Choisir et évaluer une solution IA

Reconnaître une maladie sur une feuille de tomate, rédiger une observation et la traduire sont trois tâches distinctes. Pour les intégrer à une application, deux questions se posent. **Quelle solution peut réellement fonctionner dans l’environnement prévu ? Comment démontrer qu’elle rend le service attendu ?**

### 4.1.1 Cadrer le projet avant de choisir un modèle

Imagine qu’une coopérative veuille aider ses techniciens à repérer des maladies dans les serres. Une application doit fonctionner sur des sites où la connexion est intermittente. Cette seule information change déjà les solutions envisageables.

| Question à poser | Conséquence sur le projet |
|---|---|
| De quelle infrastructure dispose-t-on déjà ? | Recenser les serveurs, les ressources CPU ou GPU, les services cloud et les quotas existants |
| Quelles données peuvent sortir du site ? | Identifier les informations sensibles, les accès autorisés et les traitements permis |
| Comment la tâche est-elle réalisée actuellement ? | Définir un point de comparaison, par exemple le temps de tri et le nombre de cas manqués |
| Quelle erreur gêne le plus l’utilisateur ? | Choisir les métriques et déterminer les cas à faire vérifier |
| Quand faut-il une réponse ? | Distinguer une prédiction immédiate sur le terrain d’un traitement groupé le soir |
| Que coûtera la solution après la démonstration ? | Compter les appels, le calcul, le stockage et la maintenance |

**Attention au mot classification.** Classer des données en « publiques », « internes » ou « confidentielles » sert à décider où elles peuvent circuler. Classer une feuille en « saine », « mildiou » ou « alternariose » est la tâche prédictive du modèle.

#### Trois modes d’utilisation

| Option | Exemple | Point à vérifier |
|---|---|---|
| Exécution locale | Le téléphone classe une photo hors connexion | Mémoire, rapidité et mise à jour des poids |
| Service interne ou cloud déjà disponible | Un serveur de la coopérative reçoit les photos autorisées | Accès, capacité et disponibilité du réseau |
| API d’un fournisseur externe | Un service traduit les observations autorisées | Données transmises, coût par appel, délai et dépendance au service |

**Où s’exécute le modèle ?** et **qui l’a entraîné ?** sont deux questions indépendantes. Dans l’exemple agricole, les poids viennent de dépôts publics et les prédictions ont été calculées localement. Un modèle préentraîné téléchargé une fois peut donc fonctionner hors connexion si toutes ses ressources sont présentes. Une API peut également être hébergée en interne.

**Exemple de décision.** Dans une serre sans réseau, la classification indispensable sur place peut rester locale. La génération du compte rendu peut attendre le retour de la connexion. Il faut encore déterminer si les observations écrites peuvent être envoyées au service choisi.

### 4.1.2 Décomposer une demande en tâches mesurables

Un journaliste sportif peut combiner un tableau d’affichage, une conférence de presse et des articles. Le mot « assistant » cache plusieurs opérations dont les erreurs sont différentes.

```text
Photo du tableau → lecture des caractères (OCR) → score et noms ─┐
Audio            → reconnaissance de la parole → transcription ─┼→ faits à vérifier
Articles         → recherche de passages       → extraits ──────┘         ↓
                                                            rédaction d’un brouillon
                                                                         ↓
                                                              relecture et publication
```

Si le brouillon annonce 3–1 au lieu de 3–2, commence par vérifier le score extrait de l’image. Si l’OCR donnait déjà 3–1, changer le modèle de rédaction risque de laisser l’erreur intacte. Si l’OCR donnait 3–2, vérifie les passages transmis et la génération.

Pour un assistant de maintenance informatique, la démarche est similaire. Retrouver la documentation d’une application, expliquer une fonction et modifier un système sont trois actions distinctes. La dernière suppose des autorisations et des tests adaptés.

**Choisir un premier modèle.** Sur des données tabulaires, une régression logistique ou une forêt aléatoire fournit un premier repère. Pour des images, les convolutions ou un encodeur visuel exploitent les relations spatiales. Pour un texte, on peut comparer une représentation TF-IDF à un encodeur contextuel. Le choix dépend de la tâche, des données et des contraintes de calcul.

### 4.1.3 Comparer une baseline et un Transformer

**Analyse de sentiments.** On cherche à déterminer si un avis est positif ou négatif. Les deux approches doivent recevoir les mêmes avis de test et utiliser la même définition des classes.

```text
                         ┌→ TF-IDF → régression logistique ──────┐
Avis de test identiques ─┤                                       ├→ comparer aux étiquettes
                         └→ tokenizer → encodeur spécialisé ─────┘
```

Dans la première branche, le vocabulaire et les poids TF-IDF sont appris uniquement sur l’entraînement. Dans la seconde, on charge un tokenizer et un modèle de classification compatibles, par exemple un DistilBERT déjà adapté à l’analyse de sentiments dans la langue des avis.

| Avis fictif | Difficulté à examiner |
|---|---|
| « Le service est rapide. » | Opinion positive explicite |
| « Le service est loin d’être rapide. » | La tournure inverse le sens attendu |
| « Bravo, encore deux heures d’attente ! » | Ironie |
| « Produit excellent, livraison catastrophique. » | Avis mixte, consigne d’annotation à préciser |

Un modèle par mots isolés peut attribuer une importance excessive à « rapide ». Des paires de mots peuvent l’aider. Un encodeur contextuel peut exploiter des relations plus longues. Il faut examiner les erreurs réelles avant de conclure à un avantage.

**Contrôle essentiel.** Si un modèle code « positif » par 1 et l’autre par 0, aligne les noms de classes avant de calculer les scores. Un score de confiance élevé sur une phrase ne mesure pas l’exactitude sur tout le jeu de test.

#### Construire un référentiel d’évaluation

Un référentiel rassemble des entrées représentatives, les réponses attendues ou acceptables et les règles qui servent à juger les sorties.

1. Recueillir des cas ordinaires et difficiles dans le contexte cible. Inclure des fautes, du bruit, des phrases ambiguës ou des classes rares si ces cas existent réellement.
2. Préciser les critères avec une personne qui connaît le métier. Par exemple, comment classer un avis qui critique uniquement la livraison ?
3. Fixer un jeu de test commun et conserver les cas utilisés pour régler le modèle dans un ensemble distinct.
4. Comparer les erreurs, le F1 par classe, le temps de réponse et les ressources sur le même matériel. Pour la vitesse, distinguer le premier chargement des prédictions suivantes.

Des exemples synthétiques aident à tester une situation précise. Si tous les exemples sont propres et rédigés sur le même modèle, ils peuvent donner une image trop favorable des performances. Quelques phrases suffisent à illustrer une méthode. Pour conclure sur l’usage réel, il faut un échantillon plus représentatif.

### 4.1.4 Classes fixes, zero-shot et fine-tuning

Supposons que tu possèdes un modèle qui reconnaît mille catégories d’objets. Les trois maladies ou états de feuilles que tu veux distinguer ne figurent pas forcément parmi ses sorties. Comment procéder ?

| Situation | Approche | Ce qui change |
|---|---|---|
| Les catégories attendues sont déjà couvertes | Inférence directe | On applique le modèle et son prétraitement |
| On veut essayer de nouvelles catégories décrites en texte, sans exemples annotés de la tâche | Classification zero-shot avec un modèle compatible | On fournit les descriptions candidates |
| On dispose de photos étiquetées | Transfert avec base gelée | On entraîne une nouvelle tête de classification |
| On veut aussi spécialiser les représentations | Fine-tuning | On ajuste certains poids préentraînés |

#### Comment CLIP peut-il choisir une classe proposée par l’utilisateur ?

CLIP possède un encodeur d’images et un encodeur de textes. Son préentraînement aligne les deux types de représentations dans un espace commun. On peut alors comparer une photo à plusieurs descriptions.

```text
Photo de feuille → encodeur image → vecteur de la photo ────────────┐
                                                                    ├→ similarités
Descriptions     → encodeur texte → un vecteur par description ─────┘
```

Exemple fictif avec des scores de similarité inventés pour expliquer le classement.

| Description candidate | Similarité |
|---|---:|
| Une feuille de tomate saine | 0,18 |
| Une feuille de tomate atteinte de mildiou | 0,31 |
| Une feuille de tomate atteinte d’alternariose | 0,27 |

La description « mildiou » arrive en tête. **0,31 ne signifie pas 31 % de probabilité de maladie.** Le classement peut changer si les descriptions changent. Si la vraie catégorie est absente, le modèle peut tout de même désigner celle qui ressemble le plus à la photo.

**Zero-shot** signifie ici qu’on n’a fourni aucun exemple annoté pour adapter le modèle à cette nouvelle tâche. Donner quelques exemples dans le contexte correspond au *few-shot prompting*. Ajuster les poids par entraînement correspond au fine-tuning. Un ViT classique à sortie fixe ne devient pas un classificateur zero-shot simplement parce qu’on renomme ses catégories.

#### Application à la classification des feuilles

| Variante de DeiT | Bonnes réponses sur 90 | Exactitude | F1 macro |
|---|---:|---:|---:|
| Base gelée, tête entraînée | 75 | 83,3 % | 0,830 |
| Dernier bloc ajusté avec la tête | 80 | 88,9 % | 0,889 |

Les cinq bonnes réponses supplémentaires représentent **5,6 points de pourcentage**. La seconde phase ajoute quatre époques d’entraînement. Pour mieux isoler l’effet du dégel, on pourrait entraîner en parallèle une copie qui garde la base gelée pendant ces quatre époques. Il faudrait choisir les réglages sur la validation et conserver un test indépendant pour une nouvelle comparaison.

### 4.1.5 Choisir et vérifier un checkpoint

Deux variantes de BERT peuvent partager une architecture proche et avoir acquis un vocabulaire ou des usages différents. BioBERT et FinBERT illustrent l’adaptation à des domaines biomédicaux et financiers. Il faut vérifier si le checkpoint exact est aussi adapté à la tâche demandée, par exemple la classification de sentiments, et à la langue du texte.

**Lecture d’une fiche de modèle.** Identifier le dépôt et son auteur, la révision, la licence, les données de préentraînement ou d’adaptation, les entrées attendues, la sortie, les limites et la méthode d’évaluation. Une API de métadonnées peut faciliter la collecte de ces informations. Les téléchargements renseignent sur la popularité. Ils ne mesurent pas la qualité pour notre projet.

Dans l’exemple agricole, la révision fixe la version des fichiers téléchargés. Une empreinte SHA-256 permet de comparer le contenu reçu à l’empreinte annoncée. Cela vérifie l’intégrité du fichier par rapport à cette référence. Il reste à examiner sa provenance et ses performances.

### 4.1.6 Générer, traduire et transcrire

#### Décodeur et stratégies de génération

Un modèle causal propose à chaque étape une distribution sur le prochain token. La stratégie de décodage indique comment choisir la suite.

| Token possible après « La feuille est » | Probabilité fictive |
|---|---:|
| verte | 0,50 |
| jaune | 0,30 |
| sèche | 0,15 |
| petite | 0,05 |

- **Décodage glouton** (*greedy*). On choisit le token le plus probable à chaque étape, ici « verte ». Cela ne garantit pas la meilleure phrase complète.
- **Échantillonnage top-k**. Avec k = 2, on tire parmi « verte » et « jaune » après avoir recalculé leurs probabilités relatives.
- **Échantillonnage par noyau** (*nucleus*, top-p). Avec p = 0,90, les deux premiers tokens totalisent 0,80. Il faut ajouter « sèche » pour atteindre 0,95. Le nombre de candidats varie selon la distribution.
- **Température**. Pendant l’échantillonnage, elle permet de concentrer ou d’étaler les probabilités. Une température plus faible ne garantit pas la fidélité aux faits.

Dans l’exemple agricole avec SmolLM2, la consigne ouverte conserve les deux nombres mais répète les observations. La consigne en une phrase garde les 12 plants et oublie les 3 plants touchés. Pour évaluer un compte rendu, on doit donc vérifier séparément la longueur, les faits conservés et les ajouts injustifiés.

#### Encodeur-décodeur et traduction

Pour traduire, l’encodeur représente la phrase source et le décodeur produit la phrase dans la langue cible. On peut essayer un checkpoint adapté directement. Un **autoencodeur** apprend généralement à reconstruire son entrée ou une version corrigée de celle-ci. Le terme **encodeur-décodeur** décrit plus largement une organisation qui permet, entre autres, la traduction.

Dans la démo agricole, le F1 lexical moyen vaut 0,875 pour T5 et 0,539 pour FLAN-T5 sur six phrases. T5 reprend cinq références après normalisation mais traduit mal le verbe « arroser ». Pour contrôler le sens, regarde particulièrement les actions, quantités, noms et négations. Ces six phrases ne permettent pas d’établir un classement général des modèles.

#### Audio et reconnaissance automatique de la parole

Un modèle comme Whisper peut encoder les caractéristiques d’un signal audio et générer une transcription. Pour comparer deux tailles de modèle, utiliser les mêmes enregistrements et une transcription de référence, puis examiner les erreurs sur les accents, les dialectes, les noms propres et les passages bruités.

**Exemple de mesure complémentaire.** Le taux d’erreur sur les mots (*WER*) additionne les substitutions, suppressions et insertions, puis divise le total par le nombre de mots de la référence.

```text
Référence     les trois feuilles sont jaunes
Transcription les deux  feuilles sont jaunes
```

Un mot remplacé sur cinq donne 20 % de WER. Ici, cette seule erreur change la quantité rapportée. Une mesure globale doit être complétée par une vérification des informations importantes.

### 4.1.7 Du document à la réponse avec le RAG

Un **RAG** associe la recherche d’informations dans un référentiel documentaire et la génération d’une réponse. Un assistant de veille peut ainsi consulter les passages pertinents d’un corpus mis à jour.

```text
Préparation du référentiel
Documents → découpage en passages → vecteurs + source + date → index
                                                               ↑
Question → vecteur de recherche ────────────────────────────────┘
                         ↓
           passages les plus pertinents
                         ↓
           question + passages → LLM → réponse à vérifier avec les sources
```

**Pourquoi le découpage compte.** Imaginons deux lignes d’un rapport. La première indique « 81 prédictions correctes ». La suivante précise « sur 90 feuilles de test ». Si le moteur ne remonte que la première, le modèle pourrait confondre 81 réussites avec 81 %. Conserver le titre, le tableau et son unité dans un même passage aide à préserver le sens.

| Résultat observé | Première vérification |
|---|---|
| Le bon passage est absent des résultats | Examiner l’index, le découpage et la recherche |
| Le passage est présent mais la réponse donne un mauvais nombre | Examiner la génération et le calcul |
| Deux versions d’un document se contredisent | Vérifier les dates et les règles de sélection de la source |
| Aucun document ne contient la réponse | Signaler que les sources disponibles ne suffisent pas |

Le référentiel **documentaire** fournit les informations à consulter. Le référentiel **d’évaluation** contient les questions tests, les passages attendus et les critères de réussite. Ce sont deux usages différents du mot référentiel.

### 4.1.8 De l’entraînement au suivi avec MLflow

Le [suivi des expériences avec MLflow](#325-du-script-python-au-modèle-enregistré) permet de retrouver un essai et de reproduire son résultat. On part d’un script de référence, puis on ajoute le suivi des paramètres et des métriques, la sauvegarde des artefacts et le rechargement du modèle.

Dans une boucle PyTorch, un chargeur de données prépare les lots. Le mélange concerne généralement l’entraînement. Une graine facilite la répétition de l’expérience. Le modèle et les tenseurs utilisés ensemble doivent être sur le même périphérique de calcul.

```text
Entraînement → model.train() → prédiction → perte → gradients → mise à jour
Validation   → model.eval()  → prédiction sans gradient → mesures → suivi
```

**À retenir.** En PyTorch, `model.train()` active le comportement d’entraînement de certaines couches comme le dropout. Les poids changent lors de la mise à jour par l’optimiseur. `model.eval()` active le mode évaluation. `torch.no_grad()` évite séparément de calculer les gradients pour les prédictions.

| Élément à suivre | Exemple pour la démo agricole |
|---|---|
| Expérience | Classification des feuilles avec DeiT |
| Runs | Base gelée puis dernier bloc ajusté |
| Paramètres et tags | Révision du checkpoint, graine, couches entraînables, taux d’apprentissage |
| Métriques | Perte de validation par époque, F1 macro et exactitude finale |
| Artefacts | Matrice de confusion, liste des classes et sélection des images |
| Modèle à recharger | Réseau avec ses poids, sa préparation d’image et l’ordre des étiquettes |

Le tableau illustre le suivi d’une expérience sur des images. La [partie 4.2.4](#424-du-réglage-au-modèle-sauvegardé) applique la même démarche à des données tabulaires.

### Exercice 4.1

Une coopérative souhaite produire un compte rendu à partir de photos de feuilles et de notes vocales. Internet est instable dans les serres. Les photos doivent rester sur le site. Les notes contiennent parfois un nombre précis de plants touchés.

1. Découpe la demande en trois tâches et précise l’entrée et la sortie de chacune.
2. Choisis où exécuter chaque étape et justifie tes choix avec les contraintes disponibles.
3. Propose un test pour détecter les erreurs sur les nombres dans les transcriptions.
4. L’assistant confond 81 bonnes réponses sur 90 avec 81 %. Comment vérifier si l’erreur vient de la recherche documentaire ou de la génération ?
5. Choisis deux paramètres, deux métriques et un artefact à conserver pour comparer deux essais de classification.

### QCM 4.1

Choisis une seule réponse par question.

1. **Une application doit reconnaître une feuille dans une serre sans connexion. Quel point vérifier en premier ?**  
   A. Le nombre de téléchargements du modèle · B. La possibilité d’exécuter le traitement sur le matériel disponible · C. La couleur de l’interface
2. **Que faut-il conserver pour comparer équitablement TF-IDF et un Transformer sur des avis ?**  
   A. Les mêmes avis de test et les mêmes règles d’annotation · B. Le même tokenizer · C. Le même nombre de poids
3. **Comment CLIP peut-il choisir entre des descriptions de classes inédites ?**  
   A. En renommant les sorties d’un CNN · B. En réentraînant toujours le réseau · C. En comparant les représentations de l’image et des textes
4. **Avec les probabilités 0,50, 0,30, 0,15 et 0,05, combien de candidats faut-il pour atteindre top-p = 0,90 ?**  
   A. Deux · B. Trois · C. Quatre
5. **Que montre une empreinte de fichier conforme à celle du dépôt ?**  
   A. Le contenu reçu correspond à la référence contrôlée · B. Le modèle est précis · C. Le modèle convient à toutes les langues
6. **Dans un RAG, le bon passage est absent des documents transmis au modèle. Que vérifier en premier ?**  
   A. La couleur des graphiques · B. Le nombre d’époques du CNN · C. Le découpage et la recherche
7. **Une transcription remplace « trois » par « deux » dans une phrase de cinq mots. Quel est le WER si tout le reste est exact ?**  
   A. 5 % · B. 20 % · C. 40 %
8. **Que fait `model.train()` en PyTorch ?**  
   A. Il active le mode entraînement · B. Il met à jour tous les poids à lui seul · C. Il calcule la matrice de confusion

## Partie 4.2 • Comprendre et comparer les classifieurs

Reprenons le tennis de table. Pour annoncer le vainqueur, tu peux pondérer les indices, chercher des matchs similaires ou poser une suite de questions. Ces trois raisonnements correspondent à trois familles de modèles.

### 4.2.1 Pondérer les indices

La **régression logistique** sert à classer. Elle multiplie chaque variable par un coefficient appris, additionne les contributions et ajoute une constante. La fonction **sigmoïde** transforme ce score en une probabilité estimée entre 0 et 1.

```text
Elo A, Elo B, compétition encodée
              ↓
      somme pondérée z
              ↓
      p = 1 / (1 + exp(-z))
              ↓
    comparaison avec un seuil
```

Si B est codé 1 et que le modèle estime P(B) à 0,62, un seuil de 0,50 conduit à prédire B. Ce nombre concerne un match. L’accuracy mesure la proportion de réponses correctes sur un ensemble de matchs dont on connaît les résultats.

La **régularisation** limite l’amplitude des coefficients. Avec la paramétrisation de scikit-learn utilisée ici, diminuer `C` renforce cette contrainte. Les coefficients sont appris pendant `fit`. La valeur de `C` est un **hyperparamètre** que l’on peut choisir par validation croisée. Pour plusieurs classes, on peut calculer un score par classe puis utiliser softmax pour obtenir des probabilités dont la somme vaut 1.

### 4.2.2 Chercher les voisins ou poser des questions

**KNN** conserve les exemples d’entraînement. Pour un nouveau match, il calcule les distances et consulte les k plus proches. Si trois voisins sur cinq ont vu B gagner, le vote uniforme donne B. Avec `weights="distance"`, les matchs les plus proches pèsent davantage.

Pourquoi standardiser ? Dans une distance euclidienne, un écart de 100 points Elo contribue pour 10 000 à la somme des carrés. Un écart de 1 sur une colonne binaire contribue pour 1. Le choix de l’échelle change donc les voisins. On ajuste le scaler uniquement sur les données d’entraînement de chaque pli.

Un **arbre de décision** apprend des questions qui séparent progressivement les classes. Voici un exemple fictif.

```text
Écart Elo A moins Elo B supérieur à 80 ?
├── Oui → 18 victoires de A sur 20 → A
└── Non → écart inférieur à -40 ?
          ├── Oui → 14 victoires de B sur 16 → B
          └── Non → 8 victoires de A sur 15 → A
```

Pour choisir une coupure, l’arbre cherche à réduire le mélange des classes dans les deux groupes obtenus, en tenant compte de leur taille. Les critères de Gini et d’entropie mesurent ce mélange. Les règles viennent des exemples. Un système expert utilise des règles écrites à l’avance.

Une feuille contenant un seul match est parfaitement pure. Elle donne pourtant très peu d’indices sur le prochain match. Limiter la profondeur (`max_depth`), imposer un effectif minimal pour diviser un nœud (`min_samples_split`) ou conserver plusieurs exemples par feuille (`min_samples_leaf`) aide à contrôler le surapprentissage.

Une **forêt aléatoire** construit plusieurs arbres avec des tirages d’observations et des sous-ensembles de variables. Dans scikit-learn, elle moyenne les probabilités des arbres et retient la classe la plus probable. `n_estimators` règle leur nombre et `max_features` le nombre de variables examinées à chaque division. Multiplier les arbres augmente aussi le temps de calcul.

### 4.2.3 Choisir les premiers essais

| Modèle | Idée à retenir | Réglage à examiner |
|---|---|---|
| Régression logistique | Combiner les indices sur une échelle linéaire avant la sigmoïde | Régularisation |
| KNN | Comparer aux exemples proches | Nombre de voisins, distance et pondération |
| Arbre | Apprendre des seuils lisibles | Profondeur et taille des feuilles |
| Forêt aléatoire | Combiner des arbres différents | Nombre et profondeur des arbres |
| SVM | Chercher une frontière avec une grande marge entre classes | Noyau et pénalité C |
| Naive Bayes | Combiner les fréquences des indices selon la classe | Lissage |

Le **SVM** s’appuie surtout sur les observations proches de la frontière, les vecteurs de support. Le noyau linéaire convient souvent à une première comparaison sur du texte vectorisé. Le noyau RBF permet une frontière courbe. Son paramètre `gamma` règle la portée de l’influence d’un point.

Pour reconnaître la langue d’un message, **Naive Bayes** combine la fréquence initiale de chaque langue avec la vraisemblance des mots dans cette langue. Il suppose les indices indépendants une fois la classe connue. Le lissage évite qu’un seul mot jamais vu dans une classe annule son score. Sur des messages courts, comparer Naive Bayes et un SVM linéaire sur les mêmes plis permet de vérifier lequel fonctionne le mieux.

### 4.2.4 Du réglage au modèle sauvegardé

Dans le jeu de données `load_breast_cancer` de scikit-learn, chaque ligne décrit un échantillon par 30 mesures. La classe 1 correspond à « bénin ». Le F1 binaire par défaut porte donc sur cette classe.

```text
569 observations
├── 455 pour apprendre
│   ├── 3 valeurs de C × 5 plis
│   └── 2 nombres d’arbres × 3 profondeurs × 5 plis
│       ↓
│   45 entraînements de validation au total
│       ↓
│   réentraînement de chaque gagnant sur les 455 lignes
│       ↓
│   MLflow conserve les deux pipelines et leur F1 moyen
└── 114 pour évaluer le pipeline choisi
```

**GridSearchCV** essaie les réglages. **MLflow** garde une trace des recherches. Un identifiant de run distingue deux exécutions, même si les résultats sont identiques. La graine `random_state=42` reproduit le découpage à données identiques. `stratify=y` préserve les proportions des classes.

Retrouver un score indique comment un essai a réussi. Retrouver le pipeline permet de prédire à nouveau. Sa **signature** décrit les entrées et sorties attendues. La standardisation est déjà incluse dans le pipeline logistique sauvegardé. Une deuxième standardisation modifierait les valeurs présentées au modèle.

### Exercice 4.2

Un arbre obtient 100 % à l’entraînement et 74 % en validation. Une forêt obtient 94 % et 82 %. Explique lequel tu retiendrais provisoirement, quel réglage tu testerais sur l’arbre et quelles traces conserver pour refaire la comparaison.

### QCM 4.2

1. **Que fait une diminution de C dans la régression logistique de cet exemple ?**  
   A. Elle ajoute des voisins · B. Elle renforce la régularisation · C. Elle augmente le nombre de plis
2. **Pourquoi l’échelle compte-t-elle pour KNN ?**  
   A. Elle peut changer les voisins retenus · B. Elle modifie les étiquettes · C. Elle fixe le nombre de classes
3. **Quel réglage empêche de créer une feuille avec une seule observation ?**  
   A. `n_estimators=100` · B. `random_state=42` · C. `min_samples_leaf=5`
4. **Que faut-il comparer pour choisir le modèle avant le test final ?**  
   A. Les identifiants des runs · B. Les F1 moyens sur les mêmes plis · C. Les tailles des fichiers

## Partie 4.3 • Découvrir des associations et segmenter les clients

Un magasin possède les tickets de caisse de ses clients. Il veut savoir quels articles sont souvent achetés ensemble, quels clients se ressemblent et qui acceptera une offre. Les mêmes données peuvent alimenter trois démarches.

| Question | Unité observée | Méthode | Résultat |
|---|---|---|---|
| Que trouve-t-on ensemble ? | Panier | Règles d’association | Produits associés |
| Qui se ressemble ? | Client | Clustering | Groupes de profils |
| Qui acceptera ? | Client avant la campagne | Classification supervisée | Probabilité estimée de souscription |

### 4.3.1 Passer du ticket à une table de présence

Deux lignes « lait » peuvent représenter deux achats réels. Avant de supprimer un doublon, demande-toi ce que représente une ligne. Pour rechercher la présence de produits, on regroupe les lignes par ticket et on marque chaque produit présent une seule fois.

| Ticket | Contenu | Pain | Lait | Pâtes |
|---|---|---:|---:|---:|
| 1 | Pain, lait, lait | 1 | 1 | 0 |
| 2 | Lait, pâtes | 0 | 1 | 1 |
| 3 | Pain | 1 | 0 | 0 |

Un ticket peut activer plusieurs colonnes à la fois. On parle d’encodage **multi-hot**. Pour étudier les quantités vendues, conserve séparément les nombres d’unités.

### 4.3.2 Lire une règle avec trois indicateurs

Sur **100 tickets**, 40 contiennent du pain, 50 du lait et 30 les deux. Dans la règle `pain → lait`, le pain est l’**antécédent** et le lait le **conséquent**. La flèche indique dans quel sens on pose la question. Elle ne donne aucun ordre chronologique.

| | Avec lait | Sans lait | Total |
|---|---:|---:|---:|
| Avec pain | 30 | 10 | 40 |
| Sans pain | 20 | 40 | 60 |
| Total | 50 | 50 | 100 |

1. Le **support** mesure la fréquence du couple dans tous les tickets. On trouve les deux produits dans 30 / 100 = **30 %** des paniers.
2. La **confiance** mesure la fréquence du lait parmi les tickets contenant du pain. On obtient 30 / 40 = **75 %**.
3. Le **lift** compare cette fréquence à celle du lait dans tous les tickets. On obtient 0,75 / 0,50 = **1,5**.

Le lait apparaît donc 1,5 fois aussi souvent dans les paniers avec pain que dans l’ensemble des paniers. Cela représente 25 points de pourcentage de plus. Un lift proche de 1 indique peu de différence. En dessous de 1, les produits apparaissent ensemble moins souvent qu’attendu sous indépendance.

**Que change le sens de la règle ?** Pour `lait → pain`, la confiance devient 30 / 50 = 60 %. Le support reste à 30 % et le lift vaut toujours 0,60 / 0,40 = 1,5. Le dénominateur de la confiance est toujours le nombre de paniers contenant l’antécédent.

### 4.3.3 Trouver des règles avec Apriori

```text
Lignes de tickets → regroupement par transaction → table de présence
                                                        ↓
                                     Apriori cherche les ensembles fréquents
                                                        ↓
                                      génération des règles orientées
                                                        ↓
                                   filtrage et interprétation métier
```

**Apriori** exploite une idée simple. Si seuls 5 % des tickets contiennent des pâtes, au maximum 5 % contiennent à la fois des pâtes et de la sauce. Avec un seuil de support de 10 %, on peut écarter toutes les combinaisons contenant des pâtes.

Exemple avec la bibliothèque `mlxtend` et une liste de paniers appelée `transactions`.

```python
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

encodeur = TransactionEncoder()
presence = encodeur.fit_transform(transactions)
table = pd.DataFrame(presence, columns=encodeur.columns_)
frequents = apriori(table, min_support=0.10, use_colnames=True)
regles = association_rules(frequents, metric="confidence", min_threshold=0.60)
selection = regles[regles["lift"] > 1].sort_values("lift", ascending=False)
```

Les seuils sont illustratifs. Une règle vérifiée deux fois sur deux a une confiance de 100 % et très peu d’observations. Examiner le support et les effectifs avant de proposer une recommandation. Pour savoir si suggérer la sauce aux acheteurs de pâtes augmente les ventes, il faut comparer les résultats avec et sans suggestion. La cooccurrence seule ne prouve aucun effet causal.

### 4.3.4 Deux pipelines pour une campagne bancaire

Cette étude de cas s’appuie sur les campagnes téléphoniques de **Bank Marketing** du dépôt UCI. La banque cherche à anticiper la souscription et à comprendre les profils de sa clientèle.

```text
Données disponibles avant le contact
        ├── X et cible y → classification → probabilité de souscription
        └── X seul       → clustering     → groupe de chaque client
                                                 ↓
                          retrouver ensuite les réponses observées par groupe
```

**Commencer par la date de décision.** Si l’objectif est de choisir qui appeler, la durée de l’appel à venir est inconnue. Utiliser cette durée créerait une fuite de données. Un identifiant peut servir à rattacher un résultat à un client. On le garde à part pour éviter de créer une proximité artificielle entre des numéros consécutifs.

**Pipeline supervisé.** Définir la cible « souscrit ou non », séparer le test, puis ajuster les transformations dans les plis d’entraînement. Comparer plusieurs classifieurs avec la même métrique. Si la banque peut passer très peu d’appels, examiner la précision parmi les clients ciblés. Si elle cherche à repérer un maximum de souscripteurs, examiner le rappel. Conserver paramètres, scores et pipelines avec MLflow.

**Pipeline non supervisé.** Retirer la cible avant tout calcul de distance. Préparer les variables numériques et catégorielles, puis vérifier qu’une variable avec de nombreuses modalités ne domine pas les distances. Pour K-means, essayer plusieurs valeurs de k et comparer les résultats.

| Outil | Ce qu’on cherche à lire |
|---|---|
| Méthode du coude | Le moment où ajouter un groupe réduit peu l’inertie, somme des distances au carré aux centres |
| Silhouette | Une valeur proche de 1 indique un point bien séparé des autres groupes. Près de 0, il est à la frontière. Une valeur négative invite à vérifier son affectation |
| PCA ou ACP | Une projection sur deux axes pour visualiser les groupes. Vérifier la part de variance conservée avant de juger les chevauchements |
| Profils par groupe | Effectifs, médianes et catégories fréquentes dans les unités d’origine |

Le clustering hiérarchique montre les regroupements successifs dans un dendrogramme. DBSCAN identifie des zones denses et peut laisser des points isolés hors des groupes. Ces alternatives sont utiles si les groupes se prêtent mal à une représentation par des centres.

### 4.3.5 Passer du résultat à une décision

Une fois les groupes construits, on peut rapprocher leurs profils de la cible observée. Exemple fictif sur deux segments.

| Groupe | Clients | Souscriptions | Taux |
|---|---:|---:|---:|
| A | 100 | 20 | 20 % |
| B | 500 | 50 | 10 % |

A présente le taux le plus élevé. B fournit le plus grand nombre de souscriptions. Pour une campagne limitée à 50 appels, A mérite un essai prioritaire si ces taux se maintiennent. Pour estimer le volume total, B reste important. Il faut encore décrire les caractéristiques des groupes et vérifier les résultats sur une autre campagne.

C’est le passage des **données** aux **informations**, puis à la **connaissance** et à la **décision**. Dans un notebook, placer l’interprétation près du tableau concerné. Expliquer ce qui a été mesuré, ce que cela change pour le métier et la limite de la conclusion.

### Exercice 4.3

Sur 200 tickets, 80 contiennent des pâtes, 50 de la sauce et 40 les deux. Calcule le support, la confiance et le lift de `pâtes → sauce`. Inverse la règle et explique quel indicateur change. Propose ensuite une manière de vérifier l’intérêt d’une suggestion en caisse.

Pour la campagne bancaire, dessine les deux pipelines en indiquant à quelle étape chacun peut utiliser la réponse du client.

### QCM 4.3

1. **Quel dénominateur utilise la confiance de A vers B ?**  
   A. Tous les tickets · B. Les tickets contenant B · C. Les tickets contenant A
2. **Que signifie un lift de 1 ?**  
   A. B est aussi fréquent avec A que dans l’ensemble · B. A cause B · C. Les deux produits sont toujours ensemble
3. **Pourquoi retirer la cible avant K-means ?**  
   A. Pour réduire le nombre de clients · B. Pour découvrir des profils sans utiliser la réponse · C. Pour imposer deux groupes
4. **Que permet la PCA dans ce cas ?**  
   A. Garantir le nombre de groupes · B. Prouver la causalité · C. Visualiser une partie de la structure sur deux axes
5. **Quelle variable risque de provoquer une fuite avant l’appel ?**  
   A. La durée finale de cet appel · B. Le nombre d’appels passés la semaine précédente · C. Le mois prévu du contact

