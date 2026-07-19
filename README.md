# Anonymisation automatique de flux vidéo en temps réel — RGPD/CNIL

Projet académique : détection et floutage irréversible des visages et plaques
d'immatriculation dans un flux vidéo, en temps réel, sur CPU standard.

## 1. Architecture du pipeline

```
                    ┌────────────────────────────────────────────────────────┐
                    │                  SOURCE VIDÉO (webcam / fichier)        │
                    └───────────────────────────┬────────────────────────────┘
                                                  │ frame BGR (OpenCV VideoCapture)
                                                  ▼
                    ┌────────────────────────────────────────────────────────┐
                    │  1. PRÉ-TRAITEMENT                                      │
                    │     - Redimensionnement (largeur cible ~960px)         │
                    │       -> garantit le temps réel sur CPU (>15 FPS)      │
                    └───────────────────────────┬────────────────────────────┘
                                                  ▼
              ┌───────────────────────────────────────────────────────────────┐
              │  2. DÉTECTION (modèles légers pré-entraînés, sans entraînement)│
              │  ┌─────────────────────────┐   ┌────────────────────────────┐ │
              │  │ FaceDetector             │   │ PlateDetector              │ │
              │  │ SSD ResNet-10 (OpenCV    │   │ Haar Cascade               │ │
              │  │ dnn, ~10 Mo) — repli     │   │ (russian_plate_number,     │ │
              │  │ Haar Cascade automatique │   │  fourni par OpenCV)        │ │
              │  └────────────┬────────────┘   └──────────────┬─────────────┘ │
              └───────────────┼────────────────────────────────┼──────────────┘
                               ▼                                ▼
                    ┌────────────────────────────────────────────────────────┐
                    │  3. ANONYMISATION IRRÉVERSIBLE (par région détectée)    │
                    │     - Marge de sécurité +15% (couvre erreurs de bbox)  │
                    │     - Mode "pixelate" (mosaïque forte, par défaut)     │
                    │       ou "gaussian" (flou fort) ou "black_box"         │
                    │     - Aucune donnée biométrique extraite/stockée       │
                    └───────────────────────────┬────────────────────────────┘
                                                  ▼
                    ┌────────────────────────────────────────────────────────┐
                    │  4. RÉ-ENCODAGE & ÉCRITURE (OpenCV VideoWriter, mp4v)   │
                    │     - Résolution / FPS source préservés                │
                    │     - Flux original jamais persisté sur disque         │
                    └───────────────────────────┬────────────────────────────┘
                                                  ▼
                    ┌────────────────────────────────────────────────────────┐
                    │  5. MÉTRIQUES (MetricsCollector, sans donnée perso)     │
                    │     - FPS moyen/min/max, latence p95, % frames avec    │
                    │       détection, usage CPU/RAM  -> metrics_report.json │
                    └────────────────────────────────────────────────────────┘
```

**Pourquoi ce choix technique ?**
- **Détection visages** : SSD ResNet-10 (module `cv2.dnn`) — équivalent
  fonctionnel à MediaPipe Face Detection / YOLOv8-face pour un budget CPU
  contraint, mais avec une API OpenCV native, stable et sans dépendance
  supplémentaire lourde. L'interface `FaceDetector.detect()` est conçue pour
  être substituable (ex: passer à YOLOv8-face via `ultralytics` si un GPU
  est disponible) sans modifier le reste du pipeline.
- **Détection plaques** : Haar Cascade `haarcascade_russian_plate_number.xml`,
  livrée nativement avec `opencv-contrib-python` (aucun téléchargement
  additionnel, déploiement immédiat). Limite connue : rappel plus faible
  en angle serré / faible contraste — voir section Limites du rapport, avec
  proposition d'évolution vers un modèle YOLOv8-plate.
- **Anonymisation "pixelate" par défaut** : contrairement à un simple flou
  gaussien (potentiellement atténuable par déconvolution sur flou faible),
  la mosaïque forte détruit l'information à la source (sous-échantillonnage
  irréversible), ce qui est la condition posée par le CEPD (avis 05/2014)
  pour qu'un traitement sorte du champ du RGPD.

## 2. Conformité RGPD / CNIL — points clés à citer dans le rapport

| Exigence | Mise en œuvre dans le pipeline |
|---|---|
| Anonymisation irréversible (art. 4 RGPD, avis CEPD 05/2014) | Pixelisation forte + marge de sécurité, pas de conservation d'embeddings biométriques |
| Minimisation des données (art. 5.1.c) | Seules les zones visage/plaque sont traitées ; aucune reconnaissance/identification |
| Protection dès la conception (art. 25) | Le flux brut n'est jamais écrit sur disque, seul le flux anonymisé est persisté |
| Sécurité du traitement (art. 32) | Traitement local, pas d'envoi réseau des images |
| Documentation du traitement | `metrics_report.json` journalise la performance, sans aucune donnée personnelle |
| Analyse de nécessité/proportionnalité (position CNIL caméras "augmentées") | À documenter dans le rapport : finalité précise du dispositif, base légale, durée de conservation |

⚠️ Point à souligner : l'anonymisation par floutage réduit le
risque mais ne dispense pas, selon le contexte (vidéoprotection dans un lieu
public, analyse statistique...), de réaliser une analyse de nécessité et de
proportionnalité, ni d'informer les personnes filmées (panneaux d'affichage,
mentions d'information), comme le rappelle la CNIL dans sa position sur les
caméras dites « intelligentes » ou « augmentées ».

## 3. Installation & déploiement

```bash
# 1. Environnement virtuel (recommandé)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Dépendances
pip install -r requirements.txt

# 3. (Optionnel) régénérer les modèles si le dossier models/ est vide
bash download_models.sh
```

## 4. Utilisation

```bash
# Webcam en temps réel avec affichage
python anonymize_video.py --source 0 --display

# Fichier vidéo
python anonymize_video.py --source ma_video.mp4 --output resultat_anonymise.mp4

# Mode flou gaussien fort au lieu de la pixelisation
python anonymize_video.py --source ma_video.mp4 --mode gaussian

# Masquage total (le plus conservateur juridiquement)
python anonymize_video.py --source ma_video.mp4 --mode black_box

# Désactiver la détection de plaques (visages uniquement)
python anonymize_video.py --source ma_video.mp4 --no-plates

# Limiter à 300 frames (pour un test rapide / benchmark)
python anonymize_video.py --source ma_video.mp4 --max-frames 300
```

Sorties générées :
- `output_anonymized.mp4` : vidéo anonymisée
- `metrics_report.json` : métriques de performance (FPS, latence, CPU, taux de détection)

## 5. Protocole de test recommandé (pour le rapport, section Résultats)

1. **Jeu de test** : 3-5 courtes vidéos (10-30s) variées : visage frontal
   proche, visages multiples, plaque française nette, scène de rue avec
   plusieurs voitures, faible luminosité.
2. **Mesures à relever pour chaque vidéo** (issues de `metrics_report.json`) :
   - `avg_fps`, `p95_latency_ms` -> critère temps réel (>15 FPS)
   - `avg_faces_detected_per_frame`, `frames_with_at_least_one_detection_pct`
     -> proxy du taux de détection (comparer à un comptage manuel de
     référence sur un échantillon de frames pour estimer précision/rappel)
   - `avg_cpu_percent`, `ram_used_mb` -> empreinte ressources
3. **Validation qualitative de l'irréversibilité** : zoomer sur une zone
   anonymisée et vérifier visuellement qu'aucun trait identifiant ne
   subsiste, y compris après un ré-échantillonnage/agrandissement de l'image
   (test simple à présenter en soutenance).
4. **Comparaison des 3 modes** (`pixelate` / `gaussian` / `black_box`) sur
   FPS et rendu visuel, pour justifier le choix du mode par défaut.

## 6. Limites connues (à développer dans le rapport)

- Le détecteur de plaques (Haar) a un rappel plus faible que le détecteur de
  visages (DNN) sur les plaques inclinées, floues ou peu contrastées ->
  piste d'amélioration : YOLOv8-plate (modèle ANPR spécialisé).
- Pas de suivi temporel (tracking) inter-frames : chaque frame est traitée
  indépendamment ; un visage brièvement non détecté sur 1-2 frames n'est
  pas anonymisé sur ces frames. Amélioration possible : lissage temporel
  (ex: SORT/DeepSORT) pour combler les trous de détection.
- Les FPS réels dépendent fortement du nombre de cœurs CPU disponibles et
  de la résolution source ; benchmarks à documenter avec la configuration
  matérielle exacte utilisée pour le rapport.
- Le floutage protège l'identité visuelle mais ne traite pas d'autres
  identifiants potentiels (voix, démarche, tatouages) ni les métadonnées
  du fichier vidéo lui-même (à nettoyer séparément si nécessaire, ex. `ffmpeg -map_metadata -1`).
