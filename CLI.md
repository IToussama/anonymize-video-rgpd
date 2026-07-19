Webcam en temps réel avec affichage :
1	python anonymize_video.py --source 0 –display
--source 0 : Utilise la webcam par défaut
--display : Affiche le flux traité en temps réel
# Mode par défaut (mosaïque)
python anonymize_video.py --source 0 --display --mode pixelate --strength 25
       # Flou gaussien (rendu plus doux)
python anonymize_video.py --source 0 --display --mode gaussian
# Masquage total
python anonymize_video.py --source 0 --display --mode black_box
Appuyez sur q pour quitter

Traitement d'un fichier vidéo :
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4

Commandes par Mode d'Anonymisation
Mode Pixelisation (par défaut, conforme RGPD) :


# Pixelisation standard (force 18)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --mode pixelate --strength 18

# Pixelisation forte (force 25-30, très irréversible)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --mode pixelate --strength 30

# Pixelisation légère (force 10-12, plus rapide)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --mode pixelate --strength 12
Mode Flou Gaussien :
# Flou gaussien standard (kernel 55x55)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --mode gaussian
# Flou gaussien très fort (kernel 99x99)
# Note : le paramètre --strength n'affecte pas le mode gaussian
# Utilisez --gaussian-kernel dans le code pour modifier

Mode Black Box (masquage total) :
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --mode black_box

Commandes d'Optimisation des Performances
Accélérer le traitement (gain de FPS) :
# Réduire la résolution de détection à 640px (au lieu de 960px)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --resize-width 640

# Détecter 1 frame sur 2 (réutilise les boîtes sur la frame suivante)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --detect-every 2


# Détecter 1 frame sur 3 (maximum recommandé)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --detect-every 3

# Combiner les deux pour un gain maximal
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --resize-width 640 --detect-every 2

Réduire la taille de sortie :
# Downscaler la vidéo de sortie à 1280px de large (720p)
python anonymize_video.py --source video_4k.mp4 --output-max-width 1280

# Downscaler à 640px (360p, très rapide)
python anonymize_video.py --source video_4k.mp4 --output-max-width 640

Désactiver la détection de plaques (gain ~20% FPS) :
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --no-plates

5.5 Commandes de Réglage Fin
Améliorer la détection des petits visages :
# Baisser le seuil de confiance (détecte plus, mais plus de faux positifs)
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --face-conf 0.3
# Valeur recommandée pour visages éloignés
python anonymize_video.py --source videos/vid1.mp4 --output videos/vid1_anonymized.mp4 --face-conf 0.4
Améliorer la détection des plaques éloignées :
# Réduire la taille minimale de détection (défaut: 60px)
python anonymize_video.py --source videos/vid5.mp4 --output videos/vid5_anonymized.mp4 --plate-min-size 30
# Ajuster le scale factor (plus proche de 1.0 = plus lent mais plus précis)
python anonymize_video.py --source videos/vid5.mp4 --output videos/vid5_anonymized.mp4 --plate-scale-factor 1.02
Commandes de Test et Benchmark
Tester sur 100 frames seulement :
python anonymize_video.py --source videos/vid5.mp4 --output videos/vid5_anonymized.mp4 --max-frames 100

Benchmark complet avec métriques détaillées :
python anonymize_video.py --source video.mp4 --display --max-frames 300
# Affiche en temps réel :
# [FRAME 30] FPS instantané ~22.5 | visages/plaques détectés: 2/1
# Génère metrics_report.json avec :
# - avg_fps, p95_latency_ms
# - avg_faces_detected_per_frame
# - avg_cpu_percent, ram_used_mb
Exemples de Scénarios Concrets
Scénario 1 : Dashcam (vidéo de voiture)
# Priorité : détection plaques + visages piétons
python anonymize_video.py \
  --source dashcam.mp4 \
  --output dashcam_anonymized.mp4 \
  --mode pixelate \
  --strength 25 \
  --plate-min-size 40 \
  --face-conf 0.4 \
  --resize-width 960

Scénario 2 : Vidéosurveillance de bureau
# Priorité : visages multiples, haute précision
python anonymize_video.py \
  --source bureau.mp4 \
  --output bureau_anonymized.mp4 \
  --mode pixelate \
  --strength 20 \
  --face-conf 0.5 \
  --detect-every 1 \
  --no-plates  # Pas de plaques en intérieur
Scénario 3 : Démonstration en temps réel (webcam)
# Affichage live avec métriques
python anonymize_video.py \
  --source 0 \
  --display \
  --mode pixelate \
  --strength 18 \
  --resize-width 640  # Plus fluide pour démo
Scénario 4 : Traitement de vidéos 4K
# Optimisé pour haute résolution
python anonymize_video.py \
  --source video_4k.mp4 \
  --output video_4k_anonymized.mp4 \
  --resize-width 640 \
  --detect-every 2 \
  --output-max-width 1920  # Sortie en 1080p

 
Limites Connues et Pistes d'Amélioration
8.1 Limites de Détection
Visages :
•	❌ Angles > 60° (profil extrême) : taux de détection ~40%
•	❌ Faible luminosité (< 50 lux) : faux négatifs fréquents
•	❌ Masques/cachets : détection dégradée
•	❌ Très petits visages (< 30px) : non détectés
Plaques :
•	❌ Plaques inclinées > 30° : rappel ~50%
•	❌ Plaques floues (mouvement rapide) : non détectées
•	❌ Plaques étrangères (non-européennes) : non supportées
•	❌ Faux positifs sur grilles/ventilations
8.2 Limites Architecturales
Absence de Tracking Temporel :
•	Problème : Chaque frame traitée indépendamment
•	Conséquence : Trous de détection (1-2 frames non anonymisées)
•	Impact : Risque de fuite d'identité sur mouvement rapide
Solution V2 : Intégrer SORT/DeepSORT pour lissage temporel
Pas de Détection de Mouvement :
•	Problème : Traitement systématique même sur frames statiques
•	Conséquence : Gaspillage de ressources CPU
Solution V2 : Détection de mouvement (MOG2) pour sauter les frames statiques
8.3 Limites Réglementaires
Métadonnées Vidéo :
•	Problème : Les métadonnées EXIF/GPS ne sont pas nettoyées
•	Risque : Fuite d'informations de géolocalisation
Solution : ffmpeg -map_metadata -1 -i input.mp4 -c copy output.mp4
Autres Identifiants :
•	Problème : Voix, démarche, tatouages non traités
•	Risque : Ré-identification par contexte
Solution V2 : Floutage corporel complet + suppression audio
