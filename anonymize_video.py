#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
anonymize_video.py
====================
Pipeline d'anonymisation automatique de flux vidéo en temps réel
(visages + plaques d'immatriculation) conforme RGPD / recommandations CNIL.

Auteur : Projet académique - Anonymisation vidéo RGPD/CNIL
Licence: usage académique

CONFORMITÉ RGPD / CNIL (rappel synthétique) :
- Anonymisation IRRÉVERSIBLE (pixelisation forte, pas un simple flou gaussien
  réversible par déconvolution) -> les données traitées ne permettent plus
  d'identifier une personne physique = sortie du champ du RGPD (art. 4 RGPD,
  avis G29/CEPD 05/2014 sur les techniques d'anonymisation).
- Minimisation des données (art. 5.1.c RGPD) : seules les zones nécessaires
  (visages, plaques) sont traitées, aucune donnée biométrique n'est stockée
  ni ré-exploitée (pas d'embedding, pas de reconnaissance faciale).
- Sécurité par défaut / Privacy by Design (art. 25 RGPD) : le flux original
  n'est jamais persisté ; seul le flux anonymisé est écrit sur disque.
- Traçabilité technique : un journal de métriques est conservé (taux de
  détection, FPS) SANS aucune donnée personnelle, à des fins d'audit qualité.

Usage :
    python anonymize_video.py --source 0                      # webcam
    python anonymize_video.py --source video.mp4 --output out.mp4
    python anonymize_video.py --source video.mp4 --mode pixelate --strength 25
"""

import argparse
import json
import time
import sys
import os
from dataclasses import dataclass, field
from collections import deque

import cv2
import numpy as np
import psutil

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


# --------------------------------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    source: str = "0"
    output: str = "output_anonymized.mp4"
    metrics_file: str = "metrics_report.json"
    mode: str = "pixelate"          # "pixelate" | "gaussian" | "black_box"
    pixelation_strength: int = 18   # taille des blocs (px) - plus grand = plus irréversible
    gaussian_kernel: int = 55       # doit être impair
    face_conf_threshold: float = 0.5
    detect_plates: bool = True
    plate_scale_factor: float = 1.05
    plate_min_neighbors: int = 5
    plate_min_size: tuple = (60, 20)  # (largeur, hauteur) px minimum détectable
    resize_width: int = 960         # redimensionnement pour garantir le temps réel sur CPU
    detect_every: int = 1           # 1 = détection sur chaque frame; N>1 = 1 frame sur N
                                     # (les frames intermédiaires réutilisent les dernières
                                     # boîtes détectées -> gain de FPS, léger décalage spatial
                                     # possible en cas de mouvement rapide)
    output_max_width: int = 0       # 0 = conserve la résolution source. Sinon, downscale
                                     # volontaire de la SORTIE ENTIÈRE (pas seulement pour la
                                     # détection) -> réduit fortement le temps d'écriture sur
                                     # les sources 4K, au prix d'une résolution finale plus basse.
    display: bool = False
    max_frames: int = 0             # 0 = pas de limite


# --------------------------------------------------------------------------
# 2. DÉTECTEURS (modèles légers pré-entraînés, aucun entraînement requis)
# --------------------------------------------------------------------------

class FaceDetector:
    """
    Détecteur de visages léger et pré-entraîné, avec double backend :

    1) "dnn" (privilégié) : réseau SSD ResNet-10 (Caffe, ~10 Mo), fourni et
       maintenu par le projet OpenCV (module dnn). Robuste multi-angle,
       tourne aisément >15 FPS sur CPU standard en 300x300, aucune
       dépendance lourde supplémentaire (pas de TensorFlow requis).
       Équivalent fonctionnel à MediaPipe Face Detection (BlazeFace) pour
       ce cas d'usage, avec une API OpenCV native plus stable dans le temps.
    2) "haar" (repli automatique) : Haar Cascade OpenCV, si les poids DNN
       ne sont pas disponibles (ex: environnement sans accès réseau lors
       du premier lancement).

    NB : le choix "MediaPipe vs OpenCV-DNN" est documenté dans le rapport
    (section Méthodologie) : les deux sont interchangeables via cette même
    interface `detect()`, ce qui permet de basculer sur MediaPipe
    (mp.tasks.vision.FaceDetector, API récente) sans changer le reste du
    pipeline si le modèle .tflite est disponible en local.
    """

    def __init__(self, min_conf=0.5, models_dir=MODELS_DIR):
        self.min_conf = min_conf
        prototxt = os.path.join(models_dir, "deploy.prototxt")
        weights = os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel")

        self.backend = None
        if os.path.exists(prototxt) and os.path.exists(weights):
            try:
                self.net = cv2.dnn.readNetFromCaffe(prototxt, weights)
                self.backend = "dnn"
            except (AttributeError, cv2.error) as e:
                # Certains builds OpenCV (souvent Windows, avec plusieurs
                # paquets opencv-* installés en conflit : opencv-python +
                # opencv-contrib-python + opencv-python-headless) exposent
                # un module cv2.dnn incomplet, sans readNetFromCaffe.
                # On ne bloque pas le pipeline : repli automatique sur Haar.
                print(f"[WARN] cv2.dnn indisponible ou incomplet ({e}). "
                      f"Repli sur Haar Cascade. "
                      f"-> Correctif recommandé : réinstaller un seul paquet "
                      f"opencv cohérent : `pip uninstall opencv-python "
                      f"opencv-python-headless opencv-contrib-python -y && "
                      f"pip install opencv-contrib-python==4.10.0.84`")

        if self.backend is None:
            self.backend = "haar"
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(cascade_path)

    def detect(self, frame_bgr):
        """Retourne une liste de boîtes (x, y, w, h) en pixels."""
        h, w = frame_bgr.shape[:2]
        boxes = []

        if self.backend == "dnn":
            blob = cv2.dnn.blobFromImage(
                frame_bgr, scalefactor=1.0, size=(300, 300),
                mean=(104.0, 177.0, 123.0), swapRB=False, crop=False,
            )
            self.net.setInput(blob)
            detections = self.net.forward()
            for i in range(detections.shape[2]):
                confidence = float(detections[0, 0, i, 2])
                if confidence < self.min_conf:
                    continue
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2 - x1, y2 - y1))
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            detections = self.detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            boxes = [tuple(d) for d in detections]
        return boxes


class PlateDetector:
    """
    Détecteur de plaques d'immatriculation basé sur Haar Cascade OpenCV
    (haarcascade_russian_plate_number.xml) : modèle léger fourni nativement
    avec OpenCV, pas de téléchargement supplémentaire requis, adapté à un
    contexte académique avec deadline serrée.

    Note d'architecture (cf. rapport, section "Limites") :
    Pour une précision de production, remplacer par un modèle YOLOv8-plate
    pré-entraîné (ex: 'keremberke/yolov8n-license-plate' sur HuggingFace/
    Ultralytics HUB) qui offre un meilleur rappel multi-angle. L'interface
    `detect()` ci-dessous est conçue pour être substituable sans modifier
    le reste du pipeline (principe d'inversion de dépendance).
    """

    def __init__(self, scale_factor=1.05, min_neighbors=5, min_size=(60, 20)):
        cascade_file = "haarcascade_russian_plate_number.xml"
        cascade_path = cv2.data.haarcascades + cascade_file
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(
                f"Cascade introuvable: {cascade_path}. "
                "Vérifiez l'installation d'opencv-contrib-python."
            )
        self.detector = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        detections = self.detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        return [tuple(d) for d in detections]


# --------------------------------------------------------------------------
# 3. ANONYMISATION IRRÉVERSIBLE
# --------------------------------------------------------------------------

def anonymize_region(frame, box, mode="pixelate", pixel_size=18, gaussian_kernel=55):
    """
    Applique une anonymisation irréversible sur une région (x, y, w, h).
    - pixelate : mosaïque forte (recommandé, résistant à la déconvolution)
    - gaussian : flou gaussien fort (rapide mais théoriquement partiellement
                 réversible sur flou faible -> toujours utiliser un noyau élevé)
    - black_box: masquage total (le plus sûr juridiquement, perte totale du contexte visuel)
    """
    x, y, w, h = box
    x, y = max(0, x), max(0, y)
    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)
    if w <= 0 or h <= 0:
        return frame

    # Marge de sécurité de 15% pour couvrir les erreurs de détection (contours, oreilles, etc.)
    margin_x, margin_y = int(w * 0.15), int(h * 0.15)
    x0 = max(0, x - margin_x)
    y0 = max(0, y - margin_y)
    x1 = min(frame.shape[1], x + w + margin_x)
    y1 = min(frame.shape[0], y + h + margin_y)

    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return frame

    if mode == "black_box":
        frame[y0:y1, x0:x1] = (0, 0, 0)
        return frame

    if mode == "gaussian":
        k = gaussian_kernel if gaussian_kernel % 2 == 1 else gaussian_kernel + 1
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        frame[y0:y1, x0:x1] = blurred
        return frame

    # mode == "pixelate" (par défaut, recommandé pour l'irréversibilité)
    rh, rw = roi.shape[:2]
    small_w = max(1, rw // pixel_size)
    small_h = max(1, rh // pixel_size)
    temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(temp, (rw, rh), interpolation=cv2.INTER_NEAREST)
    # Flou léger additionnel sur la mosaïque pour lisser les artefacts de bord
    mosaic = cv2.GaussianBlur(mosaic, (5, 5), 0)
    frame[y0:y1, x0:x1] = mosaic
    return frame


# --------------------------------------------------------------------------
# 4. MÉTRIQUES DE PERFORMANCE
# --------------------------------------------------------------------------

@dataclass
class MetricsCollector:
    frame_times: list = field(default_factory=list)
    resize_times: list = field(default_factory=list)
    detect_times: list = field(default_factory=list)
    anonymize_times: list = field(default_factory=list)
    write_times: list = field(default_factory=list)
    faces_per_frame: list = field(default_factory=list)
    plates_per_frame: list = field(default_factory=list)
    cpu_samples: list = field(default_factory=list)
    total_frames: int = 0

    def record(self, frame_latency_s, n_faces, n_plates,
               resize_s=0.0, detect_s=0.0, anonymize_s=0.0, write_s=0.0):
        self.frame_times.append(frame_latency_s)
        self.resize_times.append(resize_s)
        self.detect_times.append(detect_s)
        self.anonymize_times.append(anonymize_s)
        self.write_times.append(write_s)
        self.faces_per_frame.append(n_faces)
        self.plates_per_frame.append(n_plates)
        # psutil.cpu_percent() est un appel système coûteux : on échantillonne
        # 1 frame sur 10 pour ne pas fausser la mesure de performance elle-même.
        if self.total_frames % 10 == 0:
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
        self.total_frames += 1

    def record_write_time(self, write_s):
        if self.write_times:
            self.write_times[-1] = write_s
            self.frame_times[-1] += write_s  # FPS reporté = débit de bout en bout

    def summary(self):
        if not self.frame_times:
            return {}
        avg_latency = float(np.mean(self.frame_times))
        fps = 1.0 / avg_latency if avg_latency > 0 else 0.0
        return {
            "total_frames": self.total_frames,
            "avg_latency_ms": round(avg_latency * 1000, 2),
            "avg_fps": round(fps, 2),
            "p95_latency_ms": round(float(np.percentile(self.frame_times, 95)) * 1000, 2),
            "min_fps": round(1.0 / max(self.frame_times), 2),
            "max_fps": round(1.0 / min(self.frame_times), 2),
            # Répartition du temps par étape (utile pour identifier le goulot
            # d'étranglement réel : détection vs lecture/écriture disque)
            "breakdown_ms": {
                "resize": round(float(np.mean(self.resize_times)) * 1000, 2),
                "detect": round(float(np.mean(self.detect_times)) * 1000, 2),
                "anonymize": round(float(np.mean(self.anonymize_times)) * 1000, 2),
                "write": round(float(np.mean(self.write_times)) * 1000, 2),
            },
            "avg_faces_detected_per_frame": round(float(np.mean(self.faces_per_frame)), 2),
            "avg_plates_detected_per_frame": round(float(np.mean(self.plates_per_frame)), 2),
            "frames_with_at_least_one_detection_pct": round(
                100 * np.mean([(f + p) > 0 for f, p in
                                zip(self.faces_per_frame, self.plates_per_frame)]), 2
            ),
            "avg_cpu_percent": round(float(np.mean(self.cpu_samples)), 2) if self.cpu_samples else 0.0,
            "max_cpu_percent": round(float(np.max(self.cpu_samples)), 2) if self.cpu_samples else 0.0,
            "ram_used_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2),
        }


# --------------------------------------------------------------------------
# 5. PIPELINE PRINCIPAL
# --------------------------------------------------------------------------

class AnonymizationPipeline:
    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.face_detector = FaceDetector(min_conf=config.face_conf_threshold)
        self.plate_detector = PlateDetector(
            scale_factor=config.plate_scale_factor,
            min_neighbors=config.plate_min_neighbors,
            min_size=config.plate_min_size,
        ) if config.detect_plates else None
        self.metrics = MetricsCollector()
        self._frame_counter = 0
        self._last_faces = []
        self._last_plates = []

    def _process_frame(self, frame):
        t0 = time.perf_counter()

        # --- Image réduite UNIQUEMENT pour la détection (coût CPU) ---
        # IMPORTANT : l'anonymisation est appliquée plus bas sur `frame`
        # (résolution originale), jamais sur `frame_small` réagrandie.
        # Un cycle resize-down puis resize-up sur l'image ENTIÈRE dégraderait
        # la netteté de toute la vidéo, y compris les zones non concernées
        # par l'anonymisation - ce n'est pas ce que l'on veut.
        h0, w0 = frame.shape[:2]
        scale = self.cfg.resize_width / w0 if w0 > self.cfg.resize_width else 1.0
        if scale != 1.0:
            frame_small = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)))
        else:
            frame_small = frame
        t1 = time.perf_counter()

        # --- Détection (éventuellement espacée toutes les N frames) ---
        run_detection = (self._frame_counter % self.cfg.detect_every) == 0
        if run_detection:
            faces_small = self.face_detector.detect(frame_small)
            plates_small = self.plate_detector.detect(frame_small) if self.plate_detector else []
            self._last_faces, self._last_plates = faces_small, plates_small
        else:
            # Réutilise les dernières boîtes connues (frame intermédiaire non
            # ré-analysée) : compromis FPS/précision assumé et documenté.
            faces_small, plates_small = self._last_faces, self._last_plates
        t2 = time.perf_counter()

        # --- Remise à l'échelle des boîtes vers la résolution ORIGINALE ---
        inv_scale = 1.0 / scale if scale != 1.0 else 1.0
        faces = [tuple(int(v * inv_scale) for v in box) for box in faces_small]
        plates = [tuple(int(v * inv_scale) for v in box) for box in plates_small]

        # --- Anonymisation directement sur l'image originale (pleine résolution) ---
        frame_out = frame
        for box in faces:
            frame_out = anonymize_region(
                frame_out, box, mode=self.cfg.mode,
                pixel_size=self.cfg.pixelation_strength,
                gaussian_kernel=self.cfg.gaussian_kernel,
            )
        for box in plates:
            frame_out = anonymize_region(
                frame_out, box, mode=self.cfg.mode,
                pixel_size=max(6, self.cfg.pixelation_strength // 2),
                gaussian_kernel=self.cfg.gaussian_kernel,
            )
        t3 = time.perf_counter()

        # --- Downscale volontaire de sortie (optionnel) ---
        # Appliqué APRÈS l'anonymisation : les boîtes restent précises (calculées
        # sur l'image originale), seule la sortie finale est réduite pour accélérer
        # l'écriture disque sur les sources très haute résolution (4K).
        if self.cfg.output_max_width and w0 > self.cfg.output_max_width:
            out_scale = self.cfg.output_max_width / w0
            frame_out = cv2.resize(
                frame_out, (self.cfg.output_max_width, int(h0 * out_scale))
            )

        latency = t3 - t0
        self.metrics.record(
            latency, len(faces), len(plates),
            resize_s=(t1 - t0), detect_s=(t2 - t1), anonymize_s=(t3 - t2),
        )
        self._frame_counter += 1
        return frame_out, len(faces), len(plates)

    def run(self):
        src = int(self.cfg.source) if self.cfg.source.isdigit() else self.cfg.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la source vidéo: {self.cfg.source}")

        # --- Préservation des métadonnées techniques du flux source ---
        # (résolution, FPS natif) : nécessaire pour la conformité "intégrité
        # technique" exigée par le cahier des charges, SANS ré-encoder
        # de métadonnées personnelles (GPS/EXIF supprimés par défaut par OpenCV).
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_w, out_h = src_w, src_h
        if self.cfg.output_max_width and src_w > self.cfg.output_max_width:
            out_scale = self.cfg.output_max_width / src_w
            out_w, out_h = self.cfg.output_max_width, int(src_h * out_scale)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.cfg.output, fourcc, src_fps, (out_w, out_h))

        frame_idx = 0
        print(f"[INFO] Backend visages : {self.face_detector.backend}")
        print(f"[INFO] Résolution source : {src_w}x{src_h} @ {src_fps:.1f} FPS")
        print("[INFO] Traitement en cours... (Ctrl+C pour interrompre)")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_out, n_faces, n_plates = self._process_frame(frame)
                t_write0 = time.perf_counter()
                writer.write(frame_out)
                self.metrics.record_write_time(time.perf_counter() - t_write0)

                if self.cfg.display:
                    cv2.imshow("Anonymisation temps réel", frame_out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1
                if frame_idx % 30 == 0:
                    s = self.metrics.summary()
                    print(f"[FRAME {frame_idx}] FPS instantané ~{s.get('avg_fps', 0)} "
                          f"| visages/plaques détectés (frame): {n_faces}/{n_plates}")

                if self.cfg.max_frames and frame_idx >= self.cfg.max_frames:
                    break
        except KeyboardInterrupt:
            print("\n[INFO] Interruption utilisateur.")
        finally:
            cap.release()
            writer.release()
            if self.cfg.display:
                cv2.destroyAllWindows()

        summary = self.metrics.summary()
        with open(self.cfg.metrics_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\n===== RÉSUMÉ DES MÉTRIQUES DE PERFORMANCE =====")
        for k, v in summary.items():
            print(f"  {k:45s}: {v}")
        print(f"\n[OK] Vidéo anonymisée écrite dans : {self.cfg.output}")
        print(f"[OK] Rapport de métriques écrit dans : {self.cfg.metrics_file}")
        print("[CONFORMITÉ] Aucune donnée biométrique ni image brute n'a été conservée.")

        return summary


# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Anonymisation vidéo temps réel RGPD/CNIL")
    p.add_argument("--source", default="0", help="Chemin vidéo ou index webcam (défaut: 0)")
    p.add_argument("--output", default="output_anonymized.mp4")
    p.add_argument("--metrics-file", default="metrics_report.json")
    p.add_argument("--mode", choices=["pixelate", "gaussian", "black_box"], default="pixelate")
    p.add_argument("--strength", type=int, default=18, help="Taille des blocs de pixelisation")
    p.add_argument("--no-plates", action="store_true", help="Désactive la détection de plaques")
    p.add_argument("--resize-width", type=int, default=960,
                   help="Largeur de traitement interne (plus petit = plus rapide, défaut: 960)")
    p.add_argument("--detect-every", type=int, default=1,
                   help="Exécute la détection 1 frame sur N (défaut: 1 = chaque frame). "
                        "N=2 ou 3 augmente le FPS en réutilisant les dernières boîtes détectées.")
    p.add_argument("--output-max-width", type=int, default=0,
                   help="Réduit la résolution de SORTIE (ex: 1920 pour une source 4K) "
                        "afin d'accélérer l'écriture disque. 0 = garde la résolution source.")
    p.add_argument("--face-conf", type=float, default=0.5,
                   help="Seuil de confiance détection visage (défaut: 0.5). "
                        "Baissez à 0.3-0.4 pour mieux détecter les visages éloignés/petits "
                        "(au prix de plus de faux positifs).")
    p.add_argument("--plate-min-size", type=int, default=60,
                   help="Largeur minimale (px) d'une plaque détectable dans l'image de "
                        "détection (défaut: 60). Baissez à 30-40 pour capter les plaques "
                        "éloignées/petites.")
    p.add_argument("--plate-scale-factor", type=float, default=1.05,
                   help="Pas d'échelle du détecteur Haar plaques (défaut: 1.05). "
                        "Plus proche de 1.0 = plus de tailles testées = meilleur rappel "
                        "mais plus lent.")
    p.add_argument("--display", action="store_true", help="Affiche le flux en temps réel")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = PipelineConfig(
        source=args.source,
        output=args.output,
        metrics_file=args.metrics_file,
        mode=args.mode,
        pixelation_strength=args.strength,
        detect_plates=not args.no_plates,
        resize_width=args.resize_width,
        detect_every=max(1, args.detect_every),
        output_max_width=args.output_max_width,
        face_conf_threshold=args.face_conf,
        plate_min_size=(args.plate_min_size, max(15, args.plate_min_size // 3)),
        plate_scale_factor=args.plate_scale_factor,
        display=args.display,
        max_frames=args.max_frames,
    )
    pipeline = AnonymizationPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()