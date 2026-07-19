#!/usr/bin/env bash
# Télécharge les poids du détecteur de visages DNN (SSD ResNet-10, ~10 Mo)
# Les modèles sont déjà fournis dans le dossier models/ de cette livraison,
# ce script sert à les régénérer si besoin (ex: nouvel environnement).
set -e
mkdir -p models
curl -sL -o models/deploy.prototxt \
  "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
curl -sL -o models/res10_300x300_ssd_iter_140000.caffemodel \
  "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
echo "Modèles téléchargés dans ./models/"
echo "(La détection de plaques utilise haarcascade_russian_plate_number.xml, fournie nativement par opencv-contrib-python)"
