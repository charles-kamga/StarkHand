import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time

# Désactiver le fail-safe de pyautogui (optionnel)
# Si True, déplacer la souris vers le coin supérieur gauche arrêtera le programme
pyautogui.FAILSAFE = True

# Initialisation MediaPipe Tasks API
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

# Connexions de la main (pour le dessin)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), # pouce
                    (0, 5), (5, 6), (6, 7), (7, 8), # index
                    (5, 9), (9, 10), (10, 11), (11, 12), # majeur
                    (9, 13), (13, 14), (14, 15), (15, 16), # annulaire
                    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)] # auriculaire

# Capture vidéo (0 = caméra par défaut)
cap = cv2.VideoCapture(0)

# Dimensions de l'écran
screen_w, screen_h = pyautogui.size()

# --- ZONE ACTIVE (marge en pixels) ---
# Réduit la zone de détection au centre du frame pour faciliter
# l'atteinte des bords de l'écran. Ajustez selon votre caméra.
MARGIN = 85  # pixels de marge de chaque côté

# --- LISSAGE ---
# Plus la valeur est haute, plus le curseur est fluide (mais moins réactif)
smoothening = 2.5
prev_x, prev_y = 0, 0

# Désactiver la pause interne de pyautogui pour plus de réactivité
pyautogui.PAUSE = 0

print("Contrôle du curseur par la main démarré.")
print("Pointez avec votre index pour déplacer le curseur.")
print("Appuyez sur 'q' dans la fenêtre vidéo pour quitter.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur : impossible de lire la caméra.")
        break

    # Miroir horizontal pour un effet naturel + conversion RGB
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Créer l'objet Image explicite pour MediaPipe Tasks
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int(time.time() * 1000)

    # Détection de la main dans le flux vidéo
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Landmark 8 = bout de l'index
            index_finger = hand_landmarks[8]

            # Coordonnées normalisées [0,1] → coordonnées pixels dans le frame
            cx = int(index_finger.x * w)
            cy = int(index_finger.y * h)

            # Mapper la ZONE ACTIVE (frame sans les marges) vers l'écran complet
            # Cela permet d'atteindre les bords de l'écran plus facilement
            screen_x = np.interp(cx, [MARGIN, w - MARGIN], [0, screen_w])
            screen_y = np.interp(cy, [MARGIN, h - MARGIN], [0, screen_h])

            # Clipper pour rester dans les limites de l'écran
            screen_x = np.clip(screen_x, 0, screen_w - 1)
            screen_y = np.clip(screen_y, 0, screen_h - 1)

            # Lissage du mouvement pour éviter les saccades
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            # Déplacer le curseur
            pyautogui.moveTo(int(curr_x), int(curr_y))
            prev_x, prev_y = curr_x, curr_y

            # Dessiner les points et lignes de la main sur le frame
            for connection in HAND_CONNECTIONS:
                p1_idx, p2_idx = connection
                # Si le modèle retourne les points 3D, on récupère x,y 2D
                p1 = hand_landmarks[p1_idx]
                p2 = hand_landmarks[p2_idx]
                p1_px = (int(p1.x * w), int(p1.y * h))
                p2_px = (int(p2.x * w), int(p2.y * h))
                cv2.line(frame, p1_px, p2_px, (0, 255, 0), 2)
                cv2.circle(frame, p1_px, 4, (0, 0, 255), -1)
                cv2.circle(frame, p2_px, 4, (0, 0, 255), -1)

            # Afficher un cercle bleu spécifique sur l'index
            cv2.circle(frame, (cx, cy), 10, (255, 0, 0), cv2.FILLED)

            # Visualiser la zone active en vert sur le frame
            cv2.rectangle(frame, (MARGIN, MARGIN), (w - MARGIN, h - MARGIN),
                          (0, 255, 0), 2)

    # Afficher les instructions sur le frame
    cv2.putText(frame, "Index = curseur | 'q' pour quitter", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Affichage de la fenêtre vidéo
    cv2.imshow("Controle par la main", frame)

    # Quitter avec la touche 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Nettoyage
cap.release()
cv2.destroyAllWindows()
print("Programme terminé.")