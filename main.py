# -*- coding: utf-8, python -*-
"""
scenario_vision_ugot_v9_homographie_fix.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Mission : Récupérer 2 cubes/balles au sol (Bleus ou Rouges).
Vision  : Ligne d'horizon + Matrice d'Homographie pour la distance en cm.
Action  : Approche proportionnelle précise basée sur la distance réelle (Y).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from ugot import ugot
import cv2
import numpy as np
import time
import csv
import os
from datetime import datetime

# ───────────────────────────────────────────────────────────────────────
#  CONFIGURATIONS ET PARAMÈTRES DU ROBOT (UGOT + OPENCV)
# ───────────────────────────────────────────────────────────────────────
LARGEUR          = 640
HAUTEUR          = 480
CENTRE_X         = LARGEUR // 2

# 👁️ AJUSTEMENT DE LA LIGNE D'HORIZON
ROI_TOP_Y        = 200   

# 📏 PARAMÈTRES DE DISTANCE HOMOGRAPHIQUE (EN CENTIMÈTRES)
SEUIL_CENTRE_CM  = 2.0   # Tolérance d'alignement latéral (gauche/droite) en cm
DISTANCE_SAISIE_CM = 14 # 🎯 Le robot s'arrête pile quand la balle est à 14 cm de la caméra

# 👁️ PARAMÈTRE VISUEL (EN PIXELS - DOIT RESTER UN ENTIER)
SEUIL_CENTRE_PX  = 15    # Largeur de la zone verte d'alignement à l'écran

# VITESSES
VIT_ROTATION     = 50    
VIT_AJUSTEMENT   = 12    
VIT_APPROCHE_MAX = 22    # Vitesse max quand la balle est loin
VIT_MIN_APPROCHE = 10    # Vitesse mini près de la balle
VIT_RECUL        = 25    

DUREE_360        = 7.0   
DUREE_TOUR_DEPOT = 10   
DUREE_AVANCE_DEPOT= 8.0  

# 🔧 CORRECTIF FIN : petit coup d'avance juste avant de fermer la pince.
AVANCE_FINALE_SEC = 0.1   # 🔧 VALEUR À AJUSTER (en secondes, à VIT_MIN_APPROCHE)

# 🔧 CORRECTIF SIGNE AXE X
SIGNE_AXE_X = -1   # 🔧 -1 = inversé, 1 = normal

# ───────────────────────────────────────────────────────────────────────
#  🗺️ CONFIGURATION DE LA MATRICE D'HOMOGRAPHIE
# ───────────────────────────────────────────────────────────────────────
PTS_PIXELS = np.array([
    [200, 240],  # 1. Coin Haut-Gauche (pixel)
    [440, 240],  # 2. Coin Haut-Droite (pixel)
    [560, 440],  # 3. Coin Bas-Droite (pixel)
    [80,  440]   # 4. Coin Bas-Gauche (pixel)
], dtype=np.float32)

PTS_REELS_CM = np.array([
    [-15.0, 40.0], # 1. Vraie position : X = -15cm, Y = 40cm
    [15.0,  40.0], # 2. Vraie position : X = 15cm,  Y = 40cm
    [15.0,  15.0], # 3. Vraie position : X = 15cm,  Y = 15cm
    [-15.0, 15.0]  # 4. Vraie position : X = -15cm, Y = 15cm
], dtype=np.float32)

# Calcul de la matrice magique H
H, _ = cv2.findHomography(PTS_PIXELS, PTS_REELS_CM)

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

# ───────────────────────────────────────────────────────────────────────
#  GESTIONNAIRE AUTOMATIQUE DE FICHIER CSV (LOGGING)
# ───────────────────────────────────────────────────────────────────────
class EnregistreurTests:
    def __init__(self, filename='suivi_executions_tests.csv', scenario_nom='test_homographie_v9'):
        self.filename = filename
        self.scenario_nom = scenario_nom
        self.start_time = None
        self.start_datetime = None
        self.headers = ['Numero_Essai', 'Date_Lancement', 'Heure_Lancement', 'Scenario_Nom', 'Cubes_Stockes', 'Duree_H_M_S', 'Statut']

    def _obtenir_prochain_numero_essai(self):
        if not os.path.isfile(self.filename):
            return 1 
        try:
            with open(self.filename, mode='r', encoding='utf-8') as file:
                reader = csv.reader(file, delimiter=';')
                lignes = list(reader)
                if len(lignes) <= 1:
                    return 1 
                return len(lignes) 
        except Exception:
            return "?" 

    def demarrer_scenario(self):
        self.start_time = time.time()
        self.start_datetime = datetime.now()
        print(f"[LOG] ⏱️ Essai démarré à {self.start_datetime.strftime('%H:%M:%S')}")

    def sauvegarder_resultat(self, statut, cubes_faits):
        if self.start_time is None:
            return

        duree_total_sec = int(time.time() - self.start_time)
        heures = duree_total_sec // 3600
        minutes = (duree_total_sec % 3600) // 60
        secondes = duree_total_sec % 60
        duree_str = f"{heures:02d}:{minutes:02d}:{secondes:02d}"

        date_str = self.start_datetime.strftime('%Y-%m-%d')
        heure_str = self.start_datetime.strftime('%H:%M:%S')
        numero_essai = self._obtenir_prochain_numero_essai()

        row = [str(numero_essai), date_str, heure_str, self.scenario_nom, f"{cubes_faits}/2", duree_str, statut]

        try:
            with open(self.filename, mode='a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file, delimiter=';') 
                if not os.path.isfile(self.filename) or os.path.getsize(self.filename) == 0:
                    writer.writerow(self.headers) 
                writer.writerow(row)
            print(f"\n[LOG] ✅ Essai n°{numero_essai} enregistré. Statut: {statut}")
        except Exception as e:
            print(f"\n[ERREUR LOG] ❌ Impossible d'écrire le CSV : {e}")

# ───────────────────────────────────────────────────────────────────────
#  INITIALISATION DU MATÉRIEL ROBOTIQUE
# ───────────────────────────────────────────────────────────────────────
got = ugot.UGOT()
got.initialize('172.16.0.228')
got.open_camera()

# ───────────────────────────────────────────────────────────────────────
#  TRAITEMENT FLUX VIDÉO ET VISION PAR ORDINATEUR
# ───────────────────────────────────────────────────────────────────────
def get_frame():
    data = got.read_camera_data()
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

def filtrer_hsv(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = clahe.apply(v)
    frame_filtree = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    blur = cv2.GaussianBlur(frame_filtree, (5, 5), 0)
    return cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

def pixel_vers_cm(cx, y_bas):
    point_bas_pixel = np.array([[[float(cx), float(y_bas)]]], dtype=np.float32)
    point_reel = cv2.perspectiveTransform(point_bas_pixel, H)
    rx = round(point_reel[0][0][0], 1) * SIGNE_AXE_X   
    ry = round(point_reel[0][0][1], 1)
    return rx, ry

def detecter_cube(hsv_frame, cible_verrouillee=None):
    # 🟦 Masque Bleu
    mask_blue = cv2.inRange(hsv_frame, np.array([95, 80, 80]), np.array([140, 255, 255]))
    
    # 🟥 Masque Rouge (Plage bas + Plage haute du spectre HSV)
    mask_red1 = cv2.inRange(hsv_frame, np.array([0, 80, 80]), np.array([10, 255, 255]))
    mask_red2 = cv2.inRange(hsv_frame, np.array([170, 80, 80]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # 🟪 Combinaison des masques pour la détection globale
    mask = cv2.bitwise_or(mask_blue, mask_red)
    mask[0:ROI_TOP_Y, :] = 0 

    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  noyau, iterations=2)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, noyau, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidats = [c for c in contours if cv2.contourArea(c) >= 15]
    if not candidats:
        return None

    if cible_verrouillee is not None:
        cx_prec, y_prec = cible_verrouillee
        def _distance_cible(c):
            x, y, w, h = cv2.boundingRect(c)
            ccx = x + w // 2
            ccy = y + h
            return (ccx - cx_prec) ** 2 + (ccy - y_prec) ** 2
        c = min(candidats, key=_distance_cible)
    else:
        c = max(candidats, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)
    cx = x + w // 2

    proche_limite = (y + h) >= (HAUTEUR - 4)
    y_bas = min(y + h, HAUTEUR - 1)
    rx, ry = pixel_vers_cm(cx, y_bas)

    # 🎨 Détermination de la couleur majoritaire de la cible
    roi_blue = mask_blue[y:y+h, x:x+w]
    roi_red = mask_red[y:y+h, x:x+w]
    
    if cv2.countNonZero(roi_blue) > cv2.countNonZero(roi_red):
        couleur = "bleu"
    else:
        couleur = "rouge"

    return couleur, cx, y, w, h, rx, ry, proche_limite

def afficher_interface(frame, detection, phase, compteur):
    debug = frame.copy()
    cv2.line(debug, (0, ROI_TOP_Y), (LARGEUR, ROI_TOP_Y), (0, 0, 255), 2)
    cv2.rectangle(debug, (CENTRE_X - SEUIL_CENTRE_PX, 0), (CENTRE_X + SEUIL_CENTRE_PX, HAUTEUR), (0, 255, 0), 1)

    for pt in PTS_PIXELS:
        cv2.circle(debug, (int(pt[0]), int(pt[1])), 5, (255, 0, 255), -1)

    if detection:
        couleur, cx, y, w, h, rx, ry, proche_limite = detection
        x = cx - w // 2
        # Adapter la couleur du rectangle de l'interface graphique
        col = (255, 80, 0) if couleur == "bleu" else (0, 0, 255)
        cv2.rectangle(debug, (x,y), (x+w,y+h), col, 3)
        cv2.putText(debug, f"{couleur.upper()} X:{rx}cm Y:{ry}cm", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

    cv2.putText(debug, f"Phase : {phase}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(debug, f"Stock : {compteur}/2", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,150), 2)
    cv2.imshow("UGOT - Vision Homographique", debug)
    cv2.waitKey(1)

# ───────────────────────────────────────────────────────────────────────
#  MOUVEMENTS PILOTÉS DU ROBOT
# ───────────────────────────────────────────────────────────────────────
def avancer(vitesse=VIT_APPROCHE_MAX):    got.mecanum_move_speed(0, vitesse)
def reculer(vitesse=VIT_RECUL):           got.mecanum_move_speed(1, vitesse)
def tourner_gauche(vitesse=VIT_ROTATION): got.mecanum_turn_speed(2, -vitesse)
def tourner_droite(vitesse=VIT_ROTATION): got.mecanum_turn_speed(2, vitesse)
def stopper():                           got.mecanum_stop()

def ouvrir_pince():
    got.mechanical_clamp_release()
    time.sleep(1)

def fermer_pince():
    got.mechanical_clamp_close()
    time.sleep(1)

def exécuter_saisie():
    got.mechanical_joint_control(0, -99, 5, 2000) 
    time.sleep(2.5)
    fermer_pince()
    time.sleep(1.5)
    got.mechanical_joint_control(0, -30, 80, 2000) 
    time.sleep(2.5)

def exécuter_depot_sol():
    got.mechanical_joint_control(0, -55, 35, 2000) 
    time.sleep(1.5)
    stopper()
    ouvrir_pince()
    time.sleep(1.0)
    got.mechanical_joint_control(0, -30, 80, 2000)
    time.sleep(1.5)

def vocal(texte):
    got.play_audio_tts(texte, 0, True)

def coup_avance_final():
    if AVANCE_FINALE_SEC > 0:
        avancer(VIT_MIN_APPROCHE)
        time.sleep(AVANCE_FINALE_SEC)
    stopper()
    time.sleep(0.8)   
    stopper()

# ───────────────────────────────────────────────────────────────────────
#  AUTOMATE À ÉTATS FINIS PRINCIPAL (STATE MACHINE)
# ───────────────────────────────────────────────────────────────────────
def main():
    ROTATION_CUBE    = "ROTATION_CUBE"
    CENTRAGE_CUBE    = "CENTRAGE_CUBE"
    APPROCHE_CUBE    = "APPROCHE_CUBE"
    SAISIE_CUBE      = "SAISIE_CUBE"
    ROTATION_DEPOT   = "ROTATION_DEPOT"   
    AVANCE_DEPOT     = "AVANCE_DEPOT"     
    DEPOT_SOL        = "DEPOT_SOL"        
    RECUL_SECURITE   = "RECUL_SECURITE"
    TERMINE          = "TERMINE"

    ALPHA_LISSAGE = 0.35   
    lissage_cx    = None
    lissage_y_bas = None

    cubes_faits  = 0
    cible_active = None
    cible_position = None   
    etat         = ROTATION_CUBE
    chrono_pivot = time.time()
    chrono_sequence = None

    log = EnregistreurTests(filename='suivi_executions_tests.csv', scenario_nom='test_homographie_v9')
    log.demarrer_scenario()

    ouvrir_pince()
    vocal("System online")

    try:
        while True:
            frame = get_frame()
            if frame is None:
                continue

            hsv = filtrer_hsv(frame)
            
            if etat in [ROTATION_CUBE, CENTRAGE_CUBE, APPROCHE_CUBE]:
                detection = detecter_cube(hsv, cible_verrouillee=cible_position)
            else:
                detection = None

            if detection:
                couleur, cx, y, w, h, rx_brut, ry_brut, proche_limite = detection
                y_bas = y + h

                if lissage_cx is None:
                    lissage_cx, lissage_y_bas = cx, y_bas
                else:
                    lissage_cx    = ALPHA_LISSAGE * cx    + (1 - ALPHA_LISSAGE) * lissage_cx
                    lissage_y_bas = ALPHA_LISSAGE * y_bas + (1 - ALPHA_LISSAGE) * lissage_y_bas

                rx, ry = pixel_vers_cm(lissage_cx, lissage_y_bas)
                detection = (couleur, cx, y, w, h, rx, ry, proche_limite)
            else:
                if etat == ROTATION_CUBE:
                    lissage_cx, lissage_y_bas = None, None

            afficher_interface(frame, detection, etat, cubes_faits)

            # PHASE 1 : RECHERCHE PAR ROTATION
            if etat == ROTATION_CUBE:
                tourner_gauche(VIT_ROTATION)
                if detection:
                    cible_active = detection[0]
                    cible_position = (detection[1], detection[2] + detection[4])  
                    stopper()
                    vocal(f"{cible_active} target locked")
                    etat = CENTRAGE_CUBE
                elif time.time() - chrono_pivot > DUREE_360 * 3.0:
                    stopper()
                    vocal("Timeout")
                    log.sauvegarder_resultat("Échec", cubes_faits)
                    break

            # PHASE 2 : ALIGNEMENT LATÉRAL EN CM
            elif etat == CENTRAGE_CUBE:
                if not detection:
                    tourner_gauche(10)
                    continue
                
                _, cx, y, w, h, rx, ry, proche_limite = detection
                cible_position = (cx, y + h)  

                if abs(rx) > SEUIL_CENTRE_CM:
                    if rx > 0: tourner_droite(VIT_AJUSTEMENT)
                    else:         tourner_gauche(VIT_AJUSTEMENT)
                else:
                    stopper()
                    etat = APPROCHE_CUBE

            # PHASE 3 : APPROCHE PROPORTIONNELLE EN CM
            elif etat == APPROCHE_CUBE:
                if not detection:
                    avancer(10)
                    time.sleep(0.1)
                    stopper()
                    continue

                _, cx, y, w, h, rx, ry, proche_limite = detection
                cible_position = (cx, y + h)  

                if abs(rx) > 5.0:
                    stopper()
                    etat = CENTRAGE_CUBE
                    continue

                if proche_limite:
                    coup_avance_final()
                    etat = SAISIE_CUBE
                    continue

                if ry > DISTANCE_SAISIE_CM:
                    reste = ry - DISTANCE_SAISIE_CM

                    if reste < 4.0:
                        vit_dynamique = VIT_MIN_APPROCHE
                        if rx > SEUIL_CENTRE_CM:
                            got.mecanum_translate_speed(90, 8)
                        elif rx < -SEUIL_CENTRE_CM:
                            got.mecanum_translate_speed(-90, 8)
                        else:
                            avancer(vit_dynamique)
                        time.sleep(0.15)
                        stopper()
                        continue

                    vit_dynamique = VIT_MIN_APPROCHE + int((reste / 30.0) * (VIT_APPROCHE_MAX - VIT_MIN_APPROCHE))
                    vit_dynamique = min(VIT_APPROCHE_MAX, max(VIT_MIN_APPROCHE, vit_dynamique))
                    
                    if rx > SEUIL_CENTRE_CM:
                        got.mecanum_translate_speed(90, 10) 
                    elif rx < -SEUIL_CENTRE_CM:
                        got.mecanum_translate_speed(-90, 10) 
                    else:
                        avancer(vit_dynamique)
                else:
                    coup_avance_final()
                    etat = SAISIE_CUBE

            # PHASE 4 : SAISIE IMMÉDIATE
            elif etat == SAISIE_CUBE:
                stopper()
                time.sleep(0.6)
                exécuter_saisie()
                
                tourner_gauche(VIT_ROTATION + 10)
                chrono_sequence = time.time()
                etat = ROTATION_DEPOT

            # PHASE 5 : ROTATION À L'AVEUGLE
            elif etat == ROTATION_DEPOT:
                if time.time() - chrono_sequence >= DUREE_TOUR_DEPOT:
                    stopper()
                    avancer(VIT_APPROCHE_MAX)
                    chrono_sequence = time.time()
                    etat = AVANCE_DEPOT
                else:
                    tourner_gauche(VIT_ROTATION + 10)

            # PHASE 6 : AVANCE À L'AVEUGLE
            elif etat == AVANCE_DEPOT:
                if time.time() - chrono_sequence >= DUREE_AVANCE_DEPOT:
                    stopper()
                    etat = DEPOT_SOL
                else:
                    avancer(VIT_APPROCHE_MAX)

            # PHASE 7 : LÂCHER AU SOL
            elif etat == DEPOT_SOL:
                exécuter_depot_sol()
                cubes_faits += 1
                etat = RECUL_SECURITE

            # PHASE 8 : RETOUR EN ZONE DE RECHERCHE
            elif etat == RECUL_SECURITE:
                reculer(VIT_RECUL)
                time.sleep(2.5)
                stopper()
                fermer_pince()

                if cubes_faits < 2:
                    vocal("Searching next target")
                    ouvrir_pince()
                    cible_position = None  
                    lissage_cx, lissage_y_bas = None, None  
                    chrono_pivot = time.time()
                    etat = ROTATION_CUBE
                else:
                    etat = TERMINE

            # PHASE 9 : FIN DE LA MISSION
            elif etat == TERMINE:
                vocal("Task done")
                ouvrir_pince()
                log.sauvegarder_resultat("Succès", cubes_faits)
                break

    except KeyboardInterrupt:
        stopper()
        cv2.destroyAllWindows()
        print("[INFO] Arrêt.")
        
    except Exception as e:
        stopper()
        cv2.destroyAllWindows()
        print(f"[ERREUR] : {e}")

    stopper()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
