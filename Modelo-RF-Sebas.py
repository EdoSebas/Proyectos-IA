"""
Sistema de Reconocimiento Facial - Auto inicio-Sebas.
"""

import cv2

import numpy as np
import os   
import pickle
from pathlib import Path
import re

class ReconocimientoFacialSimple:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.rostros_conocidos = {}
        self.archivo_datos = "rostros_guardados.pkl"
        print("Sistema de reconocimiento facial inicializado")
    
    def extraer_caracteristicas(self, cara_roi):
        try:
            gris = cv2.cvtColor(cara_roi, cv2.COLOR_BGR2GRAY)
            cara_redimensionada = cv2.resize(gris, (100, 100))
            hist = cv2.calcHist([cara_redimensionada], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist
        except Exception as e:
            return None
    
    def calcular_similitud(self, cara1, cara2):
        if cara1 is None or cara2 is None:
            return 0.0
        similitud = cv2.compareHist(cara1, cara2, cv2.HISTCMP_CORREL)
        return max(0.0, (similitud + 1) / 2)
    
    def extraer_nombre_desde_archivo(self, nombre_archivo):
        nombre_base = Path(nombre_archivo).stem
        nombre = re.sub(r'\d+', '', nombre_base).strip()
        return nombre if nombre else "Desconocido"
    
    def cargar_rostros_conocidos(self, carpeta="imagenes"):
        print(f"Cargando rostros desde: {carpeta}")
        
        if os.path.exists(self.archivo_datos):
            try:
                with open(self.archivo_datos, 'rb') as f:
                    self.rostros_conocidos = pickle.load(f)
                print(f"Cargadas {len(self.rostros_conocidos)} personas")
                return True
            except:
                print("No se pudo cargar archivo existente")
        
        ruta_carpeta = Path(carpeta)
        if not ruta_carpeta.exists():
            print(f"Crea una carpeta '{carpeta}' con tus fotos")
            return False
        
        archivos_procesados = 0
        
        for archivo_foto in ruta_carpeta.glob("*"):
            if archivo_foto.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            
            try:
                nombre_persona = self.extraer_nombre_desde_archivo(archivo_foto.name)
                imagen = cv2.imread(str(archivo_foto))
                
                if imagen is None:
                    continue
                
                gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
                caras = self.face_cascade.detectMultiScale(gris, 1.1, 4)
                
                if len(caras) == 0:
                    continue
                
                x, y, w, h = caras[0]
                cara_roi = imagen[y:y+h, x:x+w]
                caracteristicas = self.extraer_caracteristicas(cara_roi)
                
                if caracteristicas is not None:
                    if nombre_persona not in self.rostros_conocidos:
                        self.rostros_conocidos[nombre_persona] = []
                    self.rostros_conocidos[nombre_persona].append(caracteristicas)
                    archivos_procesados += 1
                    print(f"Foto agregada: {archivo_foto.name} -> {nombre_persona}")
                
            except Exception as e:
                continue
        
        if self.rostros_conocidos:
            with open(self.archivo_datos, 'wb') as f:
                pickle.dump(self.rostros_conocidos, f)
            print(f"Guardadas {len(self.rostros_conocidos)} personas")
            return True
        else:
            print("No se pudieron cargar rostros")
            return False
    
    def reconocer_rostro(self, caracteristicas):
        if not self.rostros_conocidos or caracteristicas is None:
            return "Desconocido", 0.0
        
        mejor_nombre = "Desconocido"
        mejor_similitud = 0.0
        
        for nombre, lista_caracteristicas in self.rostros_conocidos.items():
            for carac_conocida in lista_caracteristicas:
                similitud = self.calcular_similitud(caracteristicas, carac_conocida)
                if similitud > mejor_similitud:
                    mejor_similitud = similitud
                    mejor_nombre = nombre
        
        if mejor_similitud < 0.6:
            return "Desconocido", mejor_similitud
        
        return mejor_nombre, mejor_similitud
    
    def usar_webcam(self):
        print("Iniciando webcam...")
        print("Presiona 'q' para salir")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: No se puede acceder a la webcam")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            caras = self.face_cascade.detectMultiScale(gris, 1.3, 5)
            
            for (x, y, w, h) in caras:
                cara_roi = frame[y:y+h, x:x+w]
                caracteristicas = self.extraer_caracteristicas(cara_roi)
                nombre, confianza = self.reconocer_rostro(caracteristicas)
                
                color = (0, 255, 0) if nombre != "Desconocido" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                etiqueta = f"{nombre} ({confianza*100:.0f}%)"
                cv2.putText(frame, etiqueta, (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.imshow('Reconocimiento Facial - Presiona Q para salir', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# Ejecución automática - sin menú
if __name__ == "__main__":
    print("INICIANDO RECONOCIMIENTO FACIAL...")
    
    sistema = ReconocimientoFacialSimple()
    
    # Cargar rostros automáticamente
    if sistema.cargar_rostros_conocidos("imagenes"):
        print("\nIniciando webcam automaticamente en 3 segundos...")
        import time
        time.sleep(3)
        sistema.usar_webcam()
    else:
        print("No se pudieron cargar rostros. Crea una carpeta 'imagenes' con fotos.")