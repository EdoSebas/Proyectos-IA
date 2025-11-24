"""
Sistema de Reconocimiento de Cédulas/IDs - Auto inicio-Sebas..
"""

import cv2
import numpy as np
import os   
import pickle
from pathlib import Path
import re

class ReconocimientoCedula:
    def __init__(self):
        # Detector para documentos (puedes cambiar por un detector específico si lo prefieres)
        self.doc_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.documentos_conocidos = {}
        self.archivo_datos = "cedulas_guardadas.pkl"
        print("Sistema de reconocimiento de cédulas inicializado")
    
    def extraer_caracteristicas(self, doc_roi):
        try:
            gris = cv2.cvtColor(doc_roi, cv2.COLOR_BGR2GRAY)
            doc_redimensionado = cv2.resize(gris, (200, 150))  # Tamaño mayor para documentos
            hist = cv2.calcHist([doc_redimensionado], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            
            # Agregar características adicionales para documentos
            edges = cv2.Canny(gris, 50, 150)
            edge_hist = cv2.calcHist([edges], [0], None, [256], [0, 256])
            edge_hist = cv2.normalize(edge_hist, edge_hist).flatten()
            
            # Combinar características
            caracteristicas_combinadas = np.concatenate([hist, edge_hist])
            return caracteristicas_combinadas
        except Exception as e:
            print(f"Error extrayendo características: {e}")
            return None
    
    def calcular_similitud(self, doc1, doc2):
        if doc1 is None or doc2 is None:
            return 0.0
        try:
            # Usar correlación para comparar histogramas
            similitud = cv2.compareHist(doc1, doc2, cv2.HISTCMP_CORREL)
            # Normalizar a 0-1
            return max(0.0, (similitud + 1) / 2)
        except:
            return 0.0
    
    def extraer_numero_desde_archivo(self, nombre_archivo):
        nombre_base = Path(nombre_archivo).stem
        
        # Buscar patrones de números (cédulas/IDs)
        numeros = re.findall(r'\d+', nombre_base)
        if numeros:
            return f"CC_{numeros[0]}"
        else:
            # Si no hay números, usar el nombre sin extensión
            nombre_limpio = re.sub(r'[^a-zA-Z0-9]', '', nombre_base)
            return f"DOC_{nombre_limpio}" if nombre_limpio else "Desconocido"
    
    def cargar_documentos_conocidos(self, carpeta="imagenes"):
        print(f"Cargando documentos desde: {carpeta}")
        
        if os.path.exists(self.archivo_datos):
            try:
                with open(self.archivo_datos, 'rb') as f:
                    self.documentos_conocidos = pickle.load(f)
                print(f"Cargadas {len(self.documentos_conocidos)} cédulas/documentos")
                return True
            except Exception as e:
                print(f"No se pudo cargar archivo existente: {e}")
        
        ruta_carpeta = Path(carpeta)
        if not ruta_carpeta.exists():
            print(f"Crea una carpeta '{carpeta}' con las fotos de las cédulas")
            return False
        
        archivos_procesados = 0
        
        for archivo_foto in ruta_carpeta.glob("*"):
            if archivo_foto.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            
            try:
                numero_doc = self.extraer_numero_desde_archivo(archivo_foto.name)
                imagen = cv2.imread(str(archivo_foto))
                
                if imagen is None:
                    continue
                
                # Preprocesamiento para documentos
                gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
                
                # Intentar detectar el documento completo
                alto, ancho = gris.shape
                doc_roi = imagen[0:alto, 0:ancho]  # Usar toda la imagen como documento
                
                caracteristicas = self.extraer_caracteristicas(doc_roi)
                
                if caracteristicas is not None:
                    if numero_doc not in self.documentos_conocidos:
                        self.documentos_conocidos[numero_doc] = []
                    self.documentos_conocidos[numero_doc].append(caracteristicas)
                    archivos_procesados += 1
                    print(f"Documento agregado: {archivo_foto.name} -> {numero_doc}")
                
            except Exception as e:
                print(f"Error procesando {archivo_foto.name}: {e}")
                continue
        
        if self.documentos_conocidos:
            with open(self.archivo_datos, 'wb') as f:
                pickle.dump(self.documentos_conocidos, f)
            print(f"Guardadas {len(self.documentos_conocidos)} cédulas/documentos")
            return True
        else:
            print("No se pudieron cargar documentos")
            return False
    
    def reconocer_documento(self, caracteristicas):
        if not self.documentos_conocidos or caracteristicas is None:
            return "Desconocido", 0.0
        
        mejor_numero = "Desconocido"
        mejor_similitud = 0.0
        
        for numero, lista_caracteristicas in self.documentos_conocidos.items():
            for carac_conocida in lista_caracteristicas:
                similitud = self.calcular_similitud(caracteristicas, carac_conocida)
                if similitud > mejor_similitud:
                    mejor_similitud = similitud
                    mejor_numero = numero
        
        return mejor_numero, mejor_similitud
    
    def obtener_color_confianza(self, confianza):
        """Devuelve el color según el porcentaje de confianza"""
        if confianza >= 0.7:  # 70% o más
            return (0, 255, 0)  # Verde
        elif confianza >= 0.5:  # 50% - 69%
            return (0, 165, 255)  # Naranja
        else:  # Menos de 50%
            return (0, 0, 255)  # Rojo
    
    def usar_webcam(self):
        print("Iniciando webcam para reconocimiento de cédulas...")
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
            
            # Detectar posibles documentos/rostros (como proxy para documentos)
            objetos = self.doc_cascade.detectMultiScale(gris, 1.3, 5)
            
            for (x, y, w, h) in objetos:
                # Expandir el área de detección para documentos
                expansion = 20
                x_exp = max(0, x - expansion)
                y_exp = max(0, y - expansion)
                w_exp = min(frame.shape[1] - x_exp, w + 2 * expansion)
                h_exp = min(frame.shape[0] - y_exp, h + 2 * expansion)
                
                doc_roi = frame[y_exp:y_exp+h_exp, x_exp:x_exp+w_exp]
                caracteristicas = self.extraer_caracteristicas(doc_roi)
                numero, confianza = self.reconocer_documento(caracteristicas)
                
                # Obtener color según confianza..
                color = self.obtener_color_confianza(confianza)
                
                # Dibujar rectángulo
                cv2.rectangle(frame, (x_exp, y_exp), (x_exp+w_exp, y_exp+h_exp), color, 3)
                
                # Crear etiqueta con información
                porcentaje = confianza * 100
                etiqueta = f"{numero} ({porcentaje:.1f}%)"
                
                # Fondo para el texto
                text_size = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                cv2.rectangle(frame, 
                            (x_exp, y_exp - text_size[1] - 10), 
                            (x_exp + text_size[0], y_exp), 
                            color, -1)
                
                # Texto
                cv2.putText(frame, etiqueta, (x_exp, y_exp - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Indicador de confianza visual
                bar_width = 200
                bar_height = 10
                bar_x = x_exp
                bar_y = y_exp + h_exp + 10
                
                # Barra de fondo
                cv2.rectangle(frame, (bar_x, bar_y), 
                            (bar_x + bar_width, bar_y + bar_height), 
                            (100, 100, 100), -1)
                
                # Barra de progreso
                progress_width = int(bar_width * confianza)
                cv2.rectangle(frame, (bar_x, bar_y), 
                            (bar_x + progress_width, bar_y + bar_height), 
                            color, -1)
            
            # Leyenda de colores
            cv2.putText(frame, "Verde: >=70% | Naranja: 50-69% | Rojo: <50%", 
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Reconocimiento de Cedulas/IDs - Presiona Q para salir', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# Ejecución automática
if __name__ == "__main__":
    print("INICIANDO RECONOCIMIENTO DE CÉDULAS/IDs...")
    
    sistema = ReconocimientoCedula()
    
    # Cargar documentos automáticamente
    if sistema.cargar_documentos_conocidos("imagenes"):
        print("\nIniciando webcam automáticamente en 3 segundos...")
        print("COLORES:")
        print("  - VERDE: Confianza >= 70%")
        print("  - NARANJA: Confianza 50-69%")
        print("  - ROJO: Confianza < 50%")
        
        import time
        time.sleep(3)
        sistema.usar_webcam()
    else:
        print("No se pudieron cargar documentos. Crea una carpeta 'imagenes' con fotos de cédulas.")
        print("Nombra las fotos como: cc1.jpg, cc2.jpg, etc.")