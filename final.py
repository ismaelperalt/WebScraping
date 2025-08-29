from flask import Flask, request, jsonify
import threading
import time
import pandas as pd
import cv2
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import easyocr
import tensorflow as tf
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import csv
from queue import Queue

app = Flask(__name__)

csv_lock = threading.Lock()
CSV_RESULTADOS = "resultados.csv"
reader = easyocr.Reader(['en'], gpu=False, recog_network='latin_g2')  # 🧠 Lector global

def segment_characters(image_path):
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, img_bin = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(img_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 10:
            char_roi = img_bin[y:y+h, x:x+w]
            rois.append((x, char_roi))
    rois_sorted = sorted(rois, key=lambda c: c[0])
    return [roi for _, roi in rois_sorted]

def recognize_single_char(roi_bin_inv):
    roi_normal = cv2.bitwise_not(roi_bin_inv)
    roi_resized = cv2.resize(roi_normal, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_GRAY2RGB)
    try:
        result = reader.readtext(roi_rgb, detail=0, allowlist='0123456789abcdefghijklmnopqrstuvwxyz')
        return result[0].strip() if result else ""
    except tf.errors.InvalidArgumentError as e:
        print(f"Error con TensorFlow: {str(e)}. Reiniciando proceso...")
        return ""

def ocr_segmented_characters(image_path):
    rois = segment_characters(image_path)
    return "".join([recognize_single_char(roi) for roi in rois])

def procesar_cedula(cedula, max_intentos):
    driver = None
    resultado = {
        "cedula": cedula,
        "procesado": False,
        "mensaje": "",
        "datos": {}
    }
    try:
        service = Service(ChromeDriverManager().install())
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")

        driver = webdriver.Chrome(service=service, options=chrome_options)
        driver.get("https://servicios.educacion.gob.ec/titulacion25-web/faces/paginas/consulta-titulos-refrendados.xhtml")

        for intento in range(max_intentos):
            try:
                print(f"[{cedula}] Intento {intento + 1} de {max_intentos}")

                driver.refresh()
                time.sleep(3)

                cedula_field = WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.ID, "formBusqueda:cedula"))
                )
                cedula_field.clear()
                cedula_field.send_keys(cedula)

                captcha_image = WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.ID, "formBusqueda:capimg"))
                )
                captcha_image.screenshot("captcha.png")
                captcha_text = ocr_segmented_characters("captcha.png")
                print("Texto detectado en el CAPTCHA:", captcha_text)

                captcha_field = driver.find_element(By.ID, "formBusqueda:captcha")
                captcha_field.clear()
                captcha_field.send_keys(captcha_text.strip())

                driver.find_element(By.ID, "formBusqueda:clBuscar").click()

                WebDriverWait(driver, 13).until(
                    EC.presence_of_element_located((By.XPATH, "//tr[contains(@class, 'rf-dt-r')]"))
                )

                datos = {}
                keys = ["institucion", "titulo", "especialidad", "fecha"]
                for key, idx in zip(keys, [4, 5, 6, 7]):
                    datos[key] = driver.find_element(By.XPATH, f"(//tr[contains(@class, 'rf-dt-r')])[1]//td[{idx}]").text.strip()

                resultado["procesado"] = True
                resultado["mensaje"] = "Datos encontrados"
                resultado["datos"] = datos

                return resultado

            except Exception as e:
                print(f"Error en intento {intento + 1} para {cedula}: {e}")
                time.sleep(2)

        resultado["mensaje"] = "No se pudo obtener información después de los intentos"
        return resultado

    finally:
        if driver:
            driver.quit()

def guardar_resultado_en_csv(resultado):
    with csv_lock:
        with open(CSV_RESULTADOS, mode="a", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=["cedula", "procesado", "mensaje", "institucion", "titulo", "especialidad", "fecha"])
            if archivo.tell() == 0:
                escritor.writeheader()
            fila = {
                "cedula": resultado["cedula"],
                "procesado": resultado["procesado"],
                "mensaje": resultado["mensaje"],
                "institucion": resultado["datos"].get("institucion", ""),
                "titulo": resultado["datos"].get("titulo", ""),
                "especialidad": resultado["datos"].get("especialidad", ""),
                "fecha": resultado["datos"].get("fecha", ""),
            }
            escritor.writerow(fila)

@app.route('/procesar', methods=['POST'])
def procesar_api():
    data = request.get_json()
    cedulas = data.get("cedulas")

    if not cedulas:
        return {"error": "Debe enviar la lista o cédula en 'cedulas'"}, 400

    if isinstance(cedulas, str):
        cedulas = [c.strip() for c in cedulas.split(",") if c.strip()]
    elif not isinstance(cedulas, list):
        return {"error": "El campo 'cedulas' debe ser una lista o cadena separada por comas"}, 400

    hilos = int(data.get("hilos", 3))
    intentos = int(data.get("intentos", 3))

    resultados = []
    resultados_lock = threading.Lock()
    cedulas_queue = Queue()

    for ced in cedulas:
        cedulas_queue.put(ced)

    def worker():
        while not cedulas_queue.empty():
            try:
                cedula = cedulas_queue.get_nowait()
                res = procesar_cedula(cedula, intentos)
                guardar_resultado_en_csv(res)
                with resultados_lock:
                    resultados.append(res)
            except Exception as e:
                print(f"❌ Error en hilo al procesar cédula: {e}")

    threads = []
    for _ in range(hilos):
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    return jsonify(resultados)

if __name__ == '__main__':
    app.run(debug=True)
