from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import time
from clasificador_carpetas import ClasificadorCarpetas, generar_resumen_excel
from product_extractor import ExtractorProductos, PathsConfig, OCRConfig, HeuristicsConfig
from registro_sanitario_extractor import RegistroSanitarioExtractor
from product_position_locator import ProductPositionLocator
from zip_utils import extraer_pdfs_de_zip, limpiar_zipcache


# =============================================================================
# Logging limpio
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logging.getLogger("pdfplumber").setLevel(logging.ERROR)


# =============================================================================
# CONFIGURACIÓN GLOBAL
# =============================================================================
CATEGORIAS_A_EXTRAER = {"MEDICAMENTOS"}
CATEGORIA_SIN = "AMBIGUOS"
EXTRAER_SIN_DETECCION = False
PAGINAS_A_LEER = 3

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_BIN    = r"C:\Users\DETPC\OneDrive\Desktop\tesseract\poppler-24.02.0\Library\bin"


# =============================================================================
# Utilidades de Cruce de Datos (ETL - Merge)
# =============================================================================
def realizar_cruce_datos(df_prod: pd.DataFrame, lista_rs: List[Dict]) -> pd.DataFrame:
    """
    Realiza un cruce inteligente (Merge) entre los productos de los contratos 
    y la base de datos de Registros Sanitarios extraída.
    
    Lógica de Cruce:
    1. Normalización Agresiva: Ambos campos de producto se limpian (minúsculas, sin espacios, 
       sin caracteres especiales).
    2. Cruce por Llave Única: Se intenta un match exacto sobre la versión normalizada.
    3. Inyección de Datos: Si hay match, se trae el 'Registro_Sanitario' y 'Producto_RS'.
    """
    if df_prod.empty:
        df_prod["Registro_Sanitario"] = ""
        df_prod["Producto_RS"] = ""
        return df_prod

    if not lista_rs:
        df_prod["Registro_Sanitario"] = ""
        df_prod["Producto_RS"] = ""
        return df_prod

    df_rs = pd.DataFrame(lista_rs)
    
    # Función de limpieza extrema para generar una llave de cruce (Match Key)
    def _limpiar_para_match(t):
        if not t: return ""
        t = str(t).lower()
        # Eliminar todo lo que no sea letras o números
        t = re.sub(r"[^a-z0-9]", "", t)
        return t
    
    # Crear columnas temporales para el cruce
    df_prod["_key_match"] = df_prod["Producto"].apply(_limpiar_para_match)
    df_rs["_key_match"]   = df_rs["Producto_RS"].apply(_limpiar_para_match)

    # Eliminar duplicados en la base de Registros para evitar explosión de filas en el merge
    df_rs = df_rs.drop_duplicates(subset=["_key_match"])

    # MERGE (LEFT JOIN): Mantenemos todos los productos del contrato
    df_merged = pd.merge(
        df_prod, 
        df_rs[["_key_match", "Registro_Sanitario", "Producto_RS"]], 
        on="_key_match", 
        how="left"
    )

    # Rellenar vacíos y limpiar
    df_merged["Registro_Sanitario"] = df_merged["Registro_Sanitario"].fillna("")
    df_merged["Producto_RS"] = df_merged["Producto_RS"].fillna("")

    # Eliminar columna temporal y reordenar para que Registro_Sanitario esté visible
    columnas = list(df_merged.columns)
    if "_key_match" in columnas: columnas.remove("_key_match")
    
    return df_merged[columnas]


def convertir_a_entero(valor, por_defecto: int = 0) -> int:
    try:
        if valor is None or valor == "":
            return por_defecto
        return int(float(valor))
    except Exception:
        return por_defecto


# =============================================================================
# Creación de extractores
# =============================================================================
def crear_extractor_productos() -> ExtractorProductos:
    return ExtractorProductos(
        paths=PathsConfig(
            tesseract_cmd=TESSERACT_PATH,
            poppler_bin=POPPLER_BIN,
        ),
        ocr=OCRConfig(
            dpi=200,
            idiomas="spa+eng",
            conf_minima=35,
            psm=6,
        ),
        heur=HeuristicsConfig(
            tol_cols_suave=1,
            tol_cols_fuerte=2,
            validacion_relajada_en_continuacion=False,
            fusion_lineas_colgantes=True,
            plumber_table_cfg=None,
        ),
    )


# =============================================================================
# Extracción de una carpeta
# =============================================================================
def _recopilar_pdfs_de_carpeta(carpeta: Path) -> List[tuple[str, str]]:
    lista: List[tuple[str, str]] = []
    for p in carpeta.iterdir():
        if p.is_file() and p.suffix.lower() == ".pdf":
            lista.append((str(p), "directo"))

    zipcache = carpeta / "__zipcache"
    limpiar_zipcache(zipcache)

    for p in carpeta.iterdir():
        if p.is_file() and p.suffix.lower() == ".zip":
            destino = zipcache / p.stem
            pdfs_extraidos = extraer_pdfs_de_zip(p, destino)
            for pdf in pdfs_extraidos:
                lista.append((str(pdf), p.name))
    return lista


def procesar_carpeta_para_extraccion(ruta_carpeta: str) -> Optional[str]:
    carpeta = Path(ruta_carpeta)
    inicio_carpeta = time.perf_counter()

    if not carpeta.exists(): return None

    lista_pdfs = _recopilar_pdfs_de_carpeta(carpeta)
    zipcache   = carpeta / "__zipcache"

    if not lista_pdfs:
        limpiar_zipcache(zipcache)
        return None

    logging.info(f"Extrayendo: {carpeta.name}")

    extractor_productos = crear_extractor_productos()
    extractor_registro  = RegistroSanitarioExtractor()
    locator             = ProductPositionLocator()

    todos_productos: List[Dict] = []
    maestro_rs: List[Dict] = []

    for ruta_pdf, origen in lista_pdfs:
        nombre_pdf = Path(ruta_pdf).name

        try:
            productos = extractor_productos.extraer_productos(ruta_pdf) or []
            for item in productos:
                item["Origen"] = origen
            todos_productos.extend(productos)
        except Exception:
            pass

        try:
            registros = extractor_registro.extraer_registros_y_productos_multi(ruta_pdf) or []
            for r in registros:
                r["Pdf"] = nombre_pdf
                r["Origen"] = origen
                maestro_rs.append(r)
        except Exception:
            pass

    if not todos_productos and not maestro_rs:
        limpiar_zipcache(zipcache)
        return None

    # Cruce de datos
    df_prod = pd.DataFrame(todos_productos)
    df_prod = realizar_cruce_datos(df_prod, maestro_rs)

    carpeta_salida = carpeta / "resultados"
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_excel = carpeta_salida / "productos_extraidos.xlsx"

    try:
        with pd.ExcelWriter(ruta_excel, engine="openpyxl") as writer:
            # Hoja de Productos
            df_prod.sort_values(by=["Pagina", "Fila"]).to_excel(writer, index=False, sheet_name="PRODUCTOS")
            
            # Hoja de Registros Sanitarios (Bitácora)
            if maestro_rs:
                pd.DataFrame(maestro_rs).to_excel(writer, index=False, sheet_name="REGISTROS_SANITARIOS")
            
            # Hoja de Tiempo
            fin_carpeta = time.perf_counter()
            pd.DataFrame([{"tiempo_total": round(fin_carpeta - inicio_carpeta, 2)}]).to_excel(writer, index=False, sheet_name="RESUMEN_PROCESO")

        # Localización
        resumen_hallazgos = []
        for ruta_pdf, _ in lista_pdfs:
            nombre_pdf = Path(ruta_pdf).name
            prod_pdf = df_prod[df_prod["Pdf"] == nombre_pdf].to_dict(orient="records")
            resumen_hallazgos.extend(locator.localizar_resumen(ruta_pdf, prod_pdf))
        
        if resumen_hallazgos:
            locator.exportar_resumen_excel(carpeta_salida / "Resumen_Hallazgos.xlsx", resumen_hallazgos)

    except Exception as e:
        logging.error(f"Error exportando Excel en {carpeta.name}: {e}")

    limpiar_zipcache(zipcache)
    return str(ruta_excel)


# =============================================================================
# Orquestador principal
# =============================================================================
def ejecutar_principal() -> None:
    ruta_base = Path(input("\nIngrese la ruta base: ").strip('"').strip())
    
    if not ruta_base.exists(): return

    clasificador = ClasificadorCarpetas()
    subcarpetas = sorted([p for p in ruta_base.iterdir() if p.is_dir() and p.name not in ["medicamentos", "insumos", "ambiguos"]])
    
    detalles_clasificacion = []
    for carpeta in subcarpetas:
        res = clasificador.clasificar_carpeta(carpeta, destino_base=ruta_base)
        detalles_clasificacion.append(res)

    generar_resumen_excel(detalles_clasificacion, ruta_base / "resumen_clasificacion.xlsx")

    logging.info("\nIniciando extracción masiva...")
    carpeta_med = ruta_base / "medicamentos"
    for carpeta in carpeta_med.iterdir():
        if carpeta.is_dir():
            procesar_carpeta_para_extraccion(str(carpeta))


if __name__ == "__main__":
    ejecutar_principal()
