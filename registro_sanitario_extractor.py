from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict, Optional, Set
import pdfplumber

class RegistroSanitarioExtractor:
    """
    EXTRACTOR DE REGISTROS SANITARIOS (ETL Especializado).
    
    Esta clase implementa una lógica de extracción híbrida para certificados del SERCOP/ARCSA.
    Soporta múltiples certificados dentro de un mismo archivo PDF y maneja 3+ formatos
    distintos de maquetación mediante expresiones regulares robustas.
    """

    def __init__(self) -> None:
        # REGEX 1: Nombre del Producto (Soporta 3+ formatos)
        # Captura el texto después de etiquetas comunes como "Producto denominado", "Nombre de Producto", etc.
        # Se detiene al encontrar etiquetas de la siguiente sección (Forma Farmacéutica, Registro, etc.)
        self.rx_producto = re.compile(
            r"(?:Producto\s+denominado|Nombre\s+de(?:l)?\s+Producto|Denominaci[oó]n\s+de(?:l)?\s+Producto|Nombre\s+del\s+Medicamento|Nombre\s+comercial|Nombre\s+gen[eé]rico)\s*[:\-]?\s*(?P<val>.+?)(?:\n|Forma\s+Farmac[eé]utica|REGISTRO|CONCENTRACI[ÓO]N|PRESENTACI[ÓO]N|Tipo\s+de|Estado|$)",
            re.IGNORECASE | re.DOTALL
        )

        # REGEX 2: Código de Registro Sanitario
        # Busca el patrón estándar de registros sanitarios (ej: 1234-MAE-0123 o similares)
        self.rx_registro_linea = re.compile(
            r"REGISTRO\s+SANITARIO\s*(?:No\.?|Nro\.?|Número)?\s*[:\-]?\s*(?P<code>[A-Z0-9\-.]+)",
            re.IGNORECASE
        )

    def _norm_texto(self, t: str) -> str:
        """
        Limpieza profunda de ruido en el texto extraído.
        Elimina caracteres de control, recorta espacios y remueve puntuación sobrante.
        """
        if not t: return ""
        # Eliminar saltos de línea y tabulaciones
        t = re.sub(r"[\t\r\f\v\n]", " ", t)
        # Colapsar espacios múltiples
        t = re.sub(r"\s+", " ", t)
        # Limpieza de bordes (puntos, comas, espacios)
        return t.strip(" .:;\"'*_[]")

    def extraer_registros_y_productos_multi(self, ruta_pdf: str) -> List[Dict[str, str]]:
        """
        EXTRACCIÓN MULTI-REGISTRO:
        Itera por el PDF, segmenta por bloques lógicos y extrae cada par (Nombre + Registro).
        
        Lógica:
        1. Une el texto de todas las páginas.
        2. Segmenta el texto usando el delimitador 'REGISTRO SANITARIO' como ancla.
        3. En cada bloque, busca de forma independiente el nombre y el código.
        """
        resultados: List[Dict[str, str]] = []
        vistos: Set[str] = set()

        try:
            with pdfplumber.open(ruta_pdf) as pdf:
                # Extraemos todo el texto con preservación de estructura básica
                texto_completo = "\n".join([p.extract_text() or "" for p in pdf.pages])
                
                # SEGMENTACIÓN: Si un PDF tiene 6 registros, habrá 6 anclas de "REGISTRO SANITARIO"
                # Usamos un lookahead (?=...) para no consumir el delimitador en el split
                bloques = re.split(r"(?=REGISTRO\s+SANITARIO)", texto_completo, flags=re.IGNORECASE)

                for bloque in bloques:
                    # Filtro de seguridad: bloques muy cortos suelen ser ruido
                    if len(bloque.strip()) < 40: continue
                    
                    m_reg = self.rx_registro_linea.search(bloque)
                    m_prod = self.rx_producto.search(bloque)

                    if m_reg and m_prod:
                        reg_cod = self._norm_texto(m_reg.group("code"))
                        prod_nom = self._norm_texto(m_prod.group("val"))
                        
                        # Evitar duplicados exactos en el mismo archivo
                        key = f"{reg_cod}|{prod_nom}".upper()
                        if key not in vistos:
                            resultados.append({
                                "Producto_RS": prod_nom,
                                "Registro_Sanitario": reg_cod
                            })
                            vistos.add(key)
                            
                # SOPORTE TERCER FORMATO: Búsqueda global si la segmentación no dio frutos
                if not resultados:
                    # Intento de captura global si el formato es muy distinto (ej: tablas sin anclas claras)
                    all_regs = self.rx_registro_linea.findall(texto_completo)
                    all_prods = self.rx_producto.findall(texto_completo)
                    
                    if len(all_regs) == len(all_prods) and len(all_regs) > 0:
                        for r, p in zip(all_regs, all_prods):
                            resultados.append({
                                "Producto_RS": self._norm_texto(p),
                                "Registro_Sanitario": self._norm_texto(r)
                            })

        except Exception as e:
            # Silencioso en producción, pero útil para depuración
            print(f"[ERROR] En Extractor RS ({Path(ruta_pdf).name}): {e}")
        
        return resultados

    def extraer_registro_y_producto(self, ruta_pdf: str) -> Dict[str, Optional[str]]:
        """Mantiene compatibilidad con versiones previas devolviendo el primer hallazgo."""
        pares = self.extraer_registros_y_productos_multi(ruta_pdf)
        if not pares:
            return {"registro": None, "producto": None}
        return {
            "registro": pares[0]["Registro_Sanitario"],
            "producto": pares[0]["Producto_RS"]
        }
