import os
from bing_image_downloader import downloader

# --- Configuración ---

# 💡 ¡Este es el paso más importante!
# Basado en nuestra conversación anterior, no uses "hombre".
# Usa búsquedas específicas para obtener "negativos difíciles".
# Por ejemplo, si tus fotos "me" son de un hombre blanco, usa:
query = "white man face"

limit = 100  # Número de imágenes que quieres descargar
output_dir = 'imagenes_descargadas'
# ---------------------

# Asegurarse de que el directorio de salida exista
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"Descargando {limit} imágenes para la búsqueda: '{query}'...")

try:
    downloader.download(
        query,
        limit=limit,
        output_dir=output_dir,
        adult_filter_off=False,  # Mantener el filtro de adultos activado
        force_replace=False,
        timeout=60,
        verbose=True
    )

    print("\n--- ¡Descarga Completa! ---")
    # Las imágenes se guardan en una subcarpeta con el nombre de la búsqueda
    print(f"Imágenes guardadas en: {os.path.join(output_dir, query.replace(' ', '_'))}")
    print("IMPORTANTE: Revisa manualmente las imágenes antes de usarlas.")

except Exception as e:
    print(f"Ha ocurrido un error durante la descarga: {e}")
    print("Esto a veces ocurre si Bing bloquea la solicitud.")
    print("Intenta de nuevo más tarde o con una búsqueda diferente.")