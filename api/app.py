import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

from flask import Flask, request, jsonify
import numpy as np
import cv2
from deepface import DeepFace

sys.path.insert(0, str(Path(__file__).parent.parent))
from logger import setup_logger
from api.init import model_loader, setup_manager
from api.config import (
    THRESHOLD, MAX_SIZE_MB, ALLOWED_EXTENSIONS, 
    FACENET_MODEL, DEBUG, HOST, PORT, API_VERSION, API_NAME
)

logger = setup_logger(__name__)

app = Flask(__name__)


def initialize_app():
    """Inicializa la aplicación - ejecuta setup si es necesario"""
    logger.info("=" * 60)
    logger.info("🚀 INICIANDO ME VERIFIER API")
    logger.info("=" * 60)
    
    # Verificar si el modelo ya está entrenado
    models_dir = Path(__file__).parent.parent / 'models'
    model_file = models_dir / 'model.joblib'
    scaler_file = models_dir / 'scaler.joblib'
    
    if model_file.exists() and scaler_file.exists():
        logger.info("✅ Modelo y escalador encontrados")
        logger.info("Cargando recursos...")
        
        if model_loader.load_all():
            logger.info("✅ API lista para usar")
            return True
        else:
            logger.warning("⚠️ Error al cargar recursos")
            return False
    else:
        logger.warning("❌ Modelo no encontrado")
        logger.info("Ejecutando setup automático...")
        logger.info("")
        
        if setup_manager.run_setup(skip_evaluation=False):
            logger.info("")
            logger.info("=" * 60)
            logger.info("Cargando recursos...")
            
            if model_loader.load_all():
                logger.info("✅ API lista para usar")
                return True
            else:
                logger.error("❌ Error al cargar recursos después del setup")
                return False
        else:
            logger.error("❌ Setup falló")
            return False


def get_normativa_answer() -> Dict[str, Any]:
    """Genera la respuesta de normativa (ejemplo)"""
    return {
        "text": "Puedes retractarte dentro de 10 días corridos desde la notificación del resultado. Debes presentar un escrito formal en la secretaría académica adjuntando la documentación correspondiente.",
        "citations": [
            {
                "doc": "Reglamento Académico",
                "page": "12",
                "url": "https://universidad.edu/reglamento-academico.pdf"
            },
            {
                "doc": "Calendario Académico 2025",
                "section": "4.2",
                "url": "https://universidad.edu/calendario-2025.pdf"
            }
        ]
    }






@app.route('/', methods=['GET'])
def index():
    logger.debug("Solicitud GET /")
    
    return jsonify({
        'name': API_NAME,
        'version': API_VERSION,
        'status': 'running' if model_loader.is_ready() else 'degraded',
        'endpoints': {
            'info': 'GET /',
            'health': 'GET /healthz',
            'verify': 'POST /verify'
        }
    }), 200


@app.route('/healthz', methods=['GET'])
def healthz():
    logger.debug("Solicitud GET /healthz")
    
    status = {
        'status': 'healthy' if model_loader.is_ready() else 'degraded',
        'model_loaded': model_loader.model_loaded,
        'scaler_loaded': model_loader.scaler_loaded,
        'ready': model_loader.is_ready()
    }
    
    http_code = 200 if model_loader.is_ready() else 503
    return jsonify(status), http_code


@app.route('/verify', methods=['POST'])
def verify():
    logger.info("Solicitud POST /verify recibida")
    
    # Generar ID único para la solicitud
    request_id = str(uuid.uuid4())[:12]
    
    if not model_loader.is_ready():
        logger.error(f"Solicitud {request_id} /verify rechazada: recursos no cargados")
        return jsonify({
            'error': 'Model not loaded',
            'message': 'Por favor reinicia la API',
            'request_id': request_id
        }), 503
    
    if 'image' not in request.files:
        logger.warning(f"Solicitud {request_id} sin archivo 'image'")
        return jsonify({
            'error': 'No image provided',
            'request_id': request_id
        }), 400
    
    file = request.files['image']
    
    if not file.filename:
        logger.warning(f"Solicitud {request_id} con archivo sin nombre")
        return jsonify({
            'error': 'No filename provided',
            'request_id': request_id
        }), 400
    
    if '.' not in file.filename:
        logger.warning(f"Solicitud {request_id}: archivo sin extensión: {file.filename}")
        return jsonify({
            'error': 'File has no extension',
            'request_id': request_id
        }), 400
    
    file_ext = file.filename.rsplit('.', 1)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        logger.warning(f"Solicitud {request_id}: extensión no permitida: {file_ext}")
        return jsonify({
            'error': f'Only {list(ALLOWED_EXTENSIONS)} allowed',
            'request_id': request_id
        }), 400
    
    start_time = time.time()
    
    try:
        img_bytes = file.read()
        logger.debug(f"Solicitud {request_id}: imagen recibida: {len(img_bytes)} bytes")
        
        if len(img_bytes) > MAX_SIZE_MB * 1024 * 1024:
            logger.warning(f"Solicitud {request_id}: imagen demasiado grande: {len(img_bytes)} bytes")
            return jsonify({
                'error': f'Image too large (max {MAX_SIZE_MB}MB)',
                'request_id': request_id
            }), 400
        
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            logger.warning(f"Solicitud {request_id}: error al decodificar imagen")
            return jsonify({
                'error': 'Invalid image format',
                'request_id': request_id
            }), 400
        
        logger.debug(f"Solicitud {request_id}: imagen decodificada: {img.shape}")
        
        # Extraer embedding facial
        try:
            logger.debug(f"Solicitud {request_id}: extrayendo embedding con modelo: {FACENET_MODEL}")
            embeddings_objs = DeepFace.represent(
                img_path=img,
                model_name=FACENET_MODEL,
                enforce_detection=False
            )
            
            if not embeddings_objs:
                logger.warning(f"Solicitud {request_id}: no se detectó rostro en la imagen")
                return jsonify({
                    'status': 'error',
                    'message': 'No se detectó ningún rostro en la imagen',
                    'is_verified': False,
                    'confidence': 0.0,
                    'request_id': request_id
                }), 400
            
            embedding = embeddings_objs[0]['embedding']
            logger.debug(f"Solicitud {request_id}: embedding extraído: dimensión {len(embedding)}")
            
        except Exception as e:
            logger.error(f"Solicitud {request_id}: error extrayendo embedding: {e}")
            return jsonify({
                'status': 'error',
                'message': f'Error procesando rostro: {str(e)}',
                'request_id': request_id
            }), 400
        
        # Realizar predicción
        embedding_scaled = model_loader.scaler.transform([embedding])
        prediction = model_loader.model.predict(embedding_scaled)[0]
        probabilities = model_loader.model.predict_proba(embedding_scaled)[0]
        confidence = float(probabilities[prediction])
        
        logger.debug(f"Solicitud {request_id}: predicción: {prediction}, confianza: {confidence:.3f}")
        
        # Determinar si es la persona
        is_verified = bool(prediction == 1 and confidence >= THRESHOLD)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Construir respuesta SIMPLIFICADA
        result = {
            'status': 'success',
            'is_verified': is_verified,
            'confidence': round(confidence, 4),
            'threshold': THRESHOLD,
            'processing_time_ms': round(elapsed_ms, 1),
            'request_id': request_id,
            'metadata': {
                'model_version': API_VERSION,
                'face_detected': True,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        }
        
        # Si NO está verificado, agregar mensaje
        if not is_verified:
            result['message'] = 'La persona no está verificada en el sistema'
        
        log_status = "✅ VERIFICADO" if is_verified else "❌ NO VERIFICADO"
        logger.info(
            f"Solicitud {request_id}: {log_status} - "
            f"Confianza: {confidence:.3f} - "
            f"Umbral: {THRESHOLD} - "
            f"Tiempo: {elapsed_ms:.1f}ms"
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Solicitud {request_id}: error en /verify: {traceback.format_exc()}")
        return jsonify({
            'status': 'error',
            'message': f'Error procesando la solicitud: {str(e)}',
            'request_id': request_id
        }), 500

@app.errorhandler(404)
def not_found(error):
    logger.warning(f"Ruta no encontrada: {request.path}")
    return jsonify({
        'error': 'Endpoint not found',
        'path': request.path
    }), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Error interno: {error}")
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    if initialize_app():
        logger.info("=" * 60)
        logger.info("📍 Endpoints disponibles:")
        logger.info("   - GET  / (información)")
        logger.info("   - GET  /healthz (estado)")
        logger.info("   - POST /verify (verificación)")
        logger.info("=" * 60)
        logger.info(f"🚀 Servidor iniciado en http://{HOST}:{PORT}")
        logger.info("=" * 60)
        
        app.run(host=HOST, port=PORT, debug=DEBUG)
    else:
        logger.error("❌ No se pudo inicializar la aplicación")
        sys.exit(1)