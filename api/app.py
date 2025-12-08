from datetime import datetime, timezone
import time
import os
import json
import logging
import uuid
import hashlib
from typing import Optional, List, Dict, Tuple
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify
import cv2
from PIL import Image
import io
import base64

from mongo_logger import mongo_logger

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('/app/logs/verify_service.log')
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ==================== SISTEMA DE VERIFICACIÓN FACIAL ====================

class FaceVerifier:
    def __init__(self):
        self.reference_faces = {}
        self.embeddings_cache = {}
        self.reference_dir = Path("/app/reference_faces")
        self.threshold = float(os.getenv('FACE_THRESHOLD', 0.75))
        self.margin = float(os.getenv('FACE_MARGIN', 0.10))
        
        # Cargar caras de referencia al iniciar
        self.load_reference_faces()
        
    def load_reference_faces(self):
        """Cargar caras de referencia desde el directorio"""
        try:
            if not self.reference_dir.exists():
                logger.warning(f"Directorio de referencia no encontrado: {self.reference_dir}")
                self.reference_dir.mkdir(parents=True, exist_ok=True)
                return
            
            # Buscar imágenes en el directorio
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_files = []
            
            for ext in image_extensions:
                image_files.extend(list(self.reference_dir.glob(f'*{ext}')))
                image_files.extend(list(self.reference_dir.glob(f'*{ext.upper()}')))
            
            if not image_files:
                logger.warning(f"No se encontraron imágenes de referencia en {self.reference_dir}")
                logger.info(f"✅ Creado directorio de referencia: {self.reference_dir}")
                # Crear archivo de ejemplo si no hay imágenes
                self.create_example_reference()
                return
            
            logger.info(f"📸 Cargando {len(image_files)} imágenes de referencia...")
            
            for img_path in image_files:
                try:
                    # Extraer nombre de la persona del nombre del archivo
                    person_name = img_path.stem
                    
                    # Cargar imagen
                    img = cv2.imread(str(img_path))
                    if img is None:
                        logger.warning(f"No se pudo cargar imagen: {img_path}")
                        continue
                    
                    # Convertir a RGB
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Generar embedding (simulado por ahora)
                    embedding = self.generate_embedding_simulated(img_rgb, person_name)
                    
                    # Guardar en cache
                    self.reference_faces[person_name] = {
                        'path': str(img_path),
                        'embedding': embedding,
                        'name': person_name
                    }
                    
                    logger.info(f"  ✅ Cargado: {person_name} ({img.shape[1]}x{img.shape[0]})")
                    
                except Exception as e:
                    logger.error(f"Error cargando {img_path}: {e}")
            
            logger.info(f"✅ Cargadas {len(self.reference_faces)} caras de referencia")
            
        except Exception as e:
            logger.error(f"Error en load_reference_faces: {e}")
    
    def create_example_reference(self):
        """Crear ejemplos de referencia para testing"""
        try:
            # Crear imagen de ejemplo simple (cuadrado negro con texto)
            from PIL import Image, ImageDraw, ImageFont
            import numpy as np
            
            example_names = ["Ana Pérez", "Luis Soto", "María Gómez"]
            
            for name in example_names:
                # Crear imagen simple
                img = Image.new('RGB', (300, 300), color='black')
                draw = ImageDraw.Draw(img)
                
                # Intentar usar fuente, fallback a default
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
                except:
                    font = ImageFont.load_default()
                
                # Dibujar texto
                text = f"REF: {name}"
                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                position = ((300 - text_width) // 2, (300 - text_height) // 2)
                draw.text(position, text, fill='white', font=font)
                
                # Guardar imagen
                filename = f"{name.replace(' ', '_')}.jpg"
                save_path = self.reference_dir / filename
                img.save(save_path)
                
                logger.info(f"✅ Creada referencia de ejemplo: {filename}")
                
                # Generar embedding simulado
                img_array = np.array(img)
                embedding = self.generate_embedding_simulated(img_array, name)
                
                self.reference_faces[name] = {
                    'path': str(save_path),
                    'embedding': embedding,
                    'name': name
                }
                
        except Exception as e:
            logger.error(f"Error creando ejemplos: {e}")
    
    def generate_embedding_simulated(self, image, name):
        """Generar embedding simulado (REEMPLAZAR CON TU LÓGICA REAL)"""
        # TODO: Reemplazar con tu lógica real de embedding facial
        
        # Por ahora, generamos un embedding fijo basado en el hash del nombre
        # Esto es solo para demostración - necesitas implementar el embedding real
        
        # Crear embedding "único" basado en el nombre
        name_hash = hashlib.md5(name.encode()).hexdigest()
        hash_int = int(name_hash[:8], 16)
        
        # Generar vector de 128 dimensiones (como FaceNet)
        np.random.seed(hash_int % 10000)
        embedding = np.random.randn(128).astype(np.float32)
        
        # Normalizar
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def verify_face(self, image_bytes):
        """Verificar cara contra referencia"""
        start_time = time.time()
        
        try:
            # Convertir bytes a imagen OpenCV
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise ValueError("No se pudo decodificar la imagen")
            
            # Convertir a RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Generar embedding para la cara de entrada
            # TODO: Reemplazar con detección y embedding real
            input_embedding = self.generate_embedding_simulated(img_rgb, "input_face")
            
            # Comparar con todas las caras de referencia
            best_match = None
            best_score = 0.0
            all_scores = []
            
            for ref_name, ref_data in self.reference_faces.items():
                ref_embedding = ref_data['embedding']
                
                # Calcular similitud (cosine similarity)
                similarity = np.dot(input_embedding, ref_embedding)
                score = float(similarity)  # Convertir a float normal
                
                # Normalizar score a rango [0, 1] (simulado)
                # En realidad, la similitud coseno ya está en [-1, 1]
                normalized_score = (score + 1) / 2  # Convertir [-1, 1] -> [0, 1]
                
                all_scores.append({
                    'name': ref_name,
                    'score': normalized_score
                })
                
                if normalized_score > best_score:
                    best_score = normalized_score
                    best_match = ref_name
            
            # Ordenar por score descendente
            all_scores.sort(key=lambda x: x['score'], reverse=True)
            
            # Determinar decisión según umbrales
            if best_score >= self.threshold:
                decision = "identified"
                identity = {
                    "name": best_match,
                    "score": best_score,
                    "matched": True
                }
            elif best_score >= (self.threshold - self.margin):
                decision = "ambiguous"
                identity = {
                    "name": best_match,
                    "score": best_score,
                    "matched": False
                }
            else:
                decision = "unknown"
                identity = None
            
            processing_time = time.time() - start_time
            
            result = {
                'success': True,
                'decision': decision,
                'identity': identity,
                'candidates': all_scores[:5],  # Top 5 candidatos
                'best_score': best_score,
                'processing_time': processing_time,
                'num_references': len(self.reference_faces),
                'input_image_shape': img.shape
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error en verify_face: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }

# Instancia global del verificador
face_verifier = FaceVerifier()

# ==================== ENDPOINT DE VERIFY PP2 ====================

@app.route('/verify', methods=['POST'])
def verify_endpoint():
    """
    Endpoint PP2 para verificación facial
    Compatible con especificación PP3 para el orquestador
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    # Obtener headers para analítica
    user_id = request.headers.get('X-User-Id', 'anonymous')
    user_type = request.headers.get('X-User-Type', 'unknown')
    user_role = request.headers.get('X-User-Role', 'basic')
    
    # Verificar autorización básica
    auth_header = request.headers.get('Authorization')
    token = None
    if auth_header and auth_header.startswith('Bearer '):
        token = auth_header[7:]
    
    # Preparar datos para logging de acceso
    access_log_data = {
        'request_id': request_id,
        'timestamp': datetime.now(timezone.utc),
        'route': '/verify',
        'user': {
            'id': user_id,
            'type': user_type,
            'role': user_role
        },
        'input': {
            'has_image': False,
            'size_bytes': 0,
            'content_type': None,
            'authorized': bool(token)
        },
        'service_type': 'pp2_verify',
        'endpoint': request.url,
        'ip': request.remote_addr[:15] if request.remote_addr else None
    }
    
    try:
        # Verificar que haya archivo
        if 'image' not in request.files:
            error_msg = "No se proporcionó imagen en el campo 'image'"
            return create_error_response(request_id, error_msg, start_time, access_log_data, 400)
        
        image_file = request.files['image']
        
        # Validar que el archivo no esté vacío
        if image_file.filename == '':
            error_msg = "Nombre de archivo vacío"
            return create_error_response(request_id, error_msg, start_time, access_log_data, 400)
        
        # Validar tipo de contenido
        allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
        content_type = image_file.content_type.lower() if image_file.content_type else ''
        
        if not any(allowed in content_type for allowed in allowed_types):
            error_msg = f"Tipo de archivo no permitido: {content_type}. Tipos permitidos: {allowed_types}"
            return create_error_response(request_id, error_msg, start_time, access_log_data, 415)
        
        # Leer y validar tamaño de imagen
        image_bytes = image_file.read()
        image_size = len(image_bytes)
        
        # Limitar tamaño a 5MB
        max_size = 5 * 1024 * 1024
        if image_size > max_size:
            error_msg = f"Imagen demasiado grande ({image_size} bytes). Máximo: {max_size} bytes"
            return create_error_response(request_id, error_msg, start_time, access_log_data, 413)
        
        # Calcular hash para privacidad
        image_hash = hashlib.sha256(image_bytes).hexdigest()
        
        # Actualizar datos de entrada para logging
        access_log_data['input'].update({
            'has_image': True,
            'size_bytes': image_size,
            'content_type': content_type,
            'image_hash': f"sha256:{image_hash[:32]}"
        })
        
        # Procesar verificación facial
        verify_result = face_verifier.verify_face(image_bytes)
        
        # Si hay error en la verificación
        if not verify_result.get('success', False):
            error_msg = verify_result.get('error', 'Error desconocido en verificación')
            return create_error_response(request_id, error_msg, start_time, access_log_data, 500)
        
        # Calcular tiempo total
        total_time = time.time() - start_time
        
        # Preparar respuesta según especificación PP3
        if verify_result['decision'] == "identified":
            identity_info = {
                "name": verify_result['identity']['name'],
                "score": verify_result['identity']['score']
            }
        elif verify_result['decision'] == "ambiguous":
            identity_info = {
                "name": verify_result['identity']['name'],
                "score": verify_result['identity']['score']
            }
        else:
            identity_info = None
        
        # Formatear candidatos
        candidates = []
        for candidate in verify_result.get('candidates', []):
            candidates.append({
                "name": candidate['name'],
                "score": candidate['score']
            })
        
        # Loggear servicio de verificación
        service_log_data = {
            'request_id': request_id,
            'timestamp': datetime.now(timezone.utc),
            'service_type': 'pp2_verify',
            'service_name': os.getenv('SERVICE_NAME', 'FaceVerifier'),
            'endpoint': '/verify',
            'latency_ms': round(verify_result['processing_time'] * 1000, 2),
            'status_code': 200,
            'payload_size_bytes': image_size,
            'result': {
                'decision': verify_result['decision'],
                'best_score': verify_result.get('best_score', 0),
                'num_candidates': len(candidates),
                'num_references': verify_result.get('num_references', 0)
            },
            'timeout': False,
            'error': None
        }
        
        # Guardar logs en MongoDB si está disponible
        if mongo_logger.is_connected():
            try:
                mongo_logger.log_service(service_log_data)
            except Exception as e:
                logger.error(f"Error guardando service_log: {e}")
        
        # Actualizar y guardar access log
        access_log_data.update({
            'decision': verify_result['decision'],
            'identity': identity_info,
            'timing_ms': round(total_time * 1000, 2),
            'status_code': 200,
            'errors': None,
            'pp2_summary': {
                'queried': 1,
                'timeouts': 0,
                'best_score': verify_result.get('best_score', 0)
            },
            'metadata': {
                'processing_time_ms': round(verify_result['processing_time'] * 1000, 2),
                'threshold': face_verifier.threshold,
                'margin': face_verifier.margin,
                'num_references': len(face_verifier.reference_faces),
                'image_hash_short': image_hash[:16]
            }
        })
        
        if mongo_logger.is_connected():
            try:
                mongo_logger.log_access(access_log_data)
            except Exception as e:
                logger.error(f"Error guardando access_log: {e}")
        
        # Preparar respuesta final
        response_data = {
            "decision": verify_result['decision'],
            "identity": identity_info,
            "candidates": candidates,
            "timing_ms": round(total_time * 1000, 2),
            "request_id": request_id,
            "metadata": {
                "service_name": os.getenv('SERVICE_NAME', 'FaceVerifier'),
                "processing_time_ms": round(verify_result['processing_time'] * 1000, 2),
                "num_references": len(face_verifier.reference_faces),
                "threshold": face_verifier.threshold,
                "margin": face_verifier.margin,
                "mongo_logged": mongo_logger.is_connected()
            }
        }
        
        logger.info(f"✅ Verify completado - Decision: {verify_result['decision']}, "
                   f"Best score: {verify_result.get('best_score', 0):.3f}, "
                   f"Time: {total_time*1000:.1f}ms")
        
        return jsonify(response_data), 200
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /verify: {e}")
        error_msg = str(e)
        return create_error_response(request_id, error_msg, start_time, access_log_data, 500)

def create_error_response(request_id, error_msg, start_time, access_log_data, status_code):
    """Helper para crear respuestas de error estandarizadas"""
    total_time = time.time() - start_time
    
    # Actualizar log de acceso con error
    access_log_data.update({
        'decision': 'error',
        'identity': None,
        'timing_ms': round(total_time * 1000, 2),
        'status_code': status_code,
        'errors': error_msg,
        'pp2_summary': None,
        'metadata': {
            'error_type': 'processing_error',
            'error_message': error_msg[:100]
        }
    })
    
    # Guardar log de acceso en MongoDB
    if mongo_logger.is_connected():
        try:
            mongo_logger.log_access(access_log_data)
        except Exception as e:
            logger.error(f"Error guardando access_log (error): {e}")
    
    # Crear respuesta de error
    error_response = {
        "error": error_msg,
        "request_id": request_id,
        "timing_ms": round(total_time * 1000, 2),
        "status_code": status_code,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "decision": "error"
    }
    
    return jsonify(error_response), status_code

# ==================== HEALTH & METRICS ENDPOINTS ====================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint para el servicio verify"""
    health_status = {
        'status': 'healthy',
        'service': 'pp2_face_verify',
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'version': '1.0.0',
        'components': {
            'mongo': 'connected' if mongo_logger.is_connected() else 'disconnected',
            'face_verifier': 'ready' if len(face_verifier.reference_faces) > 0 else 'no_references',
            'api': 'ready'
        },
        'metrics': {
            'reference_faces': len(face_verifier.reference_faces),
            'threshold': face_verifier.threshold,
            'margin': face_verifier.margin
        }
    }
    
    # Si no hay caras de referencia, marcar como degraded
    if len(face_verifier.reference_faces) == 0:
        health_status['status'] = 'degraded'
        health_status['warning'] = 'No hay caras de referencia cargadas'
    
    if not mongo_logger.is_connected():
        health_status['status'] = 'degraded'
        health_status['warning'] = 'MongoDB no conectado, logging degradado'
    
    return jsonify(health_status), 200

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Endpoint de métricas para el servicio verify"""
    try:
        # Obtener métricas básicas del verificador
        verifier_metrics = {
            'total_reference_faces': len(face_verifier.reference_faces),
            'threshold': face_verifier.threshold,
            'margin': face_verifier.margin,
            'reference_names': list(face_verifier.reference_faces.keys())
        }
        
        # Obtener métricas de MongoDB si está disponible
        mongo_metrics = {}
        if mongo_logger.is_connected():
            try:
                mongo_metrics = mongo_logger.get_metrics_summary(days=1)
            except:
                pass
        
        response = {
            'service': 'pp2_face_verify',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'verifier': verifier_metrics,
            'mongo_available': mongo_logger.is_connected(),
            'mongo_metrics': mongo_metrics[:5] if mongo_metrics else []
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error en endpoint /metrics: {e}")
        return jsonify({'error': str(e)}), 500

# ==================== INICIO DE LA APLICACIÓN ====================

def initialize_service():
    """Inicializar el servicio de verify"""
    logger.info("🚀 Iniciando servicio de verificación facial PP2")
    
    # Mostrar información de configuración
    logger.info(f"📊 Configuración:")
    logger.info(f"  • Threshold: {face_verifier.threshold}")
    logger.info(f"  • Margin: {face_verifier.margin}")
    logger.info(f"  • Caras de referencia: {len(face_verifier.reference_faces)}")
    logger.info(f"  • MongoDB: {'✅ Conectado' if mongo_logger.is_connected() else '❌ No conectado'}")
    
    if face_verifier.reference_faces:
        logger.info("📸 Caras de referencia cargadas:")
        for name, data in face_verifier.reference_faces.items():
            logger.info(f"  • {name}")
    
    logger.info("🔗 Endpoints disponibles:")
    logger.info("  POST /verify      - Verificación facial")
    logger.info("  GET  /health      - Health check")
    logger.info("  GET  /metrics     - Métricas del servicio")
    
    logger.info("✅ Servicio de verify listo para recibir peticiones")

if __name__ == "__main__":
    # Inicializar y mostrar info
    initialize_service()
    
    # Obtener puerto de variable de entorno
    port = int(os.getenv('PORT', 5000))
    host = os.getenv('HOST', '0.0.0.0')
    
    logger.info(f"🌐 Servidor escuchando en {host}:{port}")
    
    # Iniciar servidor Flask
    app.run(
        host=host,
        port=port,
        debug=(os.getenv('FLASK_DEBUG', 'false').lower() == 'true'),
        threaded=True
    )