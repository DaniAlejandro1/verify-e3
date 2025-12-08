
from datetime import datetime, timezone
import logging
from typing import Dict, List
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
import os

logger = logging.getLogger(__name__)

class MongoLogger:
    def __init__(self):
        self.client = None
        self.db = None
        self.connected = False
        self.connect()
    
    def connect(self):
        """Conectar a MongoDB"""
        try:
            mongo_uri = os.getenv('MONGO_URI', 'mongodb://admin:admin123@mongodb:27017/ufro_analytics?authSource=admin')
            db_name = 'ufro_analytics'
            
            logger.info(f"Conectando a MongoDB...")
            
            self.client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000
            )
            
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client[db_name]
            self.connected = True
            
            # Crear índices básicos
            self._ensure_indexes()
            
            logger.info(f"✅ MongoDB conectado a {db_name}")
            
        except ConnectionFailure as e:
            logger.warning(f"MongoDB no disponible: {e}")
            self.connected = False
        except Exception as e:
            logger.warning(f"Error MongoDB: {e}")
            self.connected = False
    
    def _ensure_indexes(self):
        """Crear índices básicos para el servicio verify"""
        try:
            self.db.access_logs.create_index([("timestamp", -1)])
            self.db.service_logs.create_index([("timestamp", -1)])
            self.db.service_logs.create_index([("service_name", 1)])
            logger.debug("Índices MongoDB creados")
        except Exception as e:
            logger.error(f"Error creando índices: {e}")
    
    def is_connected(self):
        """Verificar si MongoDB está conectado"""
        return self.connected
    
    def log_access(self, data: Dict):
        """Loggear acceso"""
        if not self.connected:
            return False
        
        try:
            if 'timestamp' not in data:
                data['timestamp'] = datetime.now(timezone.utc)
            
            result = self.db.access_logs.insert_one(data)
            return True
        except Exception as e:
            logger.error(f"Error guardando access log: {e}")
            return False
    
    def log_service(self, data: Dict):
        """Loggear servicio"""
        if not self.connected:
            return False
        
        try:
            if 'timestamp' not in data:
                data['timestamp'] = datetime.now(timezone.utc)
            
            result = self.db.service_logs.insert_one(data)
            return True
        except Exception as e:
            logger.error(f"Error guardando service log: {e}")
            return False
    
    def get_metrics_summary(self, days: int = 1):
        """Obtener resumen de métricas"""
        if not self.connected:
            return []
        
        try:
            from datetime import timedelta
            
            cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)
            
            pipeline = [
                {
                    "$match": {
                        "timestamp": {"$gte": cutoff_date}
                    }
                },
                {
                    "$group": {
                        "_id": "$decision",
                        "total_requests": {"$sum": 1},
                        "avg_latency_ms": {"$avg": "$timing_ms"},
                        "success_rate": {
                            "$avg": {
                                "$cond": [
                                    {"$eq": ["$status_code", 200]},
                                    1,
                                    0
                                ]
                            }
                        }
                    }
                },
                {
                    "$sort": {"total_requests": -1}
                }
            ]
            
            results = list(self.db.access_logs.aggregate(pipeline))
            return results
            
        except Exception as e:
            logger.error(f"Error obteniendo métricas: {e}")
            return []

# Instancia global
mongo_logger = MongoLogger()