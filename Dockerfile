FROM python:3.11-slim

WORKDIR /app

# Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    wget \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements optimizados
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código de la aplicación
COPY . .

# Crear directorios necesarios
RUN mkdir -p /app/reference_faces /app/logs

# Exponer puerto
EXPOSE 5000

# Variables de entorno
ENV FLASK_APP=app.py
ENV FLASK_ENV=production
ENV MONGO_URI=mongodb://admin:admin123@mongodb:27017/ufro_analytics?authSource=admin
ENV FACE_THRESHOLD=0.75
ENV FACE_MARGIN=0.10

# Comando de inicio
CMD ["python", "scripts/embeddings.py", "python", "train.py", "python", "-m", "api.app"]
