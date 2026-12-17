# House Price Prediction - End-to-End MLOps

Proyek MLOps end-to-end untuk prediksi harga rumah berbasis pipeline modular Python, FastAPI, monitoring berbasis log, Docker Compose, dan unit test dengan pytest.

## Struktur Proyek
- config/config.yaml: Konfigurasi jalur data, artefak, dan parameter
- src/: Pipeline data, model, utilitas log, FastAPI (/health dan /predict), dan monitoring
- tests/: Unit test pipeline, monitoring, dan endpoint API
- Dockerfile & docker-compose.yml: Orkestrasi layanan api dan monitoring
- requirements.txt: Dependensi Python

## Menjalankan Layanan

docker compose up -d
docker compose ps

## Menjalankan Unit Test

docker run --rm -v D:\Dibimbing\house_price_prediction:/app -w /app -e PYTHONPATH=/app house-price-mlops pytest -v
