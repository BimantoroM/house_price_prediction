FROM python:3.11-slim

WORKDIR /app

ENV GIT_PYTHON_REFRESH=quiet \
    MLFLOW_ALLOW_FILE_STORE=true

# Pasang patch skops_trusted_types agar aktif otomatis di setiap sesi Python dalam container
RUN cat <<'EOF' > /usr/local/lib/python3.11/site-packages/sitecustomize.py
import mlflow.sklearn

_orig_log = mlflow.sklearn.log_model
_orig_save = mlflow.sklearn.save_model

def _log_wrapper(*args, **kwargs):
    if not kwargs.get("skops_trusted_types"):
        kwargs["skops_trusted_types"] = ["numpy.dtype"]
    return _orig_log(*args, **kwargs)

def _save_wrapper(*args, **kwargs):
    if not kwargs.get("skops_trusted_types"):
        kwargs["skops_trusted_types"] = ["numpy.dtype"]
    return _orig_save(*args, **kwargs)

mlflow.sklearn.log_model = _log_wrapper
mlflow.sklearn.save_model = _save_wrapper
EOF

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-m", "src.models.trainer"]