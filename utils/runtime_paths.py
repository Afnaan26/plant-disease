"""Runtime path and Vercel proxy helpers."""
import os
import shutil
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


def get_data_file(filename):
    """
    Return a writable path for JSON stores.
    On Vercel (read-only bundle), seeds into /tmp/agribot_data from data/.
    """
    bundled = os.path.join(BASE_DIR, "data", filename)
    if not IS_VERCEL:
        return bundled

    tmp_dir = os.path.join(tempfile.gettempdir(), "agribot_data")
    os.makedirs(tmp_dir, exist_ok=True)
    target = os.path.join(tmp_dir, filename)
    if not os.path.exists(target) and os.path.exists(bundled):
        shutil.copy2(bundled, target)
    return target


def get_upload_dir():
    """Return a writable temporary upload directory."""
    if IS_VERCEL:
        path = os.path.join(tempfile.gettempdir(), "agribot_uploads")
    else:
        path = os.path.join(BASE_DIR, "static", "uploads")
    os.makedirs(path, exist_ok=True)
    return path


def get_ml_backend_url():
    """Return configured external ML backend base URL (or empty string)."""
    return os.getenv("ML_BACKEND_URL", "").strip().rstrip("/")


def get_ml_backend_headers():
    """Return auth header for internal Vercel -> ML backend proxy calls."""
    secret = os.getenv("ML_BACKEND_SECRET", "").strip()
    if secret:
        return {"X-Agribot-Backend-Key": secret}
    return {}
