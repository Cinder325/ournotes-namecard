"""Local preview-first namecard studio; no implicit device actions."""
import os


def worker_env():
    """Do not redirect a different interpreter into Store Python's own package directory."""
    env = os.environ.copy()
    base = env.get('PYTHONUSERBASE', '').replace('\\', '/').lower()
    if '/pythonsoftwarefoundation.python.' in base and '/localcache/local-packages' in base:
        env.pop('PYTHONUSERBASE', None)
    return env
