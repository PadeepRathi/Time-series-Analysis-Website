"""Builds a tamper-evident, Fernet-encrypted (AES+HMAC) bytecode distribution in dist_protected/."""

from __future__ import annotations

import base64
import hashlib
import marshal
import os
import pickle
import py_compile
import shutil
import zlib

from cryptography.fernet import Fernet


ROOT = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(ROOT, "dist_protected")

MODULES = [
    "auth",
    "ts_io",
    "stage1_clean",
    "stage2_decompose",
    "stage3_models",
    "docx_report",
    "app",
]

STATIC_FILES = [
    "index.html",
    "stage1.html",
    "stage2.html",
    "stage3.html",
    "login.html",
    "common.css",
    "common.js",
    "logo.png",
]


def build_protected() -> None:
    if os.path.isdir(DIST_DIR):
        shutil.rmtree(DIST_DIR)
    os.makedirs(DIST_DIR, exist_ok=True)

    # 1. Compile all Python modules into stripped bytecode (optimize=2 removes docstrings & asserts)
    compiled_mods: dict[str, bytes] = {}
    for mod in MODULES:
        src_path = os.path.join(ROOT, f"{mod}.py")
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        code_obj = compile(src, f"<{mod}>", "exec", optimize=2)
        compiled_mods[mod] = marshal.dumps(code_obj)

    # 2. Pack static HTML/CSS/JS assets into memory dictionary
    assets: dict[str, bytes] = {}
    for rel in STATIC_FILES:
        asset_path = os.path.join(ROOT, "static", rel)
        with open(asset_path, "rb") as f:
            assets[rel] = f.read()

    raw_payload = zlib.compress(pickle.dumps({"modules": compiled_mods, "assets": assets}, protocol=pickle.HIGHEST_PROTOCOL), level=9)

    # 3. Encrypt payload with Fernet (AES-128-CBC + HMAC-SHA256 authenticated encryption)
    key = Fernet.generate_key()
    enc_blob = Fernet(key).encrypt(raw_payload)

    bundle_path = os.path.join(DIST_DIR, "bundle.enc")
    with open(bundle_path, "wb") as f:
        f.write(enc_blob)

    bundle_sha256 = hashlib.sha256(enc_blob).hexdigest()

    # 4. Generate compiled bootstrapper runner.pyc (no readable .py left in dist_protected)
    # Split key material slightly across chunks inside compiled bytecode
    k1 = base64.b64encode(key[:22]).decode("ascii")
    k2 = base64.b64encode(key[22:]).decode("ascii")

    runner_src = f'''"""Compiled bootstrapper for encrypted Time Series Studio bundle."""
import base64
import hashlib
import importlib.abc
import importlib.machinery
import marshal
import os
import pickle
import sys
import zlib
from cryptography.fernet import Fernet, InvalidToken

_HERE = os.path.dirname(os.path.abspath(__file__))
_BUNDLE = os.path.join(_HERE, "bundle.enc")
_EXPECTED_SHA256 = {bundle_sha256!r}

with open(_BUNDLE, "rb") as _f:
    _enc = _f.read()

if hashlib.sha256(_enc).hexdigest() != _EXPECTED_SHA256:
    raise RuntimeError("INTEGRITY CHECK FAILED: bundle.enc was modified or corrupted.")

_key = base64.b64decode({k1!r}) + base64.b64decode({k2!r})
try:
    _plain = Fernet(_key).decrypt(_enc)
except InvalidToken as _exc:
    raise RuntimeError("AUTHENTICATION FAILED: bundle.enc decryption rejected.") from _exc

_data = pickle.loads(zlib.decompress(_plain))
_MODS = _data["modules"]
_ASSETS = _data["assets"]


class _EncryptedLoader(importlib.abc.Loader):
    def __init__(self, code_bytes):
        self._code_bytes = code_bytes

    def exec_module(self, module):
        module.__dict__.setdefault("__file__", os.path.join(_HERE, f"{{module.__name__}}.pyc"))
        exec(marshal.loads(self._code_bytes), module.__dict__)


class _EncryptedFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in _MODS:
            return importlib.machinery.ModuleSpec(fullname, _EncryptedLoader(_MODS[fullname]))
        return None


sys.meta_path.insert(0, _EncryptedFinder())

import app as _app
_app.ASSET_OVERRIDES.update(_ASSETS)
if __name__ == "__main__":
    _app.main()
'''

    tmp_runner_py = os.path.join(DIST_DIR, "_runner_tmp.py")
    runner_pyc = os.path.join(DIST_DIR, "runner.pyc")
    with open(tmp_runner_py, "w", encoding="utf-8") as f:
        f.write(runner_src)
    py_compile.compile(tmp_runner_py, cfile=runner_pyc, optimize=2)
    os.remove(tmp_runner_py)

    bat_path = os.path.join(DIST_DIR, "launch_protected.bat")
    with open(bat_path, "w", encoding="utf-8") as f:
        f.write('@echo off\ncd /d "%~dp0"\n"..\\.venv\\Scripts\\python.exe" runner.pyc --port 8775\npause\n')

    print(f"Built protected distribution in {DIST_DIR}:")
    print(f"  - bundle.enc: {len(enc_blob):,} bytes (SHA-256: {bundle_sha256[:16]}...)")
    print(f"  - runner.pyc: {os.path.getsize(runner_pyc):,} bytes (compiled optimize=2)")
    print(f"  - launch_protected.bat")


if __name__ == "__main__":
    build_protected()
