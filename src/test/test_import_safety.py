"""Cold-process checks: collection must not need models, services or secrets."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[2]
GUARDS = """
import importlib.abc
import os
import socket
import ssl
import subprocess
import sys

def forbidden(*args, **kwargs):
    raise AssertionError('Import/collection attempted external work')

socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.create_connection = forbidden
socket.getaddrinfo = forbidden
subprocess.check_output = forbidden
https_context = ssl._create_default_https_context

class NoHeavyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'nltk', 'spacy', 'sklearn', 'profanity_check',
            'chromadb', 'semantic_router', 'sentence_transformers',
        }:
            raise AssertionError('Eager heavy import: ' + fullname)

sys.meta_path.insert(0, NoHeavyImports())
"""


@pytest.mark.parametrize("collect", [False, True], ids=["imports", "collection"])
def test_offline_imports_and_collection(tmp_path, collect):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "DISCORD_TOKEN", "DB_PATH"):
        env.pop(key, None)
    data_dir = tmp_path / "unused-data"
    env.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        PYTHON_DOTENV_DISABLED="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        DATA_DIR=str(data_dir),
        LANGSMITH_TRACING="false",
    )
    code = GUARDS + textwrap.dedent("""
        from backend import app
        from community_apps import discordHelper
        from services import nlpTools, queryLangchain
        from utlis import config
        import db_test
        import main

        assert ssl._create_default_https_context is https_context
        assert not os.path.exists(os.environ['DATA_DIR'])
    """)
    if collect:
        code += "\nimport pytest\nraise SystemExit(pytest.main(['--collect-only', '-q']))\n"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not data_dir.exists()
