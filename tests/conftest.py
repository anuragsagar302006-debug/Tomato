import os
import tempfile
from pathlib import Path


os.environ["TOMATO_ENV"] = "test"
os.environ["TOMATO_ENABLE_EVAL_HOOKS"] = "true"
os.environ["OPENAI_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["DB_PATH"] = str(
    Path(tempfile.gettempdir()) / f"tomato-tests-{os.getpid()}.db"
)
