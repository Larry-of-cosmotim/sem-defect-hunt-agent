"""A small-model agent: a few safe high-level tools, a systematic prompt and a loop that lets a model drive them."""
from .loop import run
from .tools import Toolbox

__all__ = ["Toolbox", "run"]
