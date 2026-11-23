"""fusion-runtime-core: Fusion's real-time voice engine, with no torch and no bundled speech models.

Voice detection, turn taking, interruptions, echo cancellation and speaking early, built on numpy
and onnxruntime, for any app or agent to embed with its own speech-to-text, text-to-speech and
brain. The full `fusion-runtime` package (models, server, phone calls, CLI) is built on this one.
"""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

try:
    __version__ = _package_version("fusion-runtime-core")
except PackageNotFoundError:  # source checkout that was never pip-installed
    __version__ = "0.0.0+unknown"
