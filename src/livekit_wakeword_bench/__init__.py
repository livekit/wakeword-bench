"""Generate wake word datasets and benchmark any wake word model."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("livekit-wakeword-bench")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0"

from .bench import BenchConfigRun, BenchResult, benchmark, compare, evaluate, run_detector
from .config import BenchConfig, load_config, make_config
from .dataset import DEFAULT_DATASET
from .detectors import Detector, Prediction, SlidingWindowDetector, load_detector
from .generate import generate
from .loader import Sample, WakeWordData
from .preview import PreviewClip, preview

__all__ = [
    "__version__",
    "DEFAULT_DATASET",
    "BenchConfig",
    "BenchConfigRun",
    "BenchResult",
    "Detector",
    "Prediction",
    "PreviewClip",
    "Sample",
    "SlidingWindowDetector",
    "WakeWordData",
    "benchmark",
    "compare",
    "evaluate",
    "generate",
    "load_config",
    "load_detector",
    "make_config",
    "preview",
    "run_detector",
]
