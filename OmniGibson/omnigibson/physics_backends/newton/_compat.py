"""Check private Newton APIs against the installed package before specializing them."""

import hashlib
from base64 import urlsafe_b64encode
from importlib import metadata
from pathlib import Path
from types import ModuleType


def matches_installation(package: ModuleType, *modules: ModuleType) -> bool:
    """Check only the files we depend on, using the wheel's own installation records."""
    try:
        dist = metadata.distribution(package.__name__)
        if dist.version != package.__version__:
            return False
        root = str(dist.locate_file(""))
        records = {str(entry): entry.hash for entry in dist.files or ()}
        for module in modules:
            if not module.__file__:
                return False
            path = Path(module.__file__)
            expected = records.get(path.relative_to(root).as_posix())
            if expected is None:
                return False
            digest = hashlib.new(expected.mode, path.read_bytes()).digest()
            if urlsafe_b64encode(digest).rstrip(b"=").decode() != expected.value:
                return False
    except (metadata.PackageNotFoundError, OSError, ValueError):
        return False
    return True
