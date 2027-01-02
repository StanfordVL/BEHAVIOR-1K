"""USD import, authoring and public stage handles."""

import os

# Inheritance is selected at import time, before the application sets the backend macros.
NATIVE_ASSETS = os.environ.get("OMNIGIBSON_NEWTON_NATIVE_ASSETS") == "1"
