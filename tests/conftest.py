import os

# Settings are read when app.config is first imported, so the test key must be
# in the environment before any test module imports the app.
os.environ.setdefault("ALIGNMENT_API_KEY", "test-only-alignment-key")
