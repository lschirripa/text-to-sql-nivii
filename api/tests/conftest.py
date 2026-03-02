"""Shared test configuration and path setup.

Ensures the api/ directory is importable from tests so that
`import main`, `import prompts`, etc. resolve correctly
regardless of where pytest is invoked.
"""

import sys
from pathlib import Path

# Add the api/ directory to the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
