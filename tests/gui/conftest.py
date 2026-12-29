import os
import tempfile
from pathlib import Path

# GUI preferences (theme) go to a throw-away file, never the user's ~/.config/MRS-Sim/gui.json.
# Set before the tests import src.gui.app, whose AppState reads them.
os.environ['MRSSIM_PREFS'] = str(Path(tempfile.mkdtemp(prefix='mrssim-prefs-')) / 'gui.json')
