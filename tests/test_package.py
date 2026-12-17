"""
Check that the installed package is the one in src/.
"""

# Import standard libraries
from importlib.metadata import version

# Import the package under test
import market_signal


def test_version_matches_installed_metadata():
    # A mismatch means an old install is shadowing the editable one in src/
    assert market_signal.__version__ == version('market-signal')
