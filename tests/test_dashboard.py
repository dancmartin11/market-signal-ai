"""
Run the whole dashboard headlessly and check that every tab renders without an error.

Needs the pipeline's results, so it is skipped on a fresh clone and runs once
python -m market_signal.evaluation has written results/summary/.
"""

# Import standard libraries
from pathlib import Path

# Import libraries for testing
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip('streamlit')
pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / 'results' / 'summary' / 'summary.csv').is_file(),
    reason = 'needs results/summary from python -m market_signal.evaluation',
    )


def test_dashboard_renders_its_overview():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO_ROOT / 'streamlit_app.py'), default_timeout = 300)
    app.run()
    assert not app.exception
    assert [metric.label for metric in app.metric][:2] == ['Best on investor posts', 'Best on news headlines']
