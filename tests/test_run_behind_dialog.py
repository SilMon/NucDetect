"""Long database work off the GUI thread."""
import threading
import time

import pytest


@pytest.fixture
def qt():
    import tensorflow  # noqa: F401 -- has to be loaded before PyQt5
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_window_stays_alive_and_blocked_meanwhile(qt):
    from PyQt5.QtCore import QTimer
    from gui import Util
    ticks, seen = [], []

    def tick():
        ticks.append(time.perf_counter())
        window = qt.activeModalWidget()
        if window is not None:
            # Neither Escape nor the window manager may give the program back early
            window.reject()
            window.close()
            seen.append(window.isVisible())

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(20)
    worker = Util.run_behind_dialog(None, "...", lambda: time.sleep(1) or threading.get_ident())
    timer.stop()
    assert worker != threading.get_ident()
    assert len(ticks) > 10 and seen and all(seen)
    assert qt.activeModalWidget() is None


def test_an_error_reaches_the_caller(qt):
    from gui import Util
    with pytest.raises(OSError, match="disk"):
        Util.run_behind_dialog(None, "...", lambda: (_ for _ in ()).throw(OSError("disk")))
