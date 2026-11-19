"""Headless checks for GUI feedback, input guards and shutdown cleanup."""

import os
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtGui import QCloseEvent

from pyricm.gui import app as gui
from pyricm.gui.helpers import run_with_progress


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app
    app.processEvents()


@pytest.fixture
def window(qapp, monkeypatch):
    monkeypatch.setattr(gui.pg, "exit", lambda: pytest.fail("Closing a window forced a process exit"))
    widget = gui.MainWindow()
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_main_controls_have_tooltips_and_height_forms(window):
    pages = (window.ui, window.another_ui, window.align_ui, window.analysis_ui,
             window.heightProfile_window_ui, window.lens_ui, window.lens_height_window_ui)
    control_types = (QtWidgets.QLineEdit, QtWidgets.QPushButton, QtWidgets.QComboBox)
    for page in pages:
        for name, control in vars(page).items():
            if isinstance(control, control_types):
                assert control.toolTip(), f"Missing tooltip: {type(page).__name__}.{name}"
    assert isinstance(window.heightProfile_window_ui.groupBoxHReconstr.layout(), QtWidgets.QFormLayout)
    assert isinstance(window.lens_height_window_ui.groupBoxHeiRecon.layout(), QtWidgets.QFormLayout)


def test_center_picker_buttons_explain_confirmation_and_cancel(window):
    tooltips = {}

    def cancel_picker():
        buttons = window.findChildren(QtWidgets.QPushButton)
        for button in buttons:
            if button.text() in ("OK", "Cancel"):
                tooltips[button.text()] = button.toolTip()
        next(button for button in buttons if button.text() == "Cancel").click()

    QtCore.QTimer.singleShot(0, cancel_picker)
    result = window.pick_lens_center_docked("image530", np.zeros((20, 20), dtype=np.uint8))
    assert result is None
    assert tooltips["OK"]
    assert "image center" in tooltips["Cancel"]


@pytest.mark.parametrize("missing_pair", [1, 2])
def test_alignment_checks_missing_images_before_processing(window, monkeypatch, missing_pair):
    warnings = []
    window.image1 = np.zeros((20, 20), dtype=np.uint8)
    window.image2 = np.zeros((20, 20), dtype=np.uint8)
    window.double_triple_wavelength_mode = 1
    window.align_ui.groupBox6.setEnabled(True)
    window.align_ui.comboBox1.setCurrentIndex(2 if missing_pair == 1 else 0)
    window.align_ui.comboBox2.setCurrentIndex(1)
    window.align_ui.comboBox6.setCurrentIndex(2)
    window.align_ui.comboBox7.setCurrentIndex(0)
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args[2]))

    def unexpected_alignment(*args, **kwargs):
        pytest.fail("Alignment ran before all selected images were checked")

    monkeypatch.setattr(gui.ricm, "alignment", unexpected_alignment)
    window.run_alignment()
    assert len(warnings) == 1
    assert "3" in warnings[0] and "not loaded" in warnings[0]


def test_progress_keeps_event_loop_responsive_and_returns_worker_result(qapp):
    timer_ran = threading.Event()
    main_thread = threading.get_ident()
    QtCore.QTimer.singleShot(0, timer_ran.set)

    def compute():
        assert threading.get_ident() != main_thread
        assert timer_ran.wait(timeout=3), "GUI event loop did not process its timer"
        return 42

    assert run_with_progress(None, "Computing test result...", compute) == 42


def test_progress_reraises_worker_error_and_closes_dialog(window):
    def fail():
        raise ValueError("Invalid center parameters")

    with pytest.raises(ValueError, match="Invalid center parameters"):
        run_with_progress(window, "Refining center...", fail)
    assert all(not dialog.isVisible() for dialog in window.findChildren(QtWidgets.QProgressDialog))


def test_close_event_closes_figures_and_accepts_event(window):
    figure = gui.plt.figure()
    event = QCloseEvent()
    event.ignore()
    window.closeEvent(event)
    assert event.isAccepted()
    assert not gui.plt.fignum_exists(figure.number)


def test_close_event_accepts_absent_qt_event(window):
    figure = gui.plt.figure()
    window.closeEvent(None)
    assert not gui.plt.fignum_exists(figure.number)


def test_qt_event_loop_returns_after_closing_window_with_plots():
    script = textwrap.dedent("""
        import numpy as np
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QApplication
        from pyricm.gui.app import MainWindow

        app = QApplication([])
        window = MainWindow()
        window.show()
        image = np.arange(64).reshape(8, 8)
        window._image = {"image530": image, "image617": image}
        window.show_processed_images()
        window.dock_plots("profile", "Profile").plot([1, 2, 3])
        QTimer.singleShot(0, window.close)
        assert app.exec() == 0
        print("Qt event loop returned")
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    assert "Qt event loop returned" in result.stdout, result.stderr


def test_processed_images_can_be_displayed_again_in_existing_dock(window):
    window._image = {"image530": np.arange(100, dtype=float).reshape(10, 10)}
    window.show_processed_images()
    dock = window.plot_docks["processed_images"]
    container = dock.widget()
    window.show_processed_images()
    assert dock.widget() is container
    assert container.layout().count() == 1


@pytest.mark.parametrize("content", [None, QtWidgets.QWidget])
def test_plot_dock_replaces_missing_or_non_plot_content(window, content):
    dock = QtWidgets.QDockWidget("Existing plot", window)
    if content is not None:
        dock.setWidget(content())
    window.plot_docks["existing_plot"] = dock
    plot = window.dock_plots("existing_plot", "New title")
    assert isinstance(plot, gui.pg.PlotWidget)
    assert dock.widget() is plot


def test_height_reconstruction_reports_missing_wavelength(window, monkeypatch):
    warnings = []
    window.profiles_result = {"profile530": np.array([0.2, 0.3]),
                              "profile617": np.array([0.4, 0.5])}
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window.calculate_height_profile_2wavelengths()
    assert warnings == ["Set both image wavelengths before reconstructing height."]


@pytest.mark.parametrize("lens_mode", [False, True])
def test_parametric_plot_uses_saved_aperture_after_switching_radio_mode(window, monkeypatch, lens_mode):
    data = window.lens_height_window if lens_mode else window.heightProfile_window
    data.I_exp1 = np.array([0.2, 0.3])
    data.I_exp2 = np.array([0.4, 0.5])
    data.h_calc = np.array([0.0, 100e-9])
    data.Range = 1e-6
    data.w1, data.w2 = 530e-9, 617e-9
    data.n, data.INA, data.use_basic = 1.4, 0.4, False
    radio = (window.lens_height_window_ui.radioButton3 if lens_mode
             else window.heightProfile_window_ui.radioButton1)
    radio.setChecked(True)
    apertures = []

    def corrected_intensity(h, wavelength, *, n, phi, INA):
        apertures.append(INA)
        return 0.5

    monkeypatch.setattr(gui.ricm, "I_func_corrected", corrected_intensity)
    if lens_mode:
        window.show_lens_parametric_plot()
    else:
        window.show_intensity_intensity_plot()
    assert apertures and all(aperture == 0.4 for aperture in apertures)
