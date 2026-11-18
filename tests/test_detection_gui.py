"""Keyboard regressions for the interactive fringe-center picker."""

import pytest
from PyQt6 import QtCore, QtTest, QtWidgets

from pyricm.ricm.detection.hough import _CenterSelectionDialog


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app
    app.processEvents()


@pytest.fixture
def dialog(qapp):
    widget = _CenterSelectionDialog()
    yield widget
    widget.deleteLater()
    qapp.processEvents()


def test_confirm_requires_a_selected_center(dialog):
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(True))
    QtTest.QTest.keyClick(dialog, QtCore.Qt.Key.Key_C)
    assert not accepted and not dialog.confirmed

    dialog.selected_point = (14.5, 27.0)
    QtTest.QTest.keyClick(dialog, QtCore.Qt.Key.Key_C)
    assert accepted == [True]
    assert dialog.confirmed
    assert dialog.selected_point == (14.5, 27.0)


def test_reset_clears_the_center_and_notifies_marker_cleanup(dialog):
    resets = []
    dialog.selection_reset.connect(lambda: resets.append(True))
    dialog.selected_point = (8.0, 11.0)
    QtTest.QTest.keyClick(dialog, QtCore.Qt.Key.Key_R)
    assert dialog.selected_point is None
    assert resets == [True]
    QtTest.QTest.keyClick(dialog, QtCore.Qt.Key.Key_C)
    assert not dialog.confirmed


def test_escape_cancels_selection(dialog):
    rejected = []
    dialog.rejected.connect(lambda: rejected.append(True))
    dialog.selected_point = (8.0, 11.0)
    QtTest.QTest.keyClick(dialog, QtCore.Qt.Key.Key_Escape)
    assert rejected == [True]
    assert not dialog.confirmed
