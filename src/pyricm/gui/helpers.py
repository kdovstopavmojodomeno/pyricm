from __future__ import annotations

from typing import Callable, Generic, Iterable, Optional, Sequence, TypeVar, Union, cast

from PyQt6 import QtCore
from PyQt6.QtWidgets import QFormLayout, QHBoxLayout, QProgressDialog, QWidget

_T = TypeVar("_T")
_FormRow = Union[QWidget, tuple[QWidget, Union[QWidget, Sequence[QWidget]]]]


class _Worker(QtCore.QThread, Generic[_T]):
    """Run a callable in a background thread and keep its result or exception."""

    def __init__(self, func: Callable[..., _T], args: tuple, kwargs: dict,
                 parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self.result: Optional[_T] = None
        self.error: Optional[Exception] = None

    def run(self) -> None:
        try:
            self.result = self._func(*self._args, **self._kwargs)
        except Exception as exc:
            self.error = exc


def run_with_progress(parent: Optional[QWidget], message: str, func: Callable[..., _T],
                      /, *args: object, **kwargs: object) -> _T:
    """
    Run func(*args, **kwargs) in a QThread while showing a busy progress dialog.

    The GUI stays responsive (the dialog is window-modal, so the user cannot
    interact with the parent) and this call returns once the work is finished.
    The worker thread must not touch any widgets.

    Parameters
    ----------
    parent: QWidget
        Parent of the progress dialog.
    message: str
        Text shown in the progress dialog.
    func: callable
        Function executed in the worker thread.

    Returns
    -------
    Any
        Return value of func.

    Raises
    ------
    Exception
        Any exception raised by func is re-raised in the calling thread.
    """
    dialog = QProgressDialog(message, None, 0, 0, parent)  # range (0, 0) = busy indicator
    dialog.setWindowTitle("Please wait")
    dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
    dialog.setWindowFlag(QtCore.Qt.WindowType.WindowCloseButtonHint, False)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)

    worker = _Worker(func, args, kwargs)
    loop = QtCore.QEventLoop()
    worker.finished.connect(loop.quit)
    try:
        worker.start()
        dialog.show()
        loop.exec()
    finally:
        worker.wait()
        dialog.close()
        dialog.deleteLater()

    if worker.error is not None:
        raise worker.error
    return cast(_T, worker.result)


def fill_form(form: QFormLayout, rows: Iterable[_FormRow]) -> None:
    """
    Fill a QFormLayout so that labels and fields line up in two columns.

    Parameters
    ----------
    form: QFormLayout
        Layout to fill.
    rows: iterable
        Each item is either (label, field) or a single widget spanning both columns.
        A field can be a widget or a list of widgets placed next to each other.
    """
    form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for row in rows:
        if isinstance(row, QWidget):
            form.addRow(row)
            continue
        label, field = row
        if not isinstance(field, QWidget):
            box = QHBoxLayout()
            for widget in field:
                box.addWidget(widget)
            form.addRow(label, box)
        else:
            form.addRow(label, field)
