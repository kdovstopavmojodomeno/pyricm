import sys
import qdarkstyle
from PyQt6 import QtWidgets
from pyricm.gui.app import MainWindow

def main():
    app=QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api="pyqt6"))
    main_window=MainWindow()
    main_window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()