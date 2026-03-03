from setuptools import setup, find_packages

setup(
    name="pyricm",
    version="0.1.0",
    description="RICM -  Reflection interference contrast microscopy analysis",
    packages=find_packages(include=["ricm","ricm.*","gui", "gui.*", "ui", "ui.*"]),
    py_modules=["run"],
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "opencv-python",
        "scipy",
        "scikit-image",
        "matplotlib",
        "pyqtgraph",
        "PyQt6",
        "qdarkstyle",
    ],
    entry_points={
        "console_scripts": [
            "ricm-gui=gui.app:main",
        ],
    },
)