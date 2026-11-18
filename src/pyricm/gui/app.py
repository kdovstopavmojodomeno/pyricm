from __future__ import annotations

import sys
from types import TracebackType
from typing import Callable, Optional, TypedDict
import qdarkstyle 
import cv2
import matplotlib.pyplot as plt
import pyqtgraph as pg
from PyQt6 import QtWidgets, QtCore
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QMainWindow, QApplication, QDialog, QVBoxLayout, QWidget, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QDockWidget
from pyricm.ui.mainWindow import Ui_MainWindow
from pyricm.ui.mainWindow2 import Ui_Dialog
from pyricm.ui.mainWindow3 import Ui_MainWindow as Ui_AlignWindow
from pyricm.ui.mainWindow4 import Ui_MainWindow4
from pyricm.ui.mainWindow5 import Ui_MainWindow5
from pyricm.ui.mainWindow6 import Ui_MainWindow6
from pyricm.ui.mainWindow7 import Ui_MainWindow7
from pyricm import ricm
from pyricm.gui.helpers import run_with_progress, fill_form
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import numpy as np
from scipy.optimize import least_squares
import csv
import os


class _AlignmentParams(TypedDict):
    sift_nfeatures: int
    sift_nOctaveLayers: int
    sift_contrastThreshold: float
    sfit_edgeThreshold: int
    sift_sigma: float
    clahe_clip: float
    clahe_grid: tuple[int, int]
    matcher_crossCheck: bool
    match_sort: bool
    ransac_reprojThreshold: float
    ransac_confidence: float
    warp_flags: int


class _HoughParams(TypedDict):
    min_radius: int
    max_radius: int
    search_center_radius: int
    dp: float
    canny_high: int
    acc_thresh: int
    blur_ksize: int


class _ReconstructionWindow(QMainWindow):
    """Height page with typed results, populated only after reconstruction."""

    h_calc: np.ndarray
    x_px: np.ndarray
    h_analytical: Optional[np.ndarray]
    I_exp1: np.ndarray
    I_exp2: np.ndarray
    I_exp3: np.ndarray
    w1: float
    w2: float
    w3: float
    n: float
    INA: float
    Range: float
    use_basic: bool
    phase_shift: float
    initial_height_m: float
    ii_h_ref: np.ndarray
    ii_I1_theor: np.ndarray
    ii_I2_theor: np.ndarray
    ii_I1_exp: np.ndarray
    ii_I2_exp: np.ndarray
    ii_h_calc: np.ndarray


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.stack=QStackedWidget(self)
        self.setCentralWidget(self.stack)

        self.build_pages()
        self.connect_page_signals()
        self.show_page(self.page_main)
        self.plot_docks: dict[str, QDockWidget]={}
        self.ii_plot_window: Optional[pg.PlotWidget] = None
        self.lens_radii: np.ndarray = np.empty(0, dtype=np.float64)

        self.mode_lens=False
        self.image1_path: Optional[str]=None
        self.image2_path: Optional[str]=None
        self.image3_path: Optional[str]=None
        self.wavelength1: Optional[float]=None
        self.wavelength2: Optional[float]=None
        self.wavelength3: Optional[float]=None
        self.image1: Optional[np.ndarray]=None
        self.image2: Optional[np.ndarray]=None
        self.image3: Optional[np.ndarray]=None
        self.double_triple_wavelength_mode=0 #0=dual wavelength, 1=triple wavelength

        self.show_page(self.page_main)

    def resize_page(self,page:QWidget) -> None:
        """
        Resize main window to match size of given page sidget.
        Parameters
        ----------
        page: QWidget
            Page widget to resize to
        """
        size=page.size()
        if size.isValid():
            self.setFixedSize(size)
    def show_page(self,page:QWidget) -> None:
        """
        Display page in stacked widget and resize the window
        Parameters
        ----------
        page: QWidget
            Page widget to display
        """
        self.stack.setCurrentWidget(page)
        self.resize_page(page)
        self.setWindowTitle(page.windowTitle())


    def build_pages(self) -> None:
        """
        Build and register all GUI pages used by app.
        Pages created
        -------------
        - Step 1/5: Interferogram Type Selection
        - Step 2/5: Image and Wavelength Selection
        - Step 3/5: Image Alignment
        - Step 4/5: Intensity Profile
        - Step 5/5: Height Reconstruction
        - Step 4/5 Radial Intensity Profile (lens mode)
        - Step 5/5 Height Reconstruction (lens mode)
                """

        def tt(text, width=400):
            return f"<div style='max-width: {width}px; white-space: normal; '>{text}</div>"
        self.page_main=QMainWindow(self)
        self.ui=Ui_MainWindow()
        self.ui.setupUi(self.page_main)
        self.page_main.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.page_main.setWindowTitle("Step 1/5: Interferogram Type Selection")
        self.stack.addWidget(self.page_main)
        self.ui.pushButton1.setToolTip(tt("Select this if you want to calibrate the system or analyze a lens/spherical cap. This mode radially averages the intesity profiles and reconstructs height based on this radial profile. For accurate height reconstruction the interferogram should be centered and have good contrast. "))
        self.ui.pushButton2.setToolTip(tt("Select this if you want to analyze a general sample. Also works for radial profiles. The intensity profiles are smoothed, normalized and used to recontruct height. "))
    

        self.page_window2=QDialog(self)
        self.another_ui=Ui_Dialog()
        self.another_ui.setupUi(self.page_window2)
        self.page_window2.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.stack.addWidget(self.page_window2)
        self.page_window2.setWindowTitle("Step 2/5: Image and Wavelength Selection")
        self.another_window=self.page_window2

        self.page_align=QMainWindow(self)
        self.align_ui=Ui_AlignWindow()
        self.align_ui.setupUi(self.page_align)
        self.page_align.setWindowTitle("Step 3/5: Image Alignment")
        #ToolTips
        self.align_ui.label8.setToolTip(tt("Median blur kernel size in pixels. Typical range: 3-9 (must be an odd integer); Kernel size used for median filtering before SIFT fuature detection. Supresses nouse and small artifacts."))
        self.align_ui.label9.setToolTip(tt("CLAHE clip limit. Typical range 1.0-4.0; Controls contrast enhancement strength."))
        self.align_ui.label10.setToolTip(tt("CLAHE grid size. Typical range: 4-16; Size of grid for local contrast enhancement. Lagrer values can enhance larger features but amplify noise."))
        self.align_ui.label11.setToolTip(tt("Number of features. Typical range: 500-5000; Maximum number of SIFT keypoints to detect. higher values improve alignment but increase processing time."))
        self.align_ui.label12.setToolTip(tt("Number of octave layers. Typical range 3-6; Number of layers within each octave in SIFT. Higher values enable finer scale sampling, but increase processing time. "))
        self.align_ui.label13.setToolTip(tt("Contrast threshold. Typical range: 0.01-0.1; Filters out low contrast keypoints. Increaing this remmoves more weak features, resulting in fewer but reliable keypoints."))
        self.align_ui.label14.setToolTip(tt("Edge threshold. Typical range 5-20; Supression of keypoints along edges. Increasing this retains more edge like features at the cost of reduced stability."))
        self.align_ui.label15.setToolTip(tt("Sigma. Typical range: 1.2-2.0; Initial Gaussian blur before detection. Increasing this applies stronger smoothing."))
        self.align_ui.label16.setToolTip(tt("Cross-check; This requires feautre matching to be consistent between both images, improving match reliability. "))
        self.align_ui.label17.setToolTip(tt("Sort matches; This sorts feaature matches by distance, best matches are processed first."))
        self.align_ui.label18.setToolTip(tt("RANSAC reprojection threshold. Typical range: 1.0-10.0; Maximum allowed reprojection error for a match to be an inlier during RANSAC. By increasing we accept more incliers making estimation tolerant to noise but less precise."))
        self.align_ui.label19.setToolTip(tt("RANSAC confidence. Typical range: 0.9-0.999; Sets probability that estimated transformation is correct. Increasing makes RANSAC more robust at the cost of processing time."))
        self.align_ui.label20.setToolTip(tt("Warp flags; Interpolation method during warpin and alignment. Nearest - fast, no smoothing. Linear - balanced speed and quality, slight smoothing. Cubic - smoother results, preserves edges. Area - Good for downsaling, reduces aliasing. Lanczos4 - Highest quality, slowest."))
        #

        self.page_align.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.stack.addWidget(self.page_align)
        self.align_window=self.page_align

        self.page_analysis=QMainWindow(self)
        self.analysis_ui=Ui_MainWindow4()
        self.analysis_ui.setupUi(self.page_analysis)
        self.page_analysis.setWindowTitle("Step 4/5: Intensity Profile")
        self.page_analysis.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.stack.addWidget(self.page_analysis)
        self.analysis_window=self.page_analysis

        self.page_height_profile=_ReconstructionWindow(self)
        self.heightProfile_window_ui=Ui_MainWindow5()
        self.heightProfile_window_ui.setupUi(self.page_height_profile)
        self.page_height_profile.setWindowTitle("Step 5/5: Height Reconstruction")
        if hasattr(self.heightProfile_window_ui,"radioButton1"):
            self.heightProfile_window_ui.radioButton1.setChecked(True)

        #ToolTips
        self.heightProfile_window_ui.labelScale3.setToolTip(tt("Scale used in analysis; can be left in pixels or converted to meters (requires knowing the scale factor)."))
        self.heightProfile_window_ui.labelscale4.setToolTip(tt("Scale to convert from pixels to meters for lens analysis."))
        self.heightProfile_window_ui.label40.setToolTip(tt("Illumination numerical aperature. Depends on experimental setup."))
        self.heightProfile_window_ui.label35.setToolTip(tt("Initial height of your object."))
        self.heightProfile_window_ui.label36.setToolTip(tt("Height range of reconstruction; limited by light wavelenght combination and refractive index. The height up to which we want reconstruct height."))
        self.heightProfile_window_ui.labelParametric.setToolTip(tt("Plot range for the parametric plot."))
        self.heightProfile_window_ui.radioButton1.setToolTip(tt("Basic mode using the simple intensity height model."))
        self.heightProfile_window_ui.radioButton2.setToolTip(tt("Illumination numerical aperture mode using the INA corrected intensity height model."))
        # 
        self.layout_height_page()
            
        self.page_height_profile.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.stack.addWidget(self.page_height_profile)
        self.heightProfile_window=self.page_height_profile

        

        self.page_lens=QMainWindow(self)
        self.lens_ui=Ui_MainWindow6()
        self.lens_ui.setupUi(self.page_lens)
        self.page_lens.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.page_lens.setWindowTitle("Step 4/5: Radial Intensity Profile")
        self.stack.addWidget(self.page_lens)
        self.lens_window=self.page_lens
        #ToolTips
        self.lens_ui.label42.setToolTip(tt("Mininmal circle radius in pixels; Minimal radius of the circles we can detect."))
        self.lens_ui.label43.setToolTip(tt("Maximal circle radius in pixels; Maximal radius of the circles we can detect."))
        self.lens_ui.label49.setToolTip(tt("Mininmal circle radius in pixels; Minimal radius of the circles we can detect."))
        self.lens_ui.label50.setToolTip(tt("Maximal circle radius in pixels; Maximal radius of the circles we can detect."))
        self.lens_ui.label56.setToolTip(tt("Mininmal circle radius in pixels; Minimal radius of the circles we can detect."))
        self.lens_ui.label57.setToolTip(tt("Maximal circle radius in pixels; Maximal radius of the circles we can detect."))
        self.lens_ui.label44.setToolTip(tt("Center search radius in pixels; Circular acceptance region where centers of circles are searched around the approximate center which the user defines by clicking."))
        self.lens_ui.label51.setToolTip(tt("Center search radius in pixels; Circular acceptance region where centers of circles are searched around the approximate center which the user defines by clicking."))
        self.lens_ui.label58.setToolTip(tt("Center search radius in pixels; Circular acceptance region where centers of circles are searched around the approximate center which the user defines by clicking."))
        self.lens_ui.label45.setToolTip(tt("Accumulator resolution (dp): Typical range: 1-2; Inverse ratio of acuumulator resolution to image resolution. Accummulator size 1.0 same as image, higher values smaller with coarser detection but faster."))
        self.lens_ui.label52.setToolTip(tt("Accumulator resolution (dp): Typical range: 1-2; Inverse ratio of acuumulator resolution to image resolution. Accummulator size 1.0 same as image, higher values smaller with coarser detection but faster."))
        self.lens_ui.label59.setToolTip(tt("Accumulator resolution (dp): Typical range: 1-2; Inverse ratio of acuumulator resolution to image resolution. Accummulator size 1.0 same as image, higher values smaller with coarser detection but faster."))
        self.lens_ui.label46.setToolTip(tt("Edge threshold (param1): Typical range: 5-200; High threshold for Canny edge detection. Lower values detect weaker edges, increasing keeps only stronger edges."))
        self.lens_ui.label53.setToolTip(tt("Edge threshold (param1): Typical range: 5-200; High threshold for Canny edge detection. Lower values detect weaker edges, increasing keeps only stronger edges."))
        self.lens_ui.label60.setToolTip(tt("Edge threshold (param1): Typical range: 5-200; High threshold for Canny edge detection. Lower values detect weaker edges, increasing keeps only stronger edges."))
        self.lens_ui.label47.setToolTip(tt("Circle vote or accumulator threshold (param2): Typical range: 1-100; Minimum value for accumulator threshold, how many votes a potential center need to be accepted. Increasing suppresses false detections."))
        self.lens_ui.label54.setToolTip(tt("Circle vote or accumulator threshold (param2): Typical range: 1-100; Minimum value for accumulator threshold, how many votes a potential center need to be accepted. Increasing suppresses false detections."))
        self.lens_ui.label61.setToolTip(tt("Circle vote or accumulator threshold (param2): Typical range: 1-100; Minimum value for accumulator threshold, how many votes a potential center need to be accepted. Increasing suppresses false detections."))
        self.lens_ui.label48.setToolTip(tt("Gaussian blur kernel size; Typical range: 3-9 (must be odd). Controls amount of image smoothing. Larger values reduce noise but blur weak edges."))
        self.lens_ui.label55.setToolTip(tt("Gaussian blur kernel size; Typical range: 3-9 (must be odd). Controls amount of image smoothing. Larger values reduce noise but blur weak edges."))
        self.lens_ui.label62.setToolTip(tt("Gaussian blur kernel size; Typical range: 3-9 (must be odd). Controls amount of image smoothing. Larger values reduce noise but blur weak edges."))
        self.lens_ui.label66.setToolTip(tt("Maximal radius from center in pixels; Radius to which the lens profile is recontructed from the azimuthally averaged intenity profile."))
        self.lens_ui.labelScale4.setToolTip(tt("Scale used in analysis; can be left in pixels or converted to meters (requires knowing the scale factor)."))
        self.lens_ui.labelscale5.setToolTip(tt("Scale to convert from pixels to meters for lens analysis."))
        self.lens_ui.label64.setToolTip(tt("Window length for Savitzky-Golay filter; Typical range depends on data density (must be odd). Increasing this results in stronger smoothing but can oversmooth and distort the profile."))
        self.lens_ui.label65.setToolTip(tt("Polynomial order for Savitzky-Golay filter; Typical range: 2-5. Increasing this allows fitting more complex profiles but can lead to overfitting and less smoothing."))
        self.lens_ui.label41.setToolTip(tt("Pick the approximate center of the interferogram by left clicking and confirming with OK. A progress dialog is shown while the center is refined and the profiles are computed."))
        self.lens_ui.pushButton15.setToolTip(tt("Pick the approximate center of the interferogram by left clicking and confirming with OK. A progress dialog is shown while the center is refined and the profiles are computed."))
        #


        self.page_lens_height=_ReconstructionWindow(self)
        self.lens_height_window_ui=Ui_MainWindow7()
        self.lens_height_window_ui.setupUi(self.page_lens_height)
        self.page_lens_height.setWindowTitle("Step 5/5: Height Reconstruction")
        self.page_lens_height.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.stack.addWidget(self.page_lens_height)
        self.lens_height_window=self.page_lens_height
        #ToolTips
        self.lens_height_window_ui.labelScaleMW7.setToolTip(tt("Scale used in analysis; can be left in pixels or converted to meters (requires knowing the scale factor)."))
        self.lens_height_window_ui.labelscaleMW72.setToolTip(tt("Scale to convert from pixels to meters for lens analysis."))
        self.lens_height_window_ui.label71.setToolTip(tt("Illumination numerical aperature. Depends on experimental setup."))
        self.lens_height_window_ui.label66.setToolTip(tt("Initial height of your object."))
        self.lens_height_window_ui.label68.setToolTip(tt("Height range of reconstruction; limited by light wavelenght combination and refractive index. The height up to which we want reconstruct height."))
        self.lens_height_window_ui.labelParametricRange.setToolTip(tt("Plot range for the parametric plot."))
        self.lens_height_window_ui.radioButton3.setToolTip(tt("Basic mode using the simple intensity height model."))
        self.lens_height_window_ui.radioButton4.setToolTip(tt("Illumination numerical aperture mode using the INA corrected intensity height model."))
        # 
        self.layout_lens_height_page()
        self.add_widget_tooltips(tt)

        #Set window sizes
        self.page_main.setFixedSize(614,240)
        self.page_window2.setFixedSize(940,415)
        self.page_align.setFixedSize(870,787)
        self.page_analysis.setFixedSize(761,774)
        self.page_height_profile.setFixedSize(491,723)
        self.page_lens.setFixedSize(989,755)
        self.page_lens_height.setFixedSize(568,714)

    def layout_height_page(self) -> None:
        """
        Arrange the widgets of the general height reconstruction page in aligned label/field columns.
        """
        ui=self.heightProfile_window_ui
        fill_form(QtWidgets.QFormLayout(ui.groupBoxOpticalparams),[
            (ui.label38, ui.comboBox13),
            (ui.label39, ui.doubleSpinBox10),
        ])
        fill_form(QtWidgets.QFormLayout(ui.groupBoxHReconstr),[
            (ui.label37, [ui.radioButton1, ui.radioButton2]),
            (ui.label40, ui.doubleSpinBox11),
            (ui.label35, ui.doubleSpinBox8),
            (ui.label36, ui.doubleSpinBox9),
            (ui.labelScale3, ui.comboBoxscale),
            (ui.labelscale4, ui.doubleSpinBoxScale2),
            ui.pushButton15,
            ui.pushButtonExportH,
            ui.pushButtonIntIntPlot,
            ui.pushButtonExportIIPlot,
            (ui.labelParametric, [ui.doubleSpinBoxParametrixmin, ui.doubleSpinBoxParametrixmax]),
        ])
        outer=QVBoxLayout(ui.centralwidget)
        outer.addWidget(ui.groupBoxOpticalparams)
        outer.addWidget(ui.groupBoxHReconstr)
        outer.addStretch(1)

    def layout_lens_height_page(self) -> None:
        """
        Arrange the widgets of the lens height reconstruction page in aligned label/field columns.
        """
        ui=self.lens_height_window_ui
        fill_form(QtWidgets.QFormLayout(ui.groupBoxOptParam),[
            (ui.label67, ui.comboBox14),
            (ui.label69, ui.doubleSpinBox17),
        ])
        fill_form(QtWidgets.QFormLayout(ui.groupBoxHeiRecon),[
            (ui.label70, [ui.radioButton3, ui.radioButton4]),
            (ui.label71, ui.doubleSpinBox18),
            (ui.label66, ui.doubleSpinBox15),
            (ui.label68, ui.doubleSpinBox16),
            (ui.labelScaleMW7, ui.comboBoxMW7scale),
            (ui.labelscaleMW72, ui.doubleSpinBoxMW7scale),
            ui.radioButtonAnalyticalH,
            (ui.labelAnalyticalR, ui.doubleSpinBox19AnalyticalR),
            (ui.labelInitHeight, ui.doubleSpinBoxInitiHeight),
        ])
        actions=QtWidgets.QFormLayout()
        fill_form(actions,[
            ui.pushButton20,
            ui.pushButtonHeightExport,
            ui.pushButtonParametricplot,
            ui.pushButtonExportParamplot,
            (ui.labelParametricRange, [ui.labelFrom, ui.doubleSpinBoxParametricLower, ui.labelTo, ui.doubleSpinBoxParametriUpper]),
        ])
        outer=QVBoxLayout(ui.centralwidget)
        outer.addWidget(ui.groupBoxOptParam)
        outer.addWidget(ui.groupBoxHeiRecon)
        outer.addLayout(actions)
        outer.addStretch(1)

    def add_widget_tooltips(self, tt: Callable[[str], str]) -> None:
        """
        Add short tooltips to buttons, combo boxes and line edits that have none yet.

        Parameters
        ----------
        tt: callable
            Formats tooltip text (wraps it to a limited width).
        """
        scale_mode="Show profile axis in pixels or in meters (meters uses the scale factor next to it)."
        tips=[
            (self.ui,{
                "pushButton1":"Calibration lens or spherical cap: height is reconstructed from the radially averaged profile.",
                "pushButton2":"General sample: intensity profiles are taken along a line, smoothed and normalized.",
            }),
            (self.another_ui,{
                "lineEdit1":"Path of the first interferogram. Use 'Load image 1' to change it.",
                "lineEdit2":"Path of the second interferogram. Use 'Load image 2' to change it.",
                "lineEdit3":"Path of the third interferogram (triple wavelength mode only). Use 'Load image 3' to change it.",
                "lineEdit4":"Wavelength of the first image in nm.",
                "lineEdit5":"Wavelength of the second image in nm.",
                "lineEdit6":"Wavelength of the third image in nm (triple wavelength mode only).",
                "comboBox1":"Number of interferograms (wavelengths) used for the reconstruction.",
                "pushButton3":"Load the first interferogram (.tif / .tiff).",
                "pushButton4":"Load the second interferogram (.tif / .tiff).",
                "pushButton5":"Load the third interferogram (.tif / .tiff). Only in triple wavelength mode.",
                "pushButton6":"Continue to the next step. Enabled when all images and wavelengths are set.",
            }),
            (self.align_ui,{
                "comboBox1":"Image that is warped onto the reference image.",
                "comboBox2":"Reference image the other one is aligned to.",
                "comboBox3":"Require matches to be mutual best matches in both images.",
                "comboBox4":"Sort matches by descriptor distance (best first).",
                "comboBox5":"Interpolation method used when warping the image.",
                "comboBox6":"Image that is warped onto the reference image (second pair).",
                "comboBox7":"Reference image for the second pair.",
                "comboBox8":"Show the raw and processed images in separate windows after alignment.",
                "pushButton8":"Align the selected images with SIFT features and a RANSAC homography.",
                "pushButton9":"Go back to image and wavelength selection.",
                "pushButton10":"Continue to the profile analysis. Enabled after a successful alignment.",
                "pushButtonsave1":"Save the first final (aligned and processed) image.",
                "pushButtonsave2":"Save the second final (aligned and processed) image.",
                "pushButtonsave3":"Save the third final (aligned and processed) image.",
                "pushButtonskip":"Skip alignment for images that are already aligned.",
            }),
            (self.analysis_ui,{
                "pushButton11":"Click two points in the image to define the start and end of the profile line.",
                "pushButton12":"Show the selected profile line on the image.",
                "pushButton13":"Smooth the profile and normalize it branch-wise between its extrema.",
                "pushButton14":"Continue to height reconstruction.",
                "comboBox":scale_mode,
                "comboBox10":"Interpolated samples the line at N evenly spaced points; Discrete uses the pixels on the line.",
                "comboBox11":"Show the smoothed and normalized profiles in a plot window.",
                "comboBox12":"Show the raw profiles in a plot window.",
                "saveRaw":"Export the raw intensity profile.",
                "saveIntermediate":"Export the smoothed and normalized profile.",
                "saveFinal":"Export the final branch-wise normalized profile.",
            }),
            (self.heightProfile_window_ui,{
                "comboBox13":"Phase shift at the reflection: Pi or 0.",
                "comboBoxscale":scale_mode,
                "pushButton15":"Reconstruct the height profile by fitting the intensity model to the measured profiles.",
                "pushButtonExportH":"Export the reconstructed height profile.",
                "pushButtonIntIntPlot":"Plot measured against modeled intensities of the two wavelengths (parametric plot).",
                "pushButtonExportIIPlot":"Export the data of the parametric plot.",
            }),
            (self.lens_ui,{
                "pushButton15":"Pick the approximate fringe center of each image; the center is then refined and radial profiles are computed.",
                "pushButton16":"Plot the raw radial intensity profiles.",
                "pushButton17":"Plot the smoothed and normalized radial profiles.",
                "pushButton18":"Plot the branch-wise normalized radial profiles.",
                "pushButton19":"Continue to height reconstruction.",
                "pushButtonraw":"Export the raw radial profiles.",
                "pushButtonintermediate":"Export the smoothed and normalized radial profiles.",
                "pushButtonnormalized":"Export the branch-wise normalized radial profiles.",
                "comboBoxscalelens":scale_mode,
            }),
            (self.lens_height_window_ui,{
                "comboBox14":"Phase shift at the reflection: Pi or 0.",
                "comboBoxMW7scale":scale_mode,
                "pushButton20":"Reconstruct the lens height profile by fitting the intensity model to the radial profiles.",
                "pushButtonHeightExport":"Export the reconstructed height profile.",
                "pushButtonParametricplot":"Plot measured against modeled intensities of the two wavelengths (parametric plot).",
                "pushButtonExportParamplot":"Export the data of the parametric plot.",
            }),
        ]
        for ui,widgets in tips:
            for name,text in widgets.items():
                widget=getattr(ui,name,None)
                if widget is not None and not widget.toolTip():
                    widget.setToolTip(tt(text))

    def closeEvent(self, event: Optional[QCloseEvent]) -> None:
        """
        Close Matplotlib figures and PyQtGraph before exit to avoid RuntimeErrors from already destroyed Qt objects.
        """
        plt.close('all')
        if event is not None:
            event.accept()
        pg.exit()

    def dock_plots(self, key: str, title: str) -> pg.PlotWidget:
        """
        Create or reuse a floating docked plot window IDed by a key. 
        
        Parameters
        ----------
        key: str
            unique identifier for the dock
        title: str
            Window title displayed on dock

        Returns
        -------
        pg.PlotWidget
            The plot widget in the dock
        """
        dock=self.plot_docks.get(key)
        if dock is None:
            dock=QDockWidget(title, self)
            dock.setObjectName(key)
            plot=pg.PlotWidget()
            dock.setWidget(plot)
            dock.setFloating(True)
            dock.resize(700,450)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks[key]=dock
        else:
            existing_plot=dock.widget()
            if isinstance(existing_plot, pg.PlotWidget):
                plot=existing_plot
                plot.clear()
            else:
                plot=pg.PlotWidget()
                dock.setWidget(plot)
        dock.setWindowTitle(title)
        dock.show()

        legend=plot.plotItem.legend
        if legend is None:
            plot.addLegend()
        else:
            legend.clear()
        return plot



    def connect_page_signals(self) -> None:
        """
        Get or create floating dock containing a plot widget.

        Returns
        -------
        pg.PlotWidget
            The plot widget in the dock
        """
        #main page
        def open_general_sample() -> None:
            self.mode_lens = False
            self.open_another_window()

        self.ui.pushButton2.clicked.connect(open_general_sample)
        self.ui.pushButton1.clicked.connect(self.open_lens_window)
        #window2
        self.another_ui.comboBox1.currentIndexChanged.connect(self.check_wavelength_mode)
        self.another_ui.pushButton3.clicked.connect(self.load_image1)
        self.another_ui.pushButton4.clicked.connect(self.load_image2)
        self.another_ui.pushButton5.clicked.connect(self.load_image3)
        self.another_ui.lineEdit4.textChanged.connect(self.change_wavelength1)
        self.another_ui.lineEdit5.textChanged.connect(self.change_wavelength2)
        self.another_ui.lineEdit6.textChanged.connect(self.change_wavelength3)
        self.another_ui.lineEdit4.textChanged.connect(self.check_next_button_enabled)
        self.another_ui.lineEdit5.textChanged.connect(self.check_next_button_enabled)
        self.another_ui.lineEdit6.textChanged.connect(self.check_next_button_enabled)
        self.another_ui.pushButton6.clicked.connect(self.route_from_window2)
        #alignment
        self.align_ui.pushButton10.clicked.connect(self.open_analysis_window)
        self.align_ui.pushButton8.clicked.connect(self.run_alignment)
        self.align_ui.pushButton9.clicked.connect(lambda: self.show_page(self.page_window2))
        self.align_ui.pushButtonsave1.clicked.connect(lambda: self.save_final_image(1))
        self.align_ui.pushButtonsave2.clicked.connect(lambda: self.save_final_image(2))
        self.align_ui.pushButtonsave3.clicked.connect(lambda: self.save_final_image(3))
        #analysis
        self.analysis_ui.pushButton11.clicked.connect(self.choose_points_button)
        self.analysis_ui.pushButton12.clicked.connect(self.show_image_profile)
        try:
            self.analysis_ui.pushButton13.clicked.connect(self.generate_profile)
        except Exception:
            pass
        self.analysis_ui.pushButton14.clicked.connect(self.open_height_profile_window)
        try: 
            self.analysis_ui.comboBox10.currentTextChanged.connect(self.change_profile_mode)
        except Exception:
            pass
        self.analysis_ui.saveRaw.clicked.connect(self.save_raw_profile_data)
        self.analysis_ui.saveIntermediate.clicked.connect(self.save_intermediate_profile_data)
        self.analysis_ui.saveFinal.clicked.connect(self.save_final_profile_data)
        self.analysis_ui.comboBox.currentTextChanged.connect(self.change_analysis_scale_mode)
        self.analysis_ui.doubleSpinBoxScale1.valueChanged.connect(ricm.change_analysis_scale_value)
        #height profile (window 5)
        self.heightProfile_window_ui.pushButtonExportH.clicked.connect(self.save_height_data)
        self.heightProfile_window_ui.pushButtonExportIIPlot.clicked.connect(self.save_intensity_intensity_data)
        #lens
        self.lens_ui.pushButton15.clicked.connect(self.run_lens_analysis)
        self.lens_ui.pushButton16.clicked.connect(self.show_lens_raw_profiles)
        self.lens_ui.pushButton17.clicked.connect(self.show_lens_smooth_norm_profiles)
        self.lens_ui.pushButton18.clicked.connect(self.show_lens_branchwise_norm_profiles)
        self.lens_ui.pushButton19.clicked.connect(self.open_lens_height_window)
        self.lens_ui.pushButtonraw.clicked.connect(self.save_lens_raw_profiles)
        self.lens_ui.pushButtonintermediate.clicked.connect(self.save_lens_intermediate_profiles)
        self.lens_ui.pushButtonnormalized.clicked.connect(self.save_lens_branchwise_norm_profiles)
        self.lens_ui.comboBoxscalelens.currentTextChanged.connect(self.change_lens_scale_mode)
        self.lens_ui.doubleSpinBoxScale3.valueChanged.connect(self.change_lens_scale_value)

        #lens height
        self.lens_height_window_ui.pushButtonHeightExport.clicked.connect(self.save_lens_height_data)
        self.lens_height_window_ui.pushButtonParametricplot.clicked.connect(self.show_lens_parametric_plot)      
        self.lens_height_window_ui.pushButtonExportParamplot.clicked.connect(self.save_lens_parametric_plot)


    def open_another_window(self) -> None:
        """
        Prepare and show image/wavelength selection page.
        
        """
        self.check_wavelength_mode(self.another_ui.comboBox1.currentIndex())
        self.check_next_button_enabled()
        self.show_page(self.page_window2)

    def check_next_button_enabled(self) -> None:
        """
        Enable or disable the Next button based on inputs.

        """
        image1_exist=self.image1 is not None and self.image1.size>0
        image2_exist=self.image2 is not None and self.image2.size>0
        wavelength1_filled=bool(self.another_ui.lineEdit4.text().strip())
        wavelength2_filled=bool(self.another_ui.lineEdit5.text().strip())
        if self.double_triple_wavelength_mode==0:
            enabled=image1_exist and image2_exist and wavelength1_filled and wavelength2_filled
        else:
            has_image3=bool(self.image3_path)
            wavelength3_filled=bool(self.another_ui.lineEdit6.text().strip())
            enabled=image1_exist and image2_exist and has_image3 and wavelength1_filled and wavelength2_filled and wavelength3_filled
        self.another_ui.pushButton6.setEnabled(enabled)
                          
    def check_wavelength_mode(self, index:int) -> None:
        """
        Update UI for dual or triple wavelength mode.

        Patameters
        ----------
        index: int
            Combo box index (0=dual wavelength, 1=triple wavelength)
        """
        #index 0 = dual wavelength -> button 5 (upload image 3) disabled
        #index 1 = dual wavelength -> button 5 (upload image 3) enabled
        third_wavelength_enabled = (index == 1)
        self.another_ui.pushButton5.setEnabled(third_wavelength_enabled)
        #enable/disable lineedits for wavelength 3
        self.another_ui.lineEdit6.setEnabled(third_wavelength_enabled)
        self.double_triple_wavelength_mode = 1 if third_wavelength_enabled else 0
        if not third_wavelength_enabled:
            self.image3_path = None  # Clear image3 if not in use
            self.wavelength3 = None #clear wavelength3 if not in use
            self.another_ui.lineEdit3.setText("") #clear image3 lineedit
            self.another_ui.lineEdit6.setText("") #clear wavelength3 lineedit
        self.check_next_button_enabled()
    def change_wavelength1(self, text: str) -> None:
        """
        Update wavelength1 from user input.
        """
        self.wavelength1=ricm.wavelength_meters(text)
    def change_wavelength2(self, text: str) -> None:
        """
        Update wavelength2 from user input.
        """
        self.wavelength2=ricm.wavelength_meters(text)
    def change_wavelength3(self, text: str) -> None:
        """
        Update wavelength3 from user input, when triple mode is activated.
        """
        if not self.another_ui.pushButton6.isEnabled():
            self.wavelength3=None
            return
        self.wavelength3=ricm.wavelength_meters(text)



    def load_image1(self) -> None:
        """
        Load first interferogram image from file.
        """
        fname=QFileDialog.getOpenFileName(self, "Open image 1", "", ".tiff image (*.tif *.tiff)")
        if fname[0]:
            self.image1_path=fname[0]
            self.another_ui.lineEdit1.setText(fname[0])
            self.image1=cv2.imread(fname[0],cv2.IMREAD_UNCHANGED)
            self.check_next_button_enabled()
    def load_image2(self) -> None:
        """
        Load second interferogram image from file.
        """
        fname=QFileDialog.getOpenFileName(self, "Open image 2", "", ".tiff image (*.tif *.tiff)")
        if fname[0]:
            self.image2_path=fname[0]
            self.another_ui.lineEdit2.setText(fname[0])  
            self.image2=cv2.imread(fname[0],cv2.IMREAD_UNCHANGED)      
            self.check_next_button_enabled()
    def load_image3(self) -> None:
        """
        Load third interferogram image from file, when triple wavelength mode is activated.
        """
        fname=QFileDialog.getOpenFileName(self, "Open image 3", "", ".tiff image (*.tif *.tiff)")
        if fname[0]:
            self.image3_path=fname[0]
            self.another_ui.lineEdit3.setText(fname[0])
            self.image3=cv2.imread(fname[0],cv2.IMREAD_UNCHANGED)
            self.check_next_button_enabled()

    #open alignment window and run alignment of images
    def alignment_window(self) -> None:
        """
        Initialize and show the alignement page.
        """
        self.align_ui.comboBox1.setCurrentIndex(0) #image 1
        #in dual wavelength mode image 3 does not exist
        self.align_ui.comboBox2.setCurrentIndex(2 if self.double_triple_wavelength_mode==1 else 1)
        #second alignment image depends if dual or triple wavelength mode
        self.align_ui.comboBox6.setCurrentIndex(1) #image 2
        self.align_ui.comboBox7.setCurrentIndex(2) #image 3
        #enable second alignment 
        self.align_ui.groupBox6.setEnabled(self.double_triple_wavelength_mode==1)

        #open analysis window button disabled until alignment is run
        self.align_ui.pushButton10.setEnabled(False)
        #ssave buttons
        self.align_ui.pushButtonsave1.setEnabled(False)
        self.align_ui.pushButtonsave2.setEnabled(False)
        self.align_ui.pushButtonsave3.setEnabled(False)

        #third_check=getattr(self, "image3", None) is not None
        #self.align_ui.pushButtonsave3.setEnabled(third_check)

        self.show_page(self.page_align)

    def save_final_image(self, index:int) -> None:
        """
        Save an aligned resultant image to disk.
        
        Parameters
        ----------
        index: int
            Image index corresponding to final_image{index}
        """
        image=getattr(self, f"final_image{index}", None)
        array=np.asarray(image)
        def_name=f"final_image{index}.tif"
        filename,_=QFileDialog.getSaveFileName(
            self, f"Save final image {index}", def_name, "TIFF image (*.tif *.tiff);; PNG image (*.png);; JPEG image (*.jpg *.jpeg)")   
        array=np.asarray(image)
        if np.issubdtype(array.dtype,np.floating):
            array_normalized=array
            if array_normalized.min()<0 or array_normalized.max()>1:
                arraymin=float(array_normalized.min())
                arraymax=float(array_normalized.max())
                if arraymax - arraymin > 0:
                    array_normalized=(array_normalized - arraymin) / (arraymax - arraymin)
                else:
                    array_normalized=np.zeros_like(array_normalized)
            array_to_save=(array_normalized*65535).clip(0,65535).astype(np.uint16)
        else:
            array_to_save=array

        cv2.imwrite(filename, array_to_save)
    def run_alignment(self) -> None:
        """
        Run image alignment for two or three images and store processed outputs. 

        """
        params= self.read_params_alignment()

        pairs=[(self.align_ui.comboBox1.currentIndex(),self.align_ui.comboBox2.currentIndex())]
        if self.double_triple_wavelength_mode==1 and self.align_ui.groupBox6.isEnabled():
            pairs.append((self.align_ui.comboBox6.currentIndex(),self.align_ui.comboBox7.currentIndex()))
        for from_index,to_index in pairs:
            img_a,img_b,name_a,name_b=ricm.prepare_inputs(self.image1,self.image2,self.image3,from_index,to_index)
            missing=[name for img,name in ((img_a,name_a),(img_b,name_b)) if img is None]
            if missing:
                QMessageBox.warning(self,"Missing image",
                    f"Image {', '.join(missing)} is not loaded. Load it on the previous page or select another image for the alignment.")
                return

        img_from, img_to, name_from, name_to = ricm.prepare_inputs(self.image1,self.image2,self.image3,
            self.align_ui.comboBox1.currentIndex(),
            self.align_ui.comboBox2.currentIndex()
        )
        assert img_from is not None and img_to is not None  # checked for every pair above
       
        aligned_image,homography_matrix=ricm.alignment(
            img_from,
            img_to,
            sift_nfeatures=params['sift_nfeatures'],
            sift_nOctaveLayers=params['sift_nOctaveLayers'],
            sift_contrastThreshold=params['sift_contrastThreshold'],
            sfit_edgeThreshold=params['sfit_edgeThreshold'],
            sift_sigma=params['sift_sigma'],
            matcher_crossCheck=params['matcher_crossCheck'],
            match_sort=params['match_sort'],
            ransac_reprojThreshold=params['ransac_reprojThreshold'],
            ransac_confidence=params['ransac_confidence'],
            clahe_clip=params["clahe_clip"],
            clahe_grid=params["clahe_grid"],
            warp_flags=params['warp_flags']
        )
        height,width=img_to.shape[:2]

        def wavelength_info(name_str):
            widget_name={"1":"lineEdit4","2":"lineEdit5","3":"lineEdit6"}.get(name_str)
            if not widget_name:
                return ""
            widget_name_object=getattr(self.another_ui, widget_name,None)
            return widget_name_object.text().strip() if widget_name_object else ""
        show_images=(self.align_ui.comboBox8.currentText()== "True")
        if show_images:
            self.show_raw_alignment_images(
                img_from,img_to,aligned_image,wavelength_info(name_from),wavelength_info(name_to)
            )
            

        
        #process images and use homography matrix to warp the processed image
        processed_from=ricm.image_processing(img_from)
        processed_to=ricm.image_processing(img_to)       
        warped_from=cv2.warpPerspective(
            processed_from,
            homography_matrix,
            (width, height),
            flags=params['warp_flags']
        )
        #generate image names of form image(wavelength) eg image455
        self._image={} #dictionary storing images 
        self._image_wavelengths={}
        self._image[f"image{wavelength_info(name_from)}"]=warped_from
        self._image[f"image{wavelength_info(name_to)}"]=processed_to
        #store wavelength mapping
        self._image_wavelengths[f"image{wavelength_info(name_from)}"]=ricm.wavelength_from_name(name_from,self.wavelength1,self.wavelength2,self.wavelength3)
        self._image_wavelengths[f"image{wavelength_info(name_to)}"]=ricm.wavelength_from_name(name_to,self.wavelength1,self.wavelength2,self.wavelength3)

        #if triple wavelength mode enabled run second alignment
        if self.double_triple_wavelength_mode==1 and self.align_ui.groupBox6.isEnabled():        
            img_from_triple, img_to_triple, name_from_triple, name_to_triple = ricm.prepare_inputs(self.image1,self.image2,self.image3,
                self.align_ui.comboBox6.currentIndex(),
                self.align_ui.comboBox7.currentIndex()
            )
            assert img_from_triple is not None and img_to_triple is not None
            aligned_image_triple,homography_matrix_triple=ricm.alignment(
                img_from_triple,
                img_to_triple,
                sift_nfeatures=params['sift_nfeatures'],
                sift_nOctaveLayers=params['sift_nOctaveLayers'],
                sift_contrastThreshold=params['sift_contrastThreshold'],
                sfit_edgeThreshold=params['sfit_edgeThreshold'],
                sift_sigma=params['sift_sigma'],
                matcher_crossCheck=params['matcher_crossCheck'],
                match_sort=params['match_sort'],
                ransac_reprojThreshold=params['ransac_reprojThreshold'],
                ransac_confidence=params['ransac_confidence'],
                clahe_clip=params["clahe_clip"],
                clahe_grid=params["clahe_grid"],
                warp_flags=params['warp_flags']
            )
            height2,width2=img_to_triple.shape[:2]

            if show_images:
                self.show_raw_alignment_images(
                    img_from_triple,img_to_triple,aligned_image_triple,
                    wavelength_info(name_from_triple),wavelength_info(name_to_triple),suffix="_triple")
                

            #process images and use homography matrix to warp the processed image
            processed_from_triple=ricm.image_processing(img_from_triple)
            processed_to_triple=ricm.image_processing(img_to_triple)
            warped_from_triple=cv2.warpPerspective(
                processed_from_triple,
                homography_matrix_triple,
                (width2, height2),
                flags=params['warp_flags']
            )
            #store images in dictionary
            self._image[f"image{wavelength_info(name_from_triple)}"]=warped_from_triple
            self._image[f"image{wavelength_info(name_to_triple)}"]=processed_to_triple
            self._image_wavelengths[f"image{wavelength_info(name_from_triple)}"]=ricm.wavelength_from_name(name_from_triple,self.wavelength1,self.wavelength2,self.wavelength3)
            self._image_wavelengths[f"image{wavelength_info(name_to_triple)}"]=ricm.wavelength_from_name(name_to_triple,self.wavelength1,self.wavelength2,self.wavelength3)
            #print(self._image.keys())

        image_list=list(self._image.values())
        if len(image_list)>=1:
            self.final_image1=image_list[0]
        if len(image_list)>=2:
            self.final_image2=image_list[1]
        if len(image_list)>=3:
            self.final_image3=image_list[2]
        self.align_ui.pushButtonsave1.setEnabled(True)
        self.align_ui.pushButtonsave2.setEnabled(len(image_list)>=2)
        self.align_ui.pushButtonsave3.setEnabled(len(image_list)>=3)


        self.align_ui.pushButton10.setEnabled(True) #enable analysis window button 

        if show_images:
            self.show_processed_images()

    def show_raw_alignment_images(self, img_from: np.ndarray, img_to: np.ndarray,
                                  aligned_image: np.ndarray, wavelength_from: str,
                                  wavelength_to: str, suffix: str = "") -> None:
        """
        Display raw alignement outputs and ouput in floating docked window.

        Parameters
        ----------
        img_from: array-like
            Source image used to align
        img_to: array-like
            Target image used to align to
        aligned_image: array-like
            Alignned image
        wavelength_from: str
            Source image wavelength
        wavelength_to: str
            Target image wavelength
        suffix: str, optional
            Suffix for dock key and title, by default "" (used for triple wavelength mode to distinguish second alignment)
        """
        dock_key=f"alignment_images{suffix}"
        dock=self.plot_docks.get(dock_key)

        if dock is None:
            dock=QDockWidget(f"Raw Alignment Images{suffix}", self)
            dock.setObjectName(dock_key)
            widget=QWidget()
            dock.setWidget(widget)
            dock.setFloating(True)
            dock.resize(1200,400)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks[dock_key]=dock
        else:
            existing_widget=dock.widget()
            if existing_widget is None:
                widget=QWidget()
                dock.setWidget(widget)
            else:
                widget=existing_widget

        #Clear existing layout
        if widget.layout() is not None:
            QWidget().setLayout(widget.layout())
        layout=QHBoxLayout(widget)

        images=[(img_from,f"Image {wavelength_from}"),(img_to,f"Image {wavelength_to}"),(aligned_image,"Aligned Image")]

        for img,title in images:
            column=QVBoxLayout()
            column.addWidget(QLabel(title))
            view=pg.ImageView()
            arr=np.asarray(img).T
            view.setImage(arr, autoLevels=True,autoRange=True)
            view.view.setAspectLocked(True)
            column.addWidget(view)
            layout.addLayout(column)
        widget.setLayout(layout)
        dock.show()

    def show_processed_images(self) -> None:
        """
        Display processed/warped images stores in a floating docked window.
        """
        images=getattr(self, '_image', {})
        dock=self.plot_docks.get("processed_images")
        if dock is None:
            dock=QDockWidget("Processed images", self)
            dock.setObjectName("processed_images")
            self.processed_window=QWidget()
            dock.setWidget(self.processed_window)
            dock.setFloating(True)
            dock.resize(400*len(images),600)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks["processed_images"]=dock
        else:
            existing_window=dock.widget()
            if existing_window is None:
                self.processed_window=QWidget()
                dock.setWidget(self.processed_window)
            else:
                self.processed_window=existing_window
        """    
        self.processed_window=QWidget()
        self.processed_window.setWindowTitle("Processed images")
        
        layout=QHBoxLayout()
        """
        existing_layout=self.processed_window.layout()
        if existing_layout is not None:
            QWidget().setLayout(existing_layout)
        layout=QHBoxLayout(self.processed_window)

        """
        self.processed_views=[]
        for key,images in images.items():
            column=QVBoxLayout()
            column.addWidget(QLabel(key))
            view=pg.ImageView()
            arr=np.asarray(images)
            arr=arr.T
            view.setImage(arr, autoLevels=True,autoRange=True)
            view.view.setAspectLocked(True)
            column.addWidget(view)
            layout.addLayout(column)
            self.processed_views.append(view)
        self.processed_window.setLayout(layout)
        self.processed_window.resize(400*len(images),600)
        self.processed_window.show()
        """
        self.processed_views=[]
        for key,images in images.items():
            column=QVBoxLayout()
            column.addWidget(QLabel(key))
            view=pg.ImageView()
            arr=np.asarray(images).T
            view.setImage(arr, autoLevels=True,autoRange=True)
            view.view.setAspectLocked(True)
            column.addWidget(view)
            layout.addLayout(column)
            self.processed_views.append(view)
        self.processed_window.setLayout(layout)
        dock.show()
    def read_params_alignment(self) -> _AlignmentParams:
        """
        Read alignment and preprocessing parameters from the alignment UI.

        Returns
        -------
        dict
            Dictionary of parameters passed for alignment
        """
        #preprocessing
        blur_kernel=int(round(self.align_ui.doubleSpinBox1.value()))
        if blur_kernel%2==0:
            blur_kernel+=1
        clahe_clip=float(self.align_ui.doubleSpinBox2.value())
        clahe_grid=(int(round(self.align_ui.doubleSpinBox3.value())),int(round(self.align_ui.doubleSpinBox3.value())))
    
        #sift
        sift_nfeatures=int(self.align_ui.spinBox1.value())
        sift_nOctaveLayers=int(self.align_ui.spinBox2.value())
        sift_contrastThreshold=float(self.align_ui.doubleSpinBox4.value())
        sift_edgeThreshold=int(self.align_ui.spinBox3.value())
        sift_sigma=float(self.align_ui.doubleSpinBox5.value())

        #matching
        matcher_crossCheck= (self.align_ui.comboBox3.currentText() == "True")
        match_sort= (self.align_ui.comboBox4.currentText() == "True")

        #RANCSAC/Warp
        ransac_reprojThreshold=float(self.align_ui.doubleSpinBox6.value())
        ransac_confidence=float(self.align_ui.doubleSpinBox7.value())
        warp_flags=ricm.warp_from_text(self.align_ui.comboBox5.currentText())

        params: _AlignmentParams={
            "sift_nfeatures":sift_nfeatures,
            "sift_nOctaveLayers":sift_nOctaveLayers,    
            "sift_contrastThreshold":sift_contrastThreshold,
            "sfit_edgeThreshold":sift_edgeThreshold,
            "sift_sigma":sift_sigma,
            "clahe_clip":clahe_clip,
            "clahe_grid":clahe_grid,
            "matcher_crossCheck":matcher_crossCheck,
            "match_sort":match_sort,
            "ransac_reprojThreshold":ransac_reprojThreshold,
            "ransac_confidence":ransac_confidence,
            "warp_flags":warp_flags
        }
        return params
        
        
    def open_analysis_window(self) -> None:
        """
        Initialize and show intensity profile analysis page.

        """
        #CHOOSE POINTS button enabled and SHOW button disabled until points picked
        self.analysis_ui.pushButton11.setEnabled(True)
        self.analysis_ui.pushButton12.setEnabled(False)
        self.analysis_ui.pushButton14.setEnabled(False) 

        self.analysis_ui.saveRaw.setEnabled(False)
        self.analysis_ui.saveIntermediate.setEnabled(False)
        self.analysis_ui.saveFinal.setEnabled(False)

        self.analysis_scale_mode="pixels"
        #self.analysis_scale_mode=self.analysis_ui.doubleSpinBoxScale1.value()*1e-6 #um to m
        self.analysis_scale_m_per_px=self.analysis_ui.doubleSpinBoxScale1.value()*1e-6 #um to m
        self.analysis_ui.doubleSpinBoxScale1.setEnabled(False)
    
        self.show_page(self.page_analysis)

    def change_profile_mode(self, text: str) -> None:
        """
        Toggle interpolation controls based on profile mode.
        
        """
        self.analysis_ui.spinBox4.setEnabled((text or"").strip().lower() == "interpolated")

    def change_analysis_scale_mode(self, text:str) -> None:
        """
        Switch analysis scale between pixels or meters.

        Parameters
        ----------
        text: str
            Scale mode selected by user ("pixels" or "meters")
        """
        if text.lower()== "pixels":
            self.analysis_scale_mode="pixels"
            self.analysis_ui.doubleSpinBoxScale1.setEnabled(False)
        else:
            self.analysis_scale_mode="meters"
            self.analysis_ui.doubleSpinBoxScale1.setEnabled(True)


    def save_raw_profile_data(self) -> None:
        """
        Save raw intensity profile to a txt or csv file.
        """
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save raw profile data",
            "raw_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename + (".csv" if "CSV" in selected else ".txt")

        #scaling
        scale_mode=getattr(self,"analysis_scale_mode","pixels")
        scale_m_per_px=getattr(self,"analysis_scale_m_per_px",1.0)
        distance_header="Distance (m)" if scale_mode =="meters" else "Distance (px)"

        with open(filename,"w",newline="") as f:
            writer=csv.writer(f, delimiter=delim)
            header=[distance_header] + self.profile_labels
            writer.writerow(header)

            for i,x in enumerate(self.profile_x_px):
                x_out=float(x)*scale_m_per_px if scale_mode=="meters" else x
                row=[x_out]+["" if p is None else p[i] for p in self.profile_raw]
                writer.writerow(row)

    def save_intermediate_profile_data(self) -> None:
        """
        Save intermediate (smoothed/normalized) profiles to a txt or csv file.
        """
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save intermediate profile data",
            "intermediate_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename + (".csv" if "CSV" in selected else ".txt")

        scale_mode=getattr(self,"analysis_scale_mode","pixels")
        scale_m_per_px=getattr(self,"analysis_scale_m_per_px",1.0)
        distance_header="Distance (m)" if scale_mode =="meters" else "Distance (px)"

        with open(filename,"w",newline="") as f:
            writer=csv.writer(f, delimiter=delim)
            header=[distance_header] + self.profile_labels
            writer.writerow(header)

            for i,x in enumerate(self.profile_x_px):
                x_out=float(x)*scale_m_per_px if scale_mode=="meters" else x
                row=[x_out]+["" if p is None else p[i] for p in self.profile_smoothed_normalized]
                writer.writerow(row)
     
    def save_final_profile_data(self) -> None:
        """
        Save final processed profiles to a txt or csv file.
        """
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save final profile data",
            "final_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename + (".csv" if "CSV" in selected else ".txt")

        scale_mode=getattr(self,"analysis_scale_mode","pixels")
        scale_m_per_px=getattr(self,"analysis_scale_m_per_px",1.0)
        distance_header="Distance (m)" if scale_mode =="meters" else "Distance (px)"

        with open(filename,"w",newline="") as f:
            writer=csv.writer(f, delimiter=delim)
            header=[distance_header] + self.profile_labels
            writer.writerow(header)

            for i,x in enumerate(self.profile_x_px):
                x_out=float(x)*scale_m_per_px if scale_mode=="meters" else x
                row=[x_out]+["" if p is None else p[i] for p in self.profile_final]
                writer.writerow(row)


    

    #generate profiles from images after picking p1 and p2     
    def generate_profile(self) -> None:
        """
        Generate intensity profiles between two selected points and plot results.
        two points are used to sample a 1D intensity from aligned images. Sampling be done 
        with different modes. Raw profiles are smoothed and normalized.
        """
        p1=self.profile_point1
        p2=self.profile_point2
        image_keys=list(self._image.keys())
        images=[self._image[i] for i in image_keys]
        labels=[i.replace("image","") + " nm" for i in image_keys]

        #function option (mode, number of smaples, window length, polyorder, show profiles)
        mode=self.analysis_ui.comboBox10.currentText().lower()
        n_samples=int(self.analysis_ui.spinBox4.value()) if self.analysis_ui.spinBox4.isEnabled() else 100
        win_legnth=int(self.analysis_ui.spinBox5.value())
        polyorder=int(self.analysis_ui.spinBox6.value())
        show_intermediate_profiles=(self.analysis_ui.comboBox11.currentText().lower() == "true")
        show_raw_profile=(self.analysis_ui.comboBox12.currentText().lower() == "true")

        #call profile_with_line function from pyricm.ricm.py
        if len(images)==2:
            profiles,x_px=ricm.profile_with_line(
                images[0], images[1],None,
                point1=p1, point2=p2,
                normalize=False, show=False,
                labels=(labels[0], labels[1],""),
                mode=mode,n_samples=n_samples
            )
        else:
            profiles,x_px=ricm.profile_with_line(
                images[0], images[1], images[2],
                point1=p1, point2=p2,
                normalize=False, show=False,
                labels=(labels[0], labels[1], labels[2]),
                mode=mode,n_samples=n_samples
            )
        raw_profiles=[]
        for i in range (1,len(images)+1):
            raw_profiles.append(profiles.get(f"p{i}"))
        smoothed: list[Optional[np.ndarray]]=[]
        for p in raw_profiles:
            if p is None:
                smoothed.append(None)
                continue
            #window length is odd and <= len(p)
            wl=win_legnth
            if wl>=len(p):
                wl=len(p)-1 if (len(p)-1)%2==1 else len(p)-2
            if wl<3:
                wl=3
            if wl%2==0:
                wl+=1
            try:
                s=savgol_filter(p, window_length=wl, polyorder=polyorder,mode="interp")
            except Exception:
                s =p.copy()
            try:
                s=gaussian_filter1d(s, sigma=2)
            except Exception:
                pass
            smoothed.append(s)
        #normalize profiles
        norm_smoothed: list[Optional[np.ndarray]]=[]
        for s in smoothed:
            if s is None:
                norm_smoothed.append(None)
                continue
            s=np.asarray(s,dtype=np.float64)
            smin,smax=np.min(s), np.max(s)
            #if smax-smin<0:
            #    norm_smoothed.append(np.zeros_like(s))
           # else:
            norm_smoothed.append((s - smin) / (smax - smin + 1e-12))
        
        #branchwise normalization
        final_profiles=[]
        peak_list=[]
        valley_list=[]
        for s in norm_smoothed:
            if s is None:
                raise ValueError("An intensity profile is missing; select the profile points again.")
            final,peaks,valley=ricm.process_signal_auto(s)
            final_profiles.append(final)
            peak_list.append(peaks)
            valley_list.append(valley)
        #save resulting profiles to dictionary
        self.profiles_result={}

        for key,raw, smooth, normalized_smooth, final_profile, peaks, valleys in zip(
            image_keys, raw_profiles, smoothed, norm_smoothed, final_profiles, peak_list, valley_list):

            wavelength=key.replace("image","")#455,530,617
            #save final profile and peaks/valleys in dictionary and as attrib
            self.profiles_result[f"profile{wavelength}"]=final_profile
            self.profiles_result[f"peaks{wavelength}"]=peaks   
            self.profiles_result[f"valleys{wavelength}"]=valleys
            setattr(self,f"profile{wavelength}_smooth_norm", final_profile)
            setattr(self,f"peaks{wavelength}", peaks)
            setattr(self,f"valleys{wavelength}", valleys)

        #enable openwindow5 button when profiles exist
        self.analysis_ui.pushButton14.setEnabled(True)

        #plot profiles based on options
        """swaps for pyqtgraph"""      
        self.profile_x_px=x_px
        scale_mode=getattr(self,"analysis_scale_mode","pixels")
        scale_m_per_px=getattr(self,"analysis_scale_m_per_px",1.0)
        if scale_mode == "meters":
            x=np.asarray(x_px,dtype=np.float64)*scale_m_per_px
            x_units="m"
        else:
            x=x_px
            x_units="pixels"
        """
        title="Intensity profiles"
        plot=self.dock_plots("profiles", title)
        plot.setLabel("bottom", "Distance along profile", units=x_units)
        plot.setLabel("left", "Intensity", units="normalized")
        plot.showGrid(x=True, y=True)

        if show_raw_profile:
            for p,label in zip(raw_profiles, labels):
                plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} raw")
            if show_intermediate_profiles:
                for p,label in zip(norm_smoothed, labels):
                    plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} smoothed and normalized")
            for p,label in zip(final_profiles, labels):
                plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} final")

            self.profile_plot_window=plot

        
        """
        """old code, the one abot this older
        self.profile_plot_window=pg.plot(title="Intensity profiles")
        self.profile_plot_window.setLabel("bottom", "Distance along profile", units=x_units)
        self.profile_plot_window.setLabel("left", "Intensity", units="normalized")
        self.profile_plot_window.addLegend()
    
        if show_raw_profile:
            for p,label in zip(raw_profiles, labels):
                #plt.plot(x,p,label=f"{label} raw")
                self.profile_plot_window.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} raw")
        if show_intermediate_profiles:
            for p,label in zip(norm_smoothed, labels):
                #plt.plot(x,p,label=f"{label} smoothed+normalized")
                self.profile_plot_window.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} smoothed and normalized")
        for p,label in zip(final_profiles, labels):
            #plt.plot(x,p,label=f"{label} final")
            self.profile_plot_window.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} final")
        #plt.xlabel("Distance along profile (pixels)")
        ##plt.ylabel("Intensity (a.u.)")
        #plt.legend()
        #plt.grid(True)
        #plt.tight_layout()
        #plt.show()
        self.profile_plot_window.showGrid(x=True, y=True)
        """
        plot =self.dock_plots("profiles", "Intensity profiles")
        plot.setLabel("bottom", "Distance along profile", units=x_units)
        plot.setLabel("left", "Intensity", units="normalized")
        plot.showGrid(x=True, y=True)
        if show_raw_profile:
            for p,label in zip(raw_profiles,labels):
                plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} raw")
        if show_intermediate_profiles:
            for p,label in zip(norm_smoothed,labels):
                plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} smoothed and normalized")
        for p,label in zip(final_profiles,labels):
            plot.plot(x,p,pen=pg.mkPen(width=1), name=f"{label} final")
        self.profile_plot_window=plot
        plot.showGrid(x=True, y=True)
        

        #store profile and x px
        self.profile_raw=raw_profiles
        self.profile_smoothed=smoothed
        self.profile_smoothed_normalized=norm_smoothed
        self.profile_final=final_profiles
        self.profile_x_px=x_px
        self.profile_labels=labels
        #enable buttons
        self.analysis_ui.saveRaw.setEnabled(True)
        self.analysis_ui.saveIntermediate.setEnabled(True)
        self.analysis_ui.saveFinal.setEnabled(True)

    
    def choose_points_button(self) -> None:
        """
        Open a interactive floating docked window to show aligned image and pick two 
        points for profile extraction. The picked points are marked with scatter points, line drawn between them
        and coordinates are stored.
        """
        #determine which image we aligned to
        target_index=ricm.index_wavelength(self.another_ui,self.align_ui.comboBox2.currentIndex())
        key=f"image{target_index}"

        #get iamge from image dictionary
        img=getattr(self, '_image', {}).get(key)

        dock_key="pick_points" 
        dock=self.plot_docks.get(dock_key)
        if dock is None:
            dock=QDockWidget(f"Pick points on image (lambda={target_index} nm)", self)
            dock.setObjectName(dock_key)
            container=QWidget()
            dock.setWidget(container)
            dock.setFloating(True)
            dock.resize(600,600)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks[dock_key]=dock
        else:
            existing_container=dock.widget()
            if existing_container is None:
                container=QWidget()
                dock.setWidget(container)
            else:
                container=existing_container
            dock.setWindowTitle(f"Pick points on image (lambda={target_index} nm)")
        if container.layout() is not None:
            QWidget().setLayout(container.layout())
        layout=QVBoxLayout(container)

        image_view=pg.ImageView()
        arr=np.asarray(img).T 
        image_view.setImage(arr, autoLevels=True, autoRange=True)
        image_view.view.setAspectLocked(True)
        layout.addWidget(image_view)
        container.setLayout(layout)
        dock.show()

        self.picked_points: list[tuple[float, float]]=[]
        self.image_view=image_view

        try: 
            image_view.getView().scene().sigMouseClicked.disconnect()
        except Exception:
            pass

        def on_click(event):
            if event.button()!=QtCore.Qt.MouseButton.LeftButton:
                return
            position=event.scenePos()
            vposition=image_view.getView().mapSceneToView(position)
            x,y=vposition.x(), vposition.y()

            if len(self.picked_points)<2:
                self.picked_points.append((x,y))
                image_view.getView().addItem(pg.ScatterPlotItem([x],[y], size=10, brush="r"))
            if len(self.picked_points)==2:
                #draw line
                (x1,y1),(x2,y2)=self.picked_points
                image_view.getView().addItem(pg.PlotDataItem([x1,x2],[y1,y2], pen="r"))
                self.profile_point1, self.profile_point2 = (x1,y1), (x2,y2)
                self.analysis_ui.pushButton12.setEnabled(True)
                dock.close()
        
        image_view.getView().scene().sigMouseClicked.connect(on_click)

        """
        #enable show button
        self.profile_point1, self.profile_point2 = points[0], points[1]
        self.analysis_ui.pushButton12.setEnabled(True)
        """

        
    def show_image_profile(self) -> None:
        """
        Preview the picked profile line overlaid on all aligned images.
        """
        p1=self.profile_point1
        p2=self.profile_point2

        #draw picekd line on all images
        keys=list(self._image.keys())
        """ replace with pyqtgraph
        fig,axes=plt.subplots(1,len(keys), figsize=(5*len(keys),5))
        if len(keys)==1:
            axes=[axes]
        for ax, key in zip(axes, keys):
            img=self._image[key]
            ax.imshow(img, cmap='gray')
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r-',linewidth=1)
            ax.set_title(key)
            ax.axis('off')
        plt.tight_layout()
        plt.show()
        """
        dock_key="profile_line_preview"
        dock=self.plot_docks.get(dock_key)
        if dock is None:
            dock=QDockWidget("Picked profile line on images", self)
            dock.setObjectName(dock_key)
            container=QWidget()
            dock.setWidget(container)
            dock.setFloating(True)
            dock.resize(400*max(1,len(keys)),600)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks[dock_key]=dock
        else:
            existing_container=dock.widget()
            if existing_container is None:
                container=QWidget()
                dock.setWidget(container)
            else:
                container=existing_container
        if container.layout() is not None:
            QWidget().setLayout(container.layout())
        main_layout=QHBoxLayout(container)

        for key in keys:
            img=self._image[key]
            column_layout=QVBoxLayout()
            column_layout.addWidget(QLabel(key))
            image_view=pg.ImageView()
            arr=np.asarray(img).T
            image_view.setImage(np.asarray(arr), autoLevels=True, autoRange=True)
            line=pg.PlotDataItem([p1[0], p2[0]], [p1[1], p2[1]], pen=pg.mkPen('r', width=2))
            image_view.getView().addItem(line)
            image_view.view.setAspectLocked(True)
            column_layout.addWidget(image_view)
            main_layout.addLayout(column_layout)
        container.setLayout(main_layout)
        dock.show()
        """non docked
        self.profile_window=QWidget()
        self.profile_window.setWindowTitle("Picked profile line on images")
        main_layout=QHBoxLayout()

        for key in keys:
            img=self._image[key]
            column_layout=QVBoxLayout()
            label=QLabel(key)
            column_layout.addWidget(label)

            image_view=pg.ImageView()
            arr=np.asarray(img)
            arr=arr.T
            image_view.setImage(np.asarray(arr), autoLevels=True, autoRange=True)
            line=pg.PlotDataItem([p1[0], p2[0]], [p1[1], p2[1]], pen=pg.mkPen('r', width=2))
            image_view.getView().addItem(line)
            column_layout.addWidget(image_view)

            main_layout.addLayout(column_layout)
        self.profile_window.setLayout(main_layout)
        self.profile_window.resize(400*len(keys),600)
        self.profile_window.show()
        """



    def open_height_profile_window(self) -> None:
        """
        Prepare and show the height reconstruction page.
        Computed profiles and wavelengths to height profile window, conect Calculate button to correct 2- or 3- wavlength handler,
        wires intentisty-intensity parameteric plot and navigates to height reconstruction page.
        """

        setattr(self.heightProfile_window,"final_profiles",getattr(self,"profiles_result",{}))
        setattr(self.heightProfile_window,"image_wavelengths",getattr(self,"_image_wavelengths",{}))
  
        try:
            self.heightProfile_window_ui.pushButton15.clicked.disconnect()
        except Exception:
            pass
        if self.double_triple_wavelength_mode==0:
            self.heightProfile_window_ui.pushButton15.clicked.connect(self.calculate_height_profile_2wavelengths)
        else:
            self.heightProfile_window_ui.pushButton15.clicked.connect(self.calculate_height_profile_3wavelengths)
        try: 
            self.heightProfile_window_ui.pushButtonIntIntPlot.clicked.disconnect()
        except Exception:
            pass
        self.heightProfile_window_ui.pushButtonIntIntPlot.clicked.connect(self.show_intensity_intensity_plot)
        self.heightProfile_window_ui.pushButtonExportH.setEnabled(False)
        self.heightProfile_window_ui.pushButtonIntIntPlot.setEnabled(False)
        self.heightProfile_window_ui.pushButtonExportIIPlot.setEnabled(False)

        self.show_page(self.page_height_profile)



    def change_height_scale_mode(self, text:str) -> None:
        """
        Switch height reconstruction scale between px or meter.

        Parameters
        ----------
        text: str
            Scale mode selected by user ("pixels" or "meters")
        """

        if text.lower()=="pixels":
            self.height_scale_mode="pixels"
            self.heightProfile_window_ui.doubleSpinBoxScale2.setEnabled(False)
        else:
            self.height_scale_mode="meters"
            self.heightProfile_window_ui.doubleSpinBoxScale2.setEnabled(True)
    def change_height_scale_value(self, value:float) -> None:
        """
        Update the pixe to meter conversion factor for height recosntruction.

        Parameters
        ----------
        value: float
            Scale value in um/px from the UI.
        """
        self.height_scale_m_per_px=float(value)*1e-6
    def save_intensity_intensity_data(self) -> None:
        """
        Export intensity-intensity (parametric) plot data to txt/csv.
        """
        w=self.heightProfile_window
        filename,selected=QFileDialog.getSaveFileName(self,
        "Export parametric plot data",
        "parametric_plot",
        "Txt (*.txt);; CSV (*.csv)")

        base_filename=os.path.splitext(filename)[0]
        csv_ok=("CSV" in selected)
        filename=base_filename + (".csv" if csv_ok else ".txt")
        h_ref=np.asarray(w.ii_h_ref, dtype=np.float64)
        I1_theor=np.asarray(w.ii_I1_theor, dtype=np.float64)
        I2_theor=np.asarray(w.ii_I2_theor, dtype=np.float64)
        I1_exp=np.asarray(w.ii_I1_exp, dtype=np.float64)
        I2_exp=np.asarray(w.ii_I2_exp, dtype=np.float64)
        h_calc=np.asarray(w.ii_h_calc, dtype=np.float64)

        max_len=max(len(h_ref),len(I1_exp))
        delim="," if csv_ok else "\t"

        header=["h_ref_um", "I1_theory", "I2_theory", "h_calc_um"," I1_exp", "I2_exp"]

        def get_or_blank(arr,i,scale=1.0):
            if i<len(arr):
                return arr[i]*scale
            return ""
        with open(filename,"w", newline="") as f:
            if csv_ok:
                writer=csv.writer(f,delimiter=",")
                writer.writerow(header)
                for i in range(max_len):
                    writer.writerow([
                        get_or_blank(h_ref,i,1e6),
                        get_or_blank(I1_theor,i),
                        get_or_blank(I2_theor,i),
                        get_or_blank(h_calc,i,1e6),
                        get_or_blank(I1_exp,i,1.0),
                        get_or_blank(I2_exp,i,1.0),
                    ])
            else:
                f.write(delim.join(header)+ "\n")
                for i in range(max_len):
                    row = [
                        str(get_or_blank(h_ref,i,1e6)),
                        str(get_or_blank(I1_theor,i,1.0)),
                        str(get_or_blank(I2_theor,i,1.0)),
                        str(get_or_blank(h_calc,i,1e6)),
                        str(get_or_blank(I1_exp,i,1.0)),
                        str(get_or_blank(I2_exp,i,1.0)),]
                    f.write(delim.join(row) + "\n")
                               
                         


    def save_height_data(self) -> None:
        """
        Export the comuted height profile to txt or csv.
        Writes distance along reconstructed hieght.
        """
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save height profile data",
            "height_profile.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        h_calc=np.asarray(self.heightProfile_window.h_calc,dtype=np.float64)
        x_px=np.asarray(self.heightProfile_window.x_px,dtype=np.float64)
        scale_mode=getattr(self,"height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"height_scale_m_per_px",1.0)
        distance_header="Distance (m)" if scale_mode =="meters" else "Distance (px)"
        if "CSV" in selected:
            filename=base_filename + ".csv"
            with open(filename, "w",newline="") as f:
                writer=csv.writer(f)
                writer.writerow([distance_header,"Height (m)"])
                for x,h in zip(x_px, h_calc):
                    x_out=float(x)*scale_m_per_px if scale_mode=="meters" else x
                    writer.writerow([x_out,h])
        else:
            filename=base_filename + ".txt"
            with open(filename, "w") as f:
                f.write(f"{distance_header}\tHeight(m)\n")
                for x,h in zip(x_px, h_calc):
                    x_out=float(x)*scale_m_per_px if scale_mode=="meters" else x
                    f.write(f"{x_out}\t{h}\n")


    def calculate_height_profile_2wavelengths(self) -> None:
        """
        Reconstruct height profile from two final intensity profiles.
        Load processed images, retrieve wavelengths and solve for height at each sample using
        least-square fitting of the selsected (basic/INA coreected) intesnsity model. 
        Solution is constrained to a range and uses previous points solution as next initial guess.
        Results are stored and plotted in docked plot window. 
        """
        final_profiles=getattr(self,"profiles_result",{})
        profile_keys=[i for i in final_profiles.keys() if i.startswith("profile") and not i.endswith(("peaks","valleys"))]
        profile_keys=sorted(profile_keys)
        wavelength_number=[i.replace("profile","") for i in profile_keys]

        profile1=np.asarray(final_profiles[profile_keys[0]], dtype=np.float64)
        profile2=np.asarray(final_profiles[profile_keys[1]], dtype=np.float64)
        ind_max=min(len(profile1), len(profile2))
        profile1,profile2=profile1[:ind_max], profile2[:ind_max]
        x_px=np.arange(ind_max)
        
        #wavelength in meters
        image_wavelengths=getattr(self,"_image_wavelengths",{})
        wavelength1=image_wavelengths.get(f"image{wavelength_number[0]}")
        wavelength2=image_wavelengths.get(f"image{wavelength_number[1]}")
        if wavelength1 is None or wavelength2 is None:
            QMessageBox.warning(self, "Missing wavelength",
                "Set both image wavelengths before reconstructing height.")
            return

        #get params from heightprofile window
        n=float(self.heightProfile_window_ui.doubleSpinBox10.value())
        phase_text=self.heightProfile_window_ui.comboBox13.currentText().lower()
        phi=np.pi if phase_text=="pi" else 0.0
        INA=float(self.heightProfile_window_ui.doubleSpinBox11.value())
        h_guess=float(self.heightProfile_window_ui.doubleSpinBox8.value())*1e-6
        Range=float(self.heightProfile_window_ui.doubleSpinBox9.value())*1e-6


        #choose function (basic or INA corrected)
        use_basic=self.heightProfile_window_ui.radioButton1.isChecked()
        self.heightProfile_window.use_basic=bool(use_basic)

        self.heightProfile_window.n=float(n)
        self.heightProfile_window.INA=float(INA)
        self.heightProfile_window.Range=float(Range)
        self.heightProfile_window.use_basic=bool(use_basic)
        self.heightProfile_window.phase_shift=float(phi)
        self.heightProfile_window.initial_height_m=float(h_guess)
        """
        n=float(self.heightProfile_window.refractive_index)
        phi=float(self.heightProfile_window.phase_shift)
        INA=float(self.heightProfile_window.INA)
        h_guess=float(self.heightProfile_window.initial_height_m)
        Range=float(self.heightProfile_window.range_m)
        """

        if use_basic:
            def residual_function(h, I1_exp,I2_exp,w1,w2):
                h0=float(h[0])
                resiudal1=ricm.I_func_basic(h0,w1,n=n,phi=phi)-I1_exp
                residual2=ricm.I_func_basic(h0,w2,n=n,phi=phi)-I2_exp
                return [resiudal1, residual2]
        else:
            def residual_function(h, I1_exp,I2_exp,w1,w2):
                h0=float(h[0])
                residual1=ricm.I_func_corrected(h0,w1,n=n,phi=phi,INA=INA)-I1_exp
                residual2=ricm.I_func_corrected(h0,w2,n=n,phi=phi,INA=INA)-I2_exp
                return [residual1, residual2]
        h_calc=np.zeros(ind_max,dtype=np.float64)

        for i in range(ind_max):
            I1=float(profile1[i])
            I2=float(profile2[i])

            sol=least_squares(
                fun=residual_function,
                x0=[h_guess],
                args=(I1,I2, wavelength1,wavelength2),
                bounds=([0.0],[Range]),
                xtol=1e-12,
                ftol=1e-12
                            )
            h_calc[i]=float(sol.x[0])
            h_guess=h_calc[i]  
        self.heightProfile_window.h_calc=h_calc
        self.heightProfile_window.x_px=x_px

        scale_mode=getattr(self,"height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"height_scale_m_per_px",1.0)
        if scale_mode=="meters":
            x=np.asarray(x_px,dtype=np.float64)*scale_m_per_px
            x_units="m"
        else:
            x=x_px
            x_units="pixels"
        """non docked
        mode="basic" if use_basic else "INA corrected"
        self.height_plot_window=pg.plot(
            title=f"Height profile (2 wl mode {mode}, lambda={wavelength_number[0]} nm and {wavelength_number[1]} nm)"
        )
        self.height_plot_window.setLabel("bottom", "Distance along profile", units=x_units)
        self.height_plot_window.setLabel("left", "Height", units="m")
        self.height_plot_window.plot(x,h_calc, pen=None, symbol="o", symbolSize=2)
        """
        mode="basic" if use_basic else "INA corrected"
        title=f"Height profile (2 wl mode {mode}, lambda={wavelength_number[0]} nm and {wavelength_number[1]} nm)"
        plot=self.dock_plots("height_profile_2wl", title)
        plot.setLabel("bottom", "Distance along profile", units=x_units)
        plot.setLabel("left", "Height", units="m")
        plot.plot(x,h_calc, pen=None, symbol="o", symbolSize=2,symbolBrush="b",name="Height")
        self.lens_height_plot_window=plot


        #save for later
        self.heightProfile_window.I_exp1=np.asarray(profile1,dtype=np.float64)
        self.heightProfile_window.I_exp2=np.asarray(profile2,dtype=np.float64)
        self.heightProfile_window.h_calc=h_calc
        self.heightProfile_window.x_px=x_px
        self.heightProfile_window.w1=float(wavelength1)
        self.heightProfile_window.w2=float(wavelength2)
        self.heightProfile_window.n=float(n)
        self.heightProfile_window.INA=float(INA)
        self.heightProfile_window.Range=float(Range)
        self.heightProfile_window.use_basic=bool(use_basic)


        self.heightProfile_window_ui.pushButtonExportH.setEnabled(True)
        self.heightProfile_window_ui.pushButtonIntIntPlot.setEnabled(True)
        self.heightProfile_window_ui.pushButtonExportIIPlot.setEnabled(False)

    """
        i merged this and intensity intensit yplot, below is the earlier version
    def calculate_height_profile_3wavelengths(self) -> None:
        
       # Calculate height profile from thee intesnity profiles using 3 wavelengths. 
       # Read 3 1D intensity profiles and wavelengths. For each pixel position
       # solve non linera least-square problem for height using basic or corrected model.
        
        final_profiles=getattr(self, "profiles_result",{})
        profile_keys=[i for i in final_profiles.keys() if i.startswith("profile") and not i.endswith(("peaks","valleys"))]
        profile_keys=sorted(profile_keys)
        wavelength_number=[i.replace("profile","") for i in profile_keys]

        profile1=np.asarray(final_profiles[profile_keys[0]], dtype=np.float64)
        profile2=np.asarray(final_profiles[profile_keys[1]], dtype=np.float64)
        profile3=np.asarray(final_profiles[profile_keys[2]], dtype=np.float64)
        ind_max=min(len(profile1), len(profile2), len(profile3))
        profile1,profile2,profile3=profile1[:ind_max], profile2[:ind_max], profile3[:ind_max]
        x_px=np.arange(ind_max)

        #wavelength in meter
        image_wavelengths=getattr(self,"_image_wavelengths",{})
        wavelength1=image_wavelengths.get(f"image{wavelength_number[0]}")
        wavelength2=image_wavelengths.get(f"image{wavelength_number[1]}")
        wavelength3=image_wavelengths.get(f"image{wavelength_number[2]}")

        #parameters from heightprofile window
        
        #n=float(self.heightProfile_window.refractive_index)
        #phi=float(self.heightProfile_window.phase_shift)
        #INA=float(self.heightProfile_window.INA)
        #h_guess=float(self.heightProfile_window.initial_height_m)
        #Range=float(self.heightProfile_window.range_m)
        
        n=float(self.heightProfile_window_ui.doubleSpinBox10.value())
        phase_text=self.heightProfile_window_ui.comboBox13.currentText().strip().lower()
        phi=float(getattr(self,"phi", np.pi if phase_text=="pi" else 0.0))
        w1=float(getattr(self,"w1"))
        w2=float(getattr(self,"w2"))
        use_basic=bool(getattr(self,"use_basic", self.heightProfile_window_ui.radioButton1.isChecked()))
        use_corrected=self.heightProfile_window_ui.radioButton2.isChecked()
        INA=float(getattr(self,"INA", float(self.heightProfile_window_ui.doubleSpinBox11.value()))) if use_corrected else None
        w.ii_h_ref=np.asarray(h_ref, dtype=np.float64)

        if use_basic:
            I1_th=np.array([functions.I_func_basic(h, w1, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            I2_th=np.array([functions.I_func_basic(h, w2, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            title_mode="basic"
        else:
            I1_th=np.array([functions.I_func_corrected(h, w1, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            I2_th=np.array([functions.I_func_corrected(h, w2, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            title_mode="INA corrected"


        #store for export
        w.ii_h_ref=np.asarray(h_ref,dtype=np.float64)
        w.ii_I1_theor=np.asarray(I1_th,dtype=np.float64)
        w.ii_I2_theor=np.asarray(I2_th,dtype=np.float64)
        w.ii_I1_exp=np.asarray(I1_f,dtype=np.float64)
        w.ii_I2_exp=np.asarray(I2_f,dtype=np.float64)
        w.ii_h_calc=np.asarray(h_calc_f,dtype=np.float64)
        #plot
        if hasattr(self, "ii_plot_window") and self.ii_plot_window is not None:
            try:
                self.ii_plot_window.close()
            except Exception:
                pass
        plot=self.dock_plots("ii_plot",f"Intensity-Intensity plot ({title_mode} model)")
        plot.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        plot.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        plot.showGrid(x=True, y=True)
        plot.setXRange(0,1)
        plot.setYRange(0,1)
        plot.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2), name="Theory")
        plot.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Measured")

        #   no docked        
        #self.ii_plot_window=pg.plot(title=f"Intensity-Intensity plot ({title_mode} model)")
        #self.ii_plot_window.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        #self.ii_plot_window.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        #self.ii_plot_window.showGrid(x=True, y=True)
        #self.ii_plot_window.setXRange(0,1)
        #self.ii_plot_window.setYRange(0,1)
        #self.ii_plot_window.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2))
       # self.ii_plot_window.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b')
        
        n_marks=min(10,idx_f)
        if n_marks>0:
            indexs=np.linspace(0,idx_f-1,n_marks,dtype=int)
            for idx in indexs:
                x=float(I1_f[idx])
                y=float(I2_f[idx])
                h_nm=float(h_calc_f[idx]*1e9)
                txt=pg.TextItem(f"{h_nm:.1f} nm", anchor=(0,1))
                txt.setPos(x,y)
                plot.addItem(txt)           
        
        self.ii_plot_window=plot
        self.heightProfile_window_ui.pushButtonExportIIPlot.setEnabled(True)
    """

    def calculate_height_profile_3wavelengths(self) -> None:
        final_profiles=getattr(self, "profiles_result",{})
        profile_keys=[i for i in final_profiles.keys() if i.startswith("profile") and not i.endswith(("peaks","valleys"))]
        profile_keys=sorted(profile_keys)
        wavelength_number=[i.replace("profile","") for i in profile_keys]

        profile1=np.asarray(final_profiles[profile_keys[0]], dtype=np.float64)
        profile2=np.asarray(final_profiles[profile_keys[1]], dtype=np.float64)
        profile3=np.asarray(final_profiles[profile_keys[2]], dtype=np.float64)
        ind_max=min(len(profile1), len(profile2), len(profile3))
        profile1,profile2,profile3=profile1[:ind_max], profile2[:ind_max], profile3[:ind_max]
        x_px=np.arange(ind_max)

        #wavelength in meter
        image_wavelengths=getattr(self,"_image_wavelengths",{})
        wavelength1=image_wavelengths.get(f"image{wavelength_number[0]}")
        wavelength2=image_wavelengths.get(f"image{wavelength_number[1]}")
        wavelength3=image_wavelengths.get(f"image{wavelength_number[2]}")

        #parameters from heightprofile window
        """
        n=float(self.heightProfile_window.refractive_index)
        phi=float(self.heightProfile_window.phase_shift)
        INA=float(self.heightProfile_window.INA)
        h_guess=float(self.heightProfile_window.initial_height_m)
        Range=float(self.heightProfile_window.range_m)
        """
        n=float(self.heightProfile_window_ui.doubleSpinBox10.value())
        phase_text=self.heightProfile_window_ui.comboBox13.currentText().lower()
        phi=np.pi if phase_text=="pi" else 0.0
        INA=float(self.heightProfile_window_ui.doubleSpinBox11.value())
        h_guess=float(self.heightProfile_window_ui.doubleSpinBox8.value())*1e-6
        Range=float(self.heightProfile_window_ui.doubleSpinBox9.value())*1e-6


        #choose function (basic or INA corrected)
        use_basic=self.heightProfile_window_ui.radioButton1.isChecked()

        if use_basic:
            def residual_function(h, I1_exp,I2_exp,I3_exp,w1,w2,w3):
                h0=float(h[0])
                resiudal1=ricm.I_func_basic(h0,w1,n=n,phi=phi)-I1_exp
                residual2=ricm.I_func_basic(h0,w2,n=n,phi=phi)-I2_exp
                residual3=ricm.I_func_basic(h0,w3,n=n,phi=phi)-I3_exp
                return [resiudal1, residual2, residual3]
        else:
            def residual_function(h, I1_exp,I2_exp,I3_exp,w1,w2,w3):
                h0=float(h[0])
                residual1=ricm.I_func_corrected(h0,w1,n=n,phi=phi,INA=INA)-I1_exp
                residual2=ricm.I_func_corrected(h0,w2,n=n,phi=phi,INA=INA)-I2_exp
                residual3=ricm.I_func_corrected(h0,w3,n=n,phi=phi,INA=INA)-I3_exp
                return [residual1, residual2, residual3]
        h_calc=np.zeros(ind_max,dtype=np.float64)

        for i in range(ind_max):
            I1=float(profile1[i])
            I2=float(profile2[i])
            I3=float(profile3[i])

            sol=least_squares(
                fun=residual_function,
                x0=[h_guess],
                args=(I1,I2,I3, wavelength1,wavelength2,wavelength3),
                bounds=([0.0],[Range]),
                xtol=1e-12,
                ftol=1e-12
                            )
            h_calc[i]=float(sol.x[0])
            h_guess=h_calc[i]

        self.heightProfile_window.h_calc=h_calc
        self.heightProfile_window.x_px=x_px

        scale_mode=getattr(self,"height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"height_scale_m_per_px",1.0)
        if scale_mode=="meters":
            x=np.asarray(x_px,dtype=np.float64)*scale_m_per_px
            x_units="m"
        else:
            x=x_px
            x_units="pixels"
        """non docked  
        mode="basic" if use_basic else "INA corrected"
        self.lens_height_plot_window=pg.plot(
            title=f"Height profile (3 wl mode {mode}, lambda={wavelength_number[0]} nm, {wavelength_number[1]} nm and {wavelength_number[2]} nm)"
        )
        self.lens_height_plot_window.setLabel("bottom", "Distance along profile", units=x_units)
        self.lens_height_plot_window.setLabel("left", "Height", units="m")
        self.lens_height_plot_window.plot(x,h_calc, pen=None, symbol="o", symbolSize=2,symbolBrush='b')
        """
        mode="basic" if use_basic else "INA corrected"
        title=f"Height profile (3 wl mode {mode}, lambda={wavelength_number[0]} nm, {wavelength_number[1]} nm and {wavelength_number[2]} nm)"
        plot=self.dock_plots("height_profile_3wl", title)
        plot.setLabel("bottom", "Distance along profile", units=x_units)
        plot.setLabel("left", "Height", units="m")
        plot.plot(x,h_calc, pen=None, symbol="o", symbolSize=2,symbolBrush='b',name="Height")
        self.lens_height_plot_window=plot

        #enable height export /disable I-I and export
        self.heightProfile_window_ui.pushButtonExportH.setEnabled(True)
        self.heightProfile_window_ui.pushButtonIntIntPlot.setEnabled(False)
        self.heightProfile_window_ui.pushButtonExportIIPlot.setEnabled(False)
         


    def show_intensity_intensity_plot(self) -> None:
        w=self.heightProfile_window
        I1=np.asarray(w.I_exp1, dtype=np.float64)
        I2=np.asarray(w.I_exp2, dtype=np.float64)
        h_calc=np.asarray(w.h_calc, dtype=np.float64)
        index_max=min(len(I1), len(I2), len(h_calc))
        I1=I1[:index_max]
        I2=I2[:index_max]
        h_calc=h_calc[:index_max]

        hmin_um=float(self.heightProfile_window_ui.doubleSpinBoxParametrixmin.value())
        hmax_um=float(self.heightProfile_window_ui.doubleSpinBoxParametrixmax.value())
        hmin_m=hmin_um*1e-6
        hmax_m=hmax_um*1e-6
        

        Range=float(getattr(w,"Range", getattr(w,"range_m",0.0)))
        hmin_m=max(0.0,hmin_m)
        hmax_m=min(Range,hmax_m)
        h_ref=np.linspace(hmin_m, hmax_m, 500)
        mask=(h_calc>=hmin_m) & (h_calc<=hmax_m)
        I1_f=I1[mask]
        I2_f=I2[mask]
        h_calc_f=h_calc[mask]
        idx_f=len(I1_f)

        n=float(getattr(w,"n", float(self.heightProfile_window_ui.doubleSpinBox10.value())))
        phase_text=self.heightProfile_window_ui.comboBox13.currentText().strip().lower()
        phi=float(getattr(w,"phase_shift", np.pi if phase_text=="pi" else 0.0))
        w1=float(getattr(w,"w1"))
        w2=float(getattr(w,"w2"))
        use_basic=bool(getattr(w,"use_basic", self.heightProfile_window_ui.radioButton1.isChecked()))
        INA=float(getattr(w,"INA", float(self.heightProfile_window_ui.doubleSpinBox11.value())))
        w.ii_h_ref=np.asarray(h_ref, dtype=np.float64)

        if use_basic:
            I1_th=np.array([ricm.I_func_basic(h, w1, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            I2_th=np.array([ricm.I_func_basic(h, w2, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            title_mode="basic"
        else:
            I1_th=np.array([ricm.I_func_corrected(h, w1, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            I2_th=np.array([ricm.I_func_corrected(h, w2, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            title_mode="INA corrected"


        #store for export
        w.ii_h_ref=np.asarray(h_ref,dtype=np.float64)
        w.ii_I1_theor=np.asarray(I1_th,dtype=np.float64)
        w.ii_I2_theor=np.asarray(I2_th,dtype=np.float64)
        w.ii_I1_exp=np.asarray(I1_f,dtype=np.float64)
        w.ii_I2_exp=np.asarray(I2_f,dtype=np.float64)
        w.ii_h_calc=np.asarray(h_calc_f,dtype=np.float64)
        #plot
        if hasattr(self, "ii_plot_window") and self.ii_plot_window is not None:
            try:
                self.ii_plot_window.close()
            except Exception:
                pass
        plot=self.dock_plots("ii_plot",f"Intensity-Intensity plot ({title_mode} model)")
        plot.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        plot.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        plot.showGrid(x=True, y=True)
        plot.setXRange(0,1)
        plot.setYRange(0,1)
        plot.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2), name="Theory")
        plot.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Measured")
        """   no docked        
        self.ii_plot_window=pg.plot(title=f"Intensity-Intensity plot ({title_mode} model)")
        self.ii_plot_window.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        self.ii_plot_window.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        self.ii_plot_window.showGrid(x=True, y=True)
        self.ii_plot_window.setXRange(0,1)
        self.ii_plot_window.setYRange(0,1)
        self.ii_plot_window.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2))
        self.ii_plot_window.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b')
        """
        n_marks=min(10,idx_f)
        if n_marks>0:
            indexs=np.linspace(0,idx_f-1,n_marks,dtype=int)
            for idx in indexs:
                x=float(I1_f[idx])
                y=float(I2_f[idx])
                h_nm=float(h_calc_f[idx]*1e9)
                txt=pg.TextItem(f"{h_nm:.1f} nm", anchor=(0,1))
                txt.setPos(x,y)
                plot.addItem(txt)           
        
        self.ii_plot_window=plot
        self.heightProfile_window_ui.pushButtonExportIIPlot.setEnabled(True)







                                             
    def open_lens_window(self) -> None:
        """
        Open lens window. 
        """
        self.mode_lens=True
        self.open_another_window()

    def route_from_window2(self) -> None:
        """
        Route from windo 2 (image/wavelength selection) tocorrect next page.
        For lens mode, preprocess lens image, initialize lens analysis page and anvigate lens radial profile,
        otherwise to standard alignment page.
        """
        if self.mode_lens:
            self.preprocess_lens_image()

            self.lens_ui.pushButton16.setEnabled(False)
            self.lens_ui.pushButton17.setEnabled(False)
            self.lens_ui.pushButton18.setEnabled(False)
            self.lens_ui.pushButtonraw.setEnabled(False)
            self.lens_ui.pushButtonintermediate.setEnabled(False)
            self.lens_ui.pushButtonnormalized.setEnabled(False)
           
            self.lens_scale_mode="pixels"
            self.lens_scale_m_per_px=self.lens_ui.doubleSpinBoxScale3.value()*1e-6
            self.lens_ui.doubleSpinBoxScale3.setEnabled(False)
            self.lens_ui.spinBox27.valueChanged.connect(lambda c: setattr(self,"lens_max_r_px", float(c)))


            self.show_page(self.page_lens)
        else:
            self.alignment_window()

    def change_lens_scale_mode(self, text:str) -> None:
        """
        Set the lens distance scale mode and update UI avalibility

        Parameters
        ----------
        text: str
            Requasted scale mode label, pixels if "pixels", else meters.

        Returns
        -------
        None
            Updates lens scale mode and enables/disables double spin box.
        """
        if text.lower()=="pixels":
            self.lens_scale_mode="pixels"
            self.lens_ui.doubleSpinBoxScale3.setEnabled(False)
        else:
            self.lens_scale_mode="meters"
            self.lens_ui.doubleSpinBoxScale3.setEnabled(True)
    def change_lens_scale_value(self, value:float) -> None:
        """
        Update lens scale conversino factor from um/px to m/px.

        Parameters
        ----------
        value: float
            Scale value in um/px from the UI.

        Returns
        -------
        None
            Sets scale in m/px
        """
        self.lens_scale_m_per_px=float(value)*1e-6

    def save_lens_raw_profiles(self) -> None:
        """
        Save lens raw radial intensity profiles to a txt or csv file.
        Open a save-file dialog, write a table containing lens radii followed by one column per raw profile.
        Output columns are:
        1. radius in px or m
        2. One column per profile label 
        """
    
        filename,selected= QFileDialog.getSaveFileName(self,
            "Save lens raw profiles",
            "lens_raw_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")

        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename+(".csv" if "CSV" in selected else ".txt")

        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)
        radius_header="Radius (m)" if scale_mode=="meters" else "Radius (px)"

        with open(filename,"w", newline="") as f:
            writer=csv.writer(f,delimiter=delim)
            header=[radius_header] + self.lens_profile_labels
            writer.writerow(header)
            for i,r in enumerate(self.lens_radii):
                r_out=float(r)*scale_m_per_px if scale_mode=="meters" else r
                row=[r_out]+[self.lens_profiles_raw[k][i] for k in sorted(self.lens_profiles_raw.keys())]
                writer.writerow(row)
    def save_lens_intermediate_profiles(self) -> None:
        """
        Save lens smoothed and normalized radial profiles to a txt or csv file.
        Open a save-file dialog, write a table containig lens radii (px or m)
        followd by one column per intermediate profile.
        """
        filename,selected= QFileDialog.getSaveFileName(self,
            "Save lens smoothed and normalized profiles",
            "lens_smoothed_normalized_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")

        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename+(".csv" if "CSV" in selected else ".txt")

        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)
        radius_header="Radius (m)" if scale_mode=="meters" else "Radius (px)"

        with open(filename,"w", newline="") as f:
            writer=csv.writer(f,delimiter=delim)
            header=[radius_header] + self.lens_profile_labels
            writer.writerow(header)
            for i,r in enumerate(self.lens_radii):
                r_out=float(r)*scale_m_per_px if scale_mode=="meters" else r
                row=[r_out]+[self.lens_profiles_smooth_norm[k][i] for k in sorted(self.lens_profiles_smooth_norm.keys())]
                writer.writerow(row)
    def save_lens_branchwise_norm_profiles(self) -> None:
        """
        Save lens branch-wise normalized radial profile sto text or csv file.
        Open a save-file dialog, write a table containing lens radii (px or m) 
        followed by one column per branch-wise normalized profile.
        
        """
        filename,selected= QFileDialog.getSaveFileName(self,
            "Save lens branch-wise normalized profiles",
            "lens_branchwise_normalized_profiles.txt",
            "Txt (*.txt);; CSV (*.csv)")

        base_filename=os.path.splitext(filename)[0]
        delim="\t"
        filename=base_filename+(".csv" if "CSV" in selected else ".txt")

        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)
        radius_header="Radius (m)" if scale_mode=="meters" else "Radius (px)"

        with open(filename,"w", newline="") as f:
            writer=csv.writer(f,delimiter=delim)
            header=[radius_header] + self.lens_profile_labels
            writer.writerow(header)
            for i,r in enumerate(self.lens_radii):
                r_out=float(r)*scale_m_per_px if scale_mode=="meters" else r
                row=[r_out]+[self.lens_profiles_branchwise_norm[k][i] for k in sorted(self.lens_profiles_branchwise_norm.keys())]
                writer.writerow(row)
    
    def preprocess_lens_image(self) -> None:
        """
        Preprocess available lens images by background substraction and normalization.
        Collect up tp three images with corresponding wavelengths, convert to greyscale if needed,
        background substract and normalize result.
        """
        self.lens_preprocessed={}
        image_entries = [
            ("1", self.image1, self.wavelength1),
            ("2", self.image2, self.wavelength2 ),
            ("3", self.image3, self.wavelength3)
        ]
        avalible=[(name,image,wavelength) for name,image,wavelength in image_entries if image is not None]



        for name, image, wavelength in avalible:
            gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
            corrected=ricm.parabolic_background_substraction(gray)
            normalized=ricm.normalize(corrected)
            wavelegnth_tag=f"{int(wavelength*1e9)}" if wavelength else name
            self.lens_preprocessed[f"image{wavelegnth_tag}"]=normalized

    def detect_lens_centers(self, params1: _HoughParams,
                            params2: Optional[_HoughParams] = None,
                            params3: Optional[_HoughParams] = None) -> None:
        """
        Detect lens fringe centers in preprocessed images using a Hough-based method.
        Iterates over images and attempts to detect fringe (circular) centers for each image.

        Parameters
        ----------
        params1: dict
            Hough/edge deection parameters for first image. Includes:
            max_radius, min_radius, search_center_radius, dp, canny_high, acc_thresh, blur_ksize.
        params2: dict, optional
            Parameters for second image, if not provided will default to params1.
        params3: dict, optional
            Parameters for third image, if not provided will default to params2 (if defined)
            else params1.

        Returns
        -------
        None
            
        """
        lens_images=getattr(self, "lens_preprocessed",{})
        self.lens_center={}
        keys=list(lens_images.keys())

        for idk,key in enumerate(keys):
            image=lens_images[key]
            if idk==0:
                p=params1
            elif idk==1:
                p=params2 or params1
            else:
                p=params3 or params2 or params1
            
            image_float=image.astype(float)
            image_8uint=np.clip(image_float*255,0,255).astype(np.uint8)

            # docked method to pick approximate centers
            approx =self.pick_lens_center_docked(key,image_8uint)
            if approx is not None:
                approx_arr=np.array([approx[0], approx[1]], dtype=np.float64)
            else:
                h,w=image_8uint.shape[:2]
                approx_arr=np.array([w/2, h/2], dtype=np.float64)

            center,accepted_circles,overlay=run_with_progress(
                self,
                f"Refining fringe center ({key.replace('image','')} nm)...",
                ricm.find_fringe_center_hough,
                img8u=image_8uint,
                min_radius=p["min_radius"],
                max_radius=p["max_radius"],
                approx_center=approx_arr,
                search_center_radius=p["search_center_radius"],
                use_annulus_mask=True,
                dp=p["dp"],
                canny_high=p["canny_high"],
                acc_thresh=p["acc_thresh"],
                blur_ksize=p["blur_ksize"],
                mask=None,
                return_overlay=True)
            if center is not None:
                self.lens_center[key]=center
            else:
                self.lens_center[key]=approx_arr
    def pick_lens_center_docked(self, key: str,
                                img8u: np.ndarray) -> Optional[tuple[float, float]]:
        """
        Show a docked picker with grid overlay for the lens image.
        User clicks approximate center, presses OK to confirm or Cancel to cancel.

        Parameters
        ----------
        key: str
            Image key.
        img8u: np.ndarray
            uint8 grayscale image

        Returns
        -------
        tuple or none
            (c,y) picked center or None if canceled
        """
        wavelength=key.replace("image","")
        dock_key="lens_center_picker"
        dock=self.plot_docks.get(dock_key)
        if dock is None:
            dock=QDockWidget(f"Pick approximate center: {wavelength} nm", self)
            dock.setObjectName(dock_key)
            container = QWidget()
            dock.setWidget(container)
            dock.setFloating(True)
            dock.resize(600,600)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.plot_docks[dock_key]=dock
        else:
            existing_container=dock.widget()
            if existing_container is None:
                container=QWidget()
                dock.setWidget(container)
            else:
                container=existing_container
        dock.setWindowTitle(f"Pick approximate center: {wavelength} nm")

        if container.layout() is not None:
            QWidget().setLayout(container.layout())
        layout=QVBoxLayout(container)

        label=QLabel(f"{wavelength} nm - Click approximate fringe center, then press OK")
        label.setWordWrap(True)
        layout.addWidget(label)

        view=pg.ImageView()
        arr=np.asarray(img8u).T 
        view.setImage(arr,autoLevels=True, autoRange=True)
        view.view.setAspectLocked(True)
        layout.addWidget(view)

        h,w=img8u.shape[:2]
        GRID_SPACING=50
        grid_pen=pg.mkPen(color=(0,0,0,220),width=1, style=QtCore.Qt.PenStyle.DotLine)
        for gx in range(0,w,GRID_SPACING):
            line=pg.PlotDataItem([gx,gx], [0,h], pen=grid_pen)
            line.setZValue(10)
            view.getView().addItem(line)
        for gy in range(0,h,GRID_SPACING):
            line=pg.PlotDataItem([0,w], [gy,gy], pen=grid_pen)
            line.setZValue(10)
            view.getView().addItem(line)

        button_layout=QHBoxLayout()
        ok_button=QPushButton("OK")
        ok_button.setToolTip("Confirm the selected approximate fringe center.")
        ok_button.setEnabled(False)
        cancel_button=QPushButton("Cancel")
        cancel_button.setToolTip("Close the picker and use the image center as the initial estimate.")
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
        
        container.setLayout(layout)
        dock.show()
        dock.raise_()

        picked={"point": None, "marker": None}
        result={"accepted": False}
        loop=QtCore.QEventLoop()

        def on_click(event):
            if event.button() != QtCore.Qt.MouseButton.LeftButton:
                return
            pos=event.scenePos()
            vpos=view.getView().mapSceneToView(pos)
            x,y=vpos.x(),vpos.y()
            if picked["marker"] is not None:
                try:
                    view.getView().removeItem(picked["marker"])
                except Exception:
                    pass
                picked["marker"]=None

            marker=pg.ScatterPlotItem([x],[y],size=18,
            brush=pg.mkBrush(255,50,50,255),pen=pg.mkPen('w', width=2),symbol="crosshair")
            marker.setZValue(20)
            view.getView().addItem(marker)
            picked["point"]=(x,y)
            picked["marker"]=marker
            ok_button.setEnabled(True)

        def on_ok():
            result["accepted"]=True
            loop.quit()
        def on_cancel():
            result["accepted"]=False
            loop.quit()

        try:
            view.getView().scene().sigMouseClicked.disconnect()
        except Exception:
            pass

        view.getView().scene().sigMouseClicked.connect(on_click)
        ok_button.clicked.connect(on_ok)
        cancel_button.clicked.connect(on_cancel)

        loop.exec()
        dock.hide()

        if result["accepted"] and picked["point"] is not None:
            return picked["point"]
        return None


    def run_lens_analysis(self) -> None:
        """
        Run complete lens analysis: preprocess, detect centers and compute profiles.
        Read three Hough/circe detection parameters from lens UI, preprocess images,
        detect lens fringe cnters for each image, compute azimulthally averaged radial intensity profiles
        up to a user defined max raidius. After processing, enable export/plot buttons.
        """
        # read hough params from window6
        params1: _HoughParams={
        "min_radius":int(self.lens_ui.spinBox7.value()),
        "max_radius":int(self.lens_ui.spinBox8.value()),
        "search_center_radius":int(self.lens_ui.spinBox9.value()),
        "dp":float(self.lens_ui.doubleSpinBox12.value()),
        "canny_high":int(self.lens_ui.spinBox10.value()),
        "acc_thresh":int(self.lens_ui.spinBox11.value()),
        "blur_ksize":int(self.lens_ui.spinBox12.value())
}
        params2: _HoughParams={
        "min_radius":int(self.lens_ui.spinBox13.value()),
        "max_radius":int(self.lens_ui.spinBox14.value()),
        "search_center_radius":int(self.lens_ui.spinBox15.value()),
        "dp":float(self.lens_ui.doubleSpinBox13.value()),
        "canny_high":int(self.lens_ui.spinBox16.value()),
        "acc_thresh":int(self.lens_ui.spinBox17.value()),
        "blur_ksize":int(self.lens_ui.spinBox18.value())
}
        params3: _HoughParams={
        "min_radius":int(self.lens_ui.spinBox19.value()),
        "max_radius":int(self.lens_ui.spinBox20.value()),
        "search_center_radius":int(self.lens_ui.spinBox21.value()),
        "dp":float(self.lens_ui.doubleSpinBox14.value()),
        "canny_high":int(self.lens_ui.spinBox22.value()),
        "acc_thresh":int(self.lens_ui.spinBox23.value()),
        "blur_ksize":int(self.lens_ui.spinBox24.value())
}
        #preprocessing
        self.lens_ui.pushButton15.setEnabled(False)
        try:
            run_with_progress(self,"Preprocessing images...",self.preprocess_lens_image)
            #detect with chosen params
            self.detect_lens_centers(params1,params2,params3)

            max_r=int(self.lens_ui.spinBox27.value())
            self.compute_lens_profiles(max_r)
        except Exception as exc:
            QMessageBox.critical(self,"Lens analysis failed",str(exc))
            return
        finally:
            self.lens_ui.pushButton15.setEnabled(True)

        self.lens_ui.pushButton16.setEnabled(True)
        self.lens_ui.pushButton17.setEnabled(True)
        self.lens_ui.pushButton18.setEnabled(True)
    
    def compute_lens_profiles(self,max_r:int) -> None:
        """
        Compute azimuthally averaged radial lens profiles and derived normalized profiles.

        For each preprocessed iamge this method:
        1. Retrieves detected center
        2. Computes azimuthal average profile up to max radius
        3. Smooths the raw profile
        4. Normalizes smoothed profiles
        5. Applies bracnh-wise normalization
        
        Parameters
        ----------
        max_r: int
            Maximum radius in pixels for azimuthal averaging.

        Returns
        -------
        None
             Saves computed profiles and enables profile plot buttons.
        """
        lens_images=getattr(self, "lens_preprocessed",{})
        lens_centers=getattr(self, "lens_center",{})

        window_length=int(self.lens_ui.spinBox25.value())
        polyorder=int(self.lens_ui.spinBox26.value())
        if window_length<3:
            window_length=3
        if window_length%2==0:
            window_length+=1
        self.lens_profiles_raw: dict={}
        self.lens_profiles_smooth_norm: dict={}
        self.lens_profiles_branchwise_norm: dict={}
        self.lens_radii=np.empty(0, dtype=np.float64)
        self.lens_profile_labels: list=[]

        def compute():
            for key,image in lens_images.items():
                center=lens_centers.get(key)
                cx,cy=center
                image_float=image.astype(float)
                profile,radii=ricm.azimuthal_average(
                    image_float,
                    center=np.array([cx,cy],dtype=np.float64),
                    max_radius=max_r
                )

                #save raw profile
                self.lens_profiles_raw[key]=profile
                self.lens_radii=radii
                wavelength=key.replace("image","")
                self.lens_profile_labels.append(f"{wavelength} nm")

                profile_smoothed=savgol_filter(profile, window_length=window_length, polyorder=polyorder,mode="interp")
                profile_smoothed=gaussian_filter1d(profile_smoothed, sigma=2)

                profile_normalized_smoothed=ricm.normalize_signal(profile_smoothed)

                profile_branchwise,peaks,valleys=ricm.process_signal_auto(profile_normalized_smoothed)

                self.lens_profiles_smooth_norm[key]=profile_normalized_smoothed
                self.lens_profiles_branchwise_norm[key]=profile_branchwise

        #worker thread must not touch widgets, so UI values are read above and buttons enabled below
        run_with_progress(self,"Computing radial profiles...",compute)

        if lens_images:
            self.lens_ui.pushButtonraw.setEnabled(True)
            self.lens_ui.pushButtonintermediate.setEnabled(True)
            self.lens_ui.pushButtonnormalized.setEnabled(True)

    #plot functions for buttons
    def show_lens_raw_profiles(self) -> None:
        """
        Display raw azimuthal (radial) intensity profiles for lens images.
        Plot raw radial profiels against correspoding radius axis. x-axis can be
        in pixels or converted to mteres. Truncate plotted radisu range to user defined max radius.

        Returns
        -------
        None
            Stores docked plot hadle.
        
        """
        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)

        max_index=int(getattr(self,"lens_max_r_px", len(self.lens_radii)-1))
        max_index=max(0,max_index)
        n=min(len(self.lens_radii), max_index+1)
        radii=np.asarray(self.lens_radii[:n],dtype=np.float64)

        if scale_mode=="meters":
            x=radii*scale_m_per_px
            x_units="m"
        else:
            x=radii
            x_units="pixels"

        """non docked
        self.lens_raw_plot_window=pg.plot(title="Raw azimuthal profiles")
        self.lens_raw_plot_window.setLabel("bottom", "Radius",units= x_units)
        self.lens_raw_plot_window.setLabel("left", "Intensity",units="a.u.") 
        self.lens_raw_plot_window.addLegend()
        """
        plot=self.dock_plots("lens_raw_profiles", title="Raw azimuthal profiles")
        plot.setLabel("bottom", "Radius",units= x_units)
        plot.setLabel("left", "Intensity",units="a.u.")
        plot.showGrid(x=True, y=True)
                      
        for key,profile in self.lens_profiles_raw.items():
            wavelength=key.replace("image","")
            plot.plot(x, profile[:n], pen=pg.mkPen(width=1), name=f"{wavelength} nm")
        self.lens_raw_plot_window=plot


    def show_lens_smooth_norm_profiles(self) -> None:
        """
        Display smoothed and normalized azimuthal (radial) intensity porfiles.
        Plotm smoothed and normalized profiles against radius axis. 
        Radius range is truncated.

        Returns
        -------
        None
            Stores docked plot handle.
        """
        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)

        max_index=int(getattr(self,"lens_max_r_px", len(self.lens_radii)-1))
        max_index=max(0,max_index)
        n=min(len(self.lens_radii), max_index+1)
        radii=np.asarray(self.lens_radii[:n],dtype=np.float64)

        if scale_mode=="meters":
            x=radii*scale_m_per_px
            x_units="m"
        else:
            x=radii
            x_units="pixels"
        """non docked
        self.lens_smooth_norm_plot_window=pg.plot(title="Smoothed and normalized azimuthal profiles")
        self.lens_smooth_norm_plot_window.setLabel("bottom", "Radius",units=x_units)
        self.lens_smooth_norm_plot_window.setLabel("left", "Intensity",units="Normalized") 
        self.lens_smooth_norm_plot_window.addLegend()
        """
        plot=self.dock_plots("lens_smooth_norm_profiles", title="Smoothed and normalized azimuthal profiles")
        plot.setLabel("bottom", "Radius",units=x_units)
        plot.setLabel("left", "Intensity",units="Normalized")
        plot.showGrid(x=True, y=True)

        for key,profile in self.lens_profiles_smooth_norm.items():
            wavelength=key.replace("image","")
            plot.plot(x, profile[:n], pen=pg.mkPen(width=1), name=f"{wavelength} nm")
        self.lens_smooth_norm_plot_window=plot
            
    def show_lens_branchwise_norm_profiles(self) -> None:
        """
        Display branch-wise normalized azimuthal (radial) intensity profiles.
        Plot branch-wise normalized profiles against radius axis. Radius range is truncated.

        Returns
        -------
        None
            Stores docked plot handle.
        """
        scale_mode=getattr(self,"lens_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)
        max_index=int(getattr(self,"lens_max_r_px", len(self.lens_radii)-1))
        max_index=max(0,max_index)
        n=min(len(self.lens_radii), max_index+1)
        radii=np.asarray(self.lens_radii[:n],dtype=np.float64)
        if scale_mode=="meters":
            x=radii*scale_m_per_px
            x_units="m"
        else:
            x=radii
            x_units="pixels"
        """non docked
        self.lens_branchwise_norm_plot_window=pg.plot(title="Branchwise normalized azimuthal profiles")
        self.lens_branchwise_norm_plot_window.setLabel("bottom", "Radius",units=x_units)
        self.lens_branchwise_norm_plot_window.setLabel("left", "Intensity",units="normalized") 
        self.lens_branchwise_norm_plot_window.addLegend()
        """
        plot=self.dock_plots("lens_branchwise_norm_profiles", title="Branchwise normalized azimuthal profiles")
        plot.setLabel("bottom", "Radius",units=x_units)
        plot.setLabel("left", "Intensity",units="normalized")
        plot.showGrid(x=True, y=True)

        for key,profile in self.lens_profiles_branchwise_norm.items():
            wavelength=key.replace("image","")
            plot.plot(x, profile[:n], pen=pg.mkPen(width=1), name=f"{wavelength} nm")
        self.lens_branchwise_norm_plot_window=plot
            #label=f"{wavelength} nm"
            #self.lens_branchwise_norm_plot_window.plot(x, profile[:n], pen=pg.mkPen(width=1), name=label)
            #self.lens_branchwise_norm_plot_window.showGrid(x=True, y=True)

    
    def open_lens_height_window(self) -> None:
        """
        Opoen lens height analysis page and route to height profile calculation with 2 or 3 wavelengths.
        When switching two triple wavelength mode, disable parametric plot buttons and range spin boxes.
        
        Returns
        -------
        None
            Update signal connections, adjust UI enabled state and show lens height page.
        """
        # Branchwise profiles
        lens_branchwise=getattr(self,"lens_profiles_branchwise_norm",{})
        setattr(self.lens_height_window, "profiles_branchwise", lens_branchwise)
        # Scale info
        self.lens_height_scale_mode=getattr(self,"lens_scale_mode","pixels")
        self.lens_height_scale_m_per_px=getattr(self,"lens_scale_m_per_px",1.0)

        try:
            self.lens_height_window_ui.pushButton20.clicked.disconnect()
        except Exception:
            pass
        if self.double_triple_wavelength_mode==0:
            self.lens_height_window_ui.pushButton20.clicked.connect(self.calculate_lens_height_profile_2wavelengths)
        else:
            self.lens_height_window_ui.pushButton20.clicked.connect(self.calculate_lens_height_profile_3wavelengths)
            self.lens_height_window_ui.pushButtonParametricplot.setEnabled(False)
            self.lens_height_window_ui.pushButtonExportParamplot.setEnabled(False)
            self.lens_height_window_ui.doubleSpinBoxParametricLower.setEnabled(False)
            self.lens_height_window_ui.doubleSpinBoxParametriUpper.setEnabled(False)
        
        try: 
            self.lens_height_window_ui.comboBoxMW7scale.currentTextChanged.disconnect()
        except Exception:
            pass
        try:
            self.lens_height_window_ui.doubleSpinBoxMW7scale.valueChanged.disconnect()
        except Exception:
            pass
        self.lens_height_window_ui.comboBoxMW7scale.currentTextChanged.connect(self.change_lens_height_scale_mode)
        self.lens_height_window_ui.doubleSpinBoxMW7scale.valueChanged.connect(self.change_lens_height_scale_value)
        self.lens_height_window_ui.pushButtonHeightExport.setEnabled(False)
        self.lens_height_window_ui.pushButtonExportParamplot.setEnabled(False)

        self.show_page(self.page_lens_height)
    
    def change_lens_height_scale_mode(self, text:str) -> None:
        """ 
        Switch lens height scale between px and m.

        Parameters
        ----------
        text: str
            Scale mode selected by user; px or m.
        """
        if text.lower()=="pixels":
            self.lens_height_scale_mode="pixels"
            self.lens_height_window_ui.doubleSpinBoxMW7scale.setEnabled(False)
        else:
            self.lens_height_scale_mode="meters"
            self.lens_height_window_ui.doubleSpinBoxMW7scale.setEnabled(True)
    def change_lens_height_scale_value(self, value:float) -> None:
        """
        Update lens height px to m conversion factor.
        
        Parameters
        ----------
        value: float
            Scale value in um/px from the UI.
        """
        self.lens_height_scale_m_per_px=float(value)*1e-6
                                   
    def calculate_lens_height_profile_2wavelengths(self) -> None:
        """
        Caclculate radial lens height profiel from two beranch-wise normalized porfiles.
        This method reconstructs a height profiel by fitting a single height value at each
        radius index by minimizing the residual between the measured intensities at two wavelengths
        and the theoretical intensities. The modeled intensity functions are selected from
        the UI (basic, INA corrected). The previous solution is used as the initial guess
        for the next raidus. 

        Returns
        -------
        None
                Stores calculated height profile and updates height profile plot.

        """
        window=self.lens_height_window
        profiles=getattr(window, "profiles_branchwise",{})    
        if not profiles or len(profiles)<2:
            QMessageBox.warning(self,"Error", "Nout enough profiles available. Please run lens analysis first.")
            return
        keys=sorted(profiles.keys(),key=lambda x: int(x.replace("image","")))

        profile1=np.asarray(profiles[keys[0]], dtype=np.float64)
        profile2=np.asarray(profiles[keys[1]], dtype=np.float64)
        index_max=min(len(profile1), len(profile2))
        max_index=int(getattr(self,"lens_max_r_px", len(profile1)-1))
        max_index=max(0,max_index)
        new_len=min(index_max, max_index+1)
        profile1=profile1[:new_len]
        profile2=profile2[:new_len]
        index_max=new_len

        #wavelength nm to m
        wavelength_num=[int(k.replace("image","")) for k in keys[:2]]
        wavelength1=wavelength_num[0]*1e-9
        wavelength2=wavelength_num[1]*1e-9

        #get params from window7
        n=float(self.lens_height_window_ui.doubleSpinBox17.value())
        phase_text=self.lens_height_window_ui.comboBox14.currentText().strip().lower()
        phi=np.pi if phase_text=="pi" else 0.0
        INA=float(self.lens_height_window_ui.doubleSpinBox18.value())
        h_guess=float(self.lens_height_window_ui.doubleSpinBox15.value())*1e-6
        Range=float(self.lens_height_window_ui.doubleSpinBox16.value())*1e-6
        window.h_analytical=None
        if self.lens_height_window_ui.radioButtonAnalyticalH.isChecked():
            #window=self.lens_height_window_ui
            R_m= float(self.lens_height_window_ui.doubleSpinBox19AnalyticalR.value())
            #R_m=float(self.lens_height_window_ui.doubleSpinBox19AnalyticalR.value())
            init_h_m=float(self.lens_height_window_ui.doubleSpinBoxInitiHeight.value())*1e-6
            scale_um_per_px=float(self.lens_height_window_ui.doubleSpinBoxMW7scale.value())
        """n=float(window.refractive_index)
        phi=float(window.phase_shift)
        INA=float(window.INA)
        h_guess=float(window.initial_height_m)
        Range=float(window.range_m)"""

        use_basic=self.lens_height_window_ui.radioButton3.isChecked()

        if use_basic:
            def residual_function(h, I1_exp,I2_exp,w1,w2):
                h0=float(h[0])
                resiudal1=ricm.I_func_basic(h0,w1,n=n,phi=phi)-I1_exp
                residual2=ricm.I_func_basic(h0,w2,n=n,phi=phi)-I2_exp
                return [resiudal1, residual2]
        else:
            def residual_function(h, I1_exp,I2_exp,w1,w2):
                h0=float(h[0])
                residual1=ricm.I_func_corrected(h0,w1,n=n,phi=phi,INA=INA)-I1_exp
                residual2=ricm.I_func_corrected(h0,w2,n=n,phi=phi,INA=INA)-I2_exp
                return [residual1, residual2]
        h_calc=np.zeros(index_max,dtype=np.float64)
        for i in range(index_max):
            I1=float(profile1[i])
            I2=float(profile2[i])

            sol=least_squares(
                fun=residual_function,
                x0=[h_guess],
                args=(I1,I2, wavelength1,wavelength2),
                bounds=([0.0],[Range]),
                xtol=1e-12,
                ftol=1e-12
                            )
            h_calc[i]=float(sol.x[0])
            h_guess=h_calc[i]

        window.h_calc=h_calc

        
        r_axis_px=np.arange(index_max, dtype=np.float64)
        window.x_px=r_axis_px

        #scaling
        scale_mode=getattr(self,"lens_height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_height_scale_m_per_px",1.0)
        if scale_mode=="meters":
            x=r_axis_px*scale_m_per_px
            x_units="m"
            r_axis_m=x.copy()
        else:
            x=r_axis_px
            x_units="pixels"
            r_axis_m=r_axis_px*scale_m_per_px
                               

        mode="basic" if use_basic else "INA corrected"
        title=f"Lens height profile (2 wl mode, {mode}, wl={wavelength_num[0]} nm and {wavelength_num[1]} nm)"

        """non docked
        self.lens_height_plot_window=pg.plot(title=title)
        self.lens_height_plot_window.setLabel("bottom", "Radius", units=x_units)
        self.lens_height_plot_window.setLabel("left", "Height", units="m")
        self.lens_height_plot_window.addLegend()
        self.lens_height_plot_window.showGrid(x=True, y=True)
        self.lens_height_plot_window.plot(x,window.h_calc,pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Calculated height")
        """
        plot=self.dock_plots("lens_height_profile_2wl", title)
        plot.setLabel("bottom", "Radius", units=x_units)
        plot.setLabel("left", "Height", units="m")
        plot.showGrid(x=True, y=True)
        plot.plot(x,window.h_calc,pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Calculated height")

        #analytical height overlay
        window.h_analytical=None
        if self.lens_height_window_ui.radioButtonAnalyticalH.isChecked():
            R_m=float(self.lens_height_window_ui.doubleSpinBox19AnalyticalR.value())
            init_h_m=float(self.lens_height_window_ui.doubleSpinBoxInitiHeight.value())*1e-6
            scale_um_per_px=float(self.lens_height_window_ui.doubleSpinBoxMW7scale.value())
            if scale_mode=="meters":
                h_full=ricm.lense_height(r_axis_m, R_m, init_h_m)
            else:
                h_full=ricm.lense_height_px(r_axis_px,R_m,init_h_m, scale_um_per_px)

            h_analytical=np.full_like(h_full, np.nan, dtype=np.float64)
            mask=(r_axis_m>=0.0) & (r_axis_m<=R_m) & np.isfinite(h_full)
            h_analytical[mask]=h_full[mask]

            finite=np.isfinite(h_analytical)
            if np.any(finite):
                window.h_analytical=h_analytical
                plot.plot(
                    x[finite],h_analytical[finite], pen=None, symbol='o',symbolSize=2, symbolBrush='r', name="Analytical height"
                )
                plot.autoRange()
        self.lens_height_plot_window=plot


        #store data for export
        window.I_exp1=np.asarray(profile1,dtype=np.float64)
        window.I_exp2=np.asarray(profile2,dtype=np.float64)
        window.w1=float(wavelength1)
        window.w2=float(wavelength2)
        window.n=float(n)
        window.INA=float(INA)
        window.Range=float(Range)
        window.use_basic=bool(use_basic)

        self.lens_height_window_ui.pushButtonHeightExport.setEnabled(True)
        self.lens_height_window_ui.pushButtonParametricplot.setEnabled(True)
        self.lens_height_window_ui.pushButtonExportParamplot.setEnabled(False)
                                  
    def calculate_lens_height_profile_3wavelengths(self) -> None:
        """
        Calculate radial lens height profile from three branch-wise normalized profiles.
        This method reconstructs a height profile by fitting a single height value at each
        radius index by minimizing the residual between the measured intensities at three wavelengths
        and the theoretical intensities. The modeled intensity functions are selected from
        the UI (basic, INA corrected). The previous solution is used as the initial guess
        for the next raidus.

        Returns
        -------
        None
            Stores calculated height profile and updates height profile plot.
        """
        window=self.lens_height_window
        profiles=getattr(window,"profiles_branchwise",{})
        keys=sorted(profiles.keys(),key=lambda x: int(x.replace("image","")))
        profile1=np.asarray(profiles[keys[0]], dtype=np.float64)
        profile2=np.asarray(profiles[keys[1]], dtype=np.float64)
        profile3=np.asarray(profiles[keys[2]], dtype=np.float64)
        index_max=min(len(profile1), len(profile2), len(profile3))

        max_index=int(getattr(self,"lens_max_r_px", len(profile1)-1))
        max_index=max(0,max_index)
        new_len=min(index_max, max_index+1)
        profile1=profile1[:new_len]
        profile2=profile2[:new_len]
        profile3=profile3[:new_len]
        index_max=new_len


        wavelegth_num=[int(k.replace("image","")) for k in keys[:3]]
        wavelength1=wavelegth_num[0]*1e-9
        wavelength2=wavelegth_num[1]*1e-9
        wavelength3=wavelegth_num[2]*1e-9

        n=float(self.lens_height_window_ui.doubleSpinBox17.value())
        phse_text=self.lens_height_window_ui.comboBox14.currentText().strip().lower()
        phi=np.pi if phse_text=="pi" else 0.0
        INA=float(self.lens_height_window_ui.doubleSpinBox18.value())
        h_guess=float(self.lens_height_window_ui.doubleSpinBox15.value())*1e-6
        Range=float(self.lens_height_window_ui.doubleSpinBox16.value())*1e-6

        use_basic=self.lens_height_window_ui.radioButton3.isChecked()

        if use_basic:
            def residual_function(h, I1_exp,I2_exp,I3_exp,w1,w2,w3):
                h0=float(h[0])
                resiudal1=ricm.I_func_basic(h0,w1,n=n,phi=phi)-I1_exp
                residual2=ricm.I_func_basic(h0,w2,n=n,phi=phi)-I2_exp
                residual3=ricm.I_func_basic(h0,w3,n=n,phi=phi)-I3_exp
                return [resiudal1, residual2, residual3]
        else:
            def residual_function(h, I1_exp,I2_exp,I3_exp,w1,w2,w3):
                h0=float(h[0])
                residual1=ricm.I_func_corrected(h0,w1,n=n,phi=phi,INA=INA)-I1_exp
                residual2=ricm.I_func_corrected(h0,w2,n=n,phi=phi,INA=INA)-I2_exp
                residual3=ricm.I_func_corrected(h0,w3,n=n,phi=phi,INA=INA)-I3_exp
                return [residual1, residual2, residual3]
            
        h_calc=np.zeros(index_max,dtype=np.float64)
        for i in range(index_max):
            I1=float(profile1[i])
            I2=float(profile2[i])
            I3=float(profile3[i])

            sol=least_squares(
                fun=residual_function,
                x0=[h_guess],
                args=(I1,I2,I3, wavelength1,wavelength2,wavelength3),
                bounds=([0.0],[Range]),
                xtol=1e-12,
                ftol=1e-12
                            )
            h_calc[i]=float(sol.x[0])
            h_guess=h_calc[i]
        window.h_calc=h_calc

        r_axis_px=np.arange(index_max, dtype=np.float64)
        window.x_px=r_axis_px

        scale_mode=getattr(self,"lens_height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_height_scale_m_per_px",1.0)
        if scale_mode=="meters":
            x=r_axis_px*scale_m_per_px
            x_units="m"
            r_axis_m=x.copy()
        else:
            x=r_axis_px
            x_units="pixels"
            r_axis_m=r_axis_px*scale_m_per_px


        mode="basic" if use_basic else "INA corrected"
        title=f"Lens height profile (3 wl mode, {mode}, wl={wavelegth_num[0]} nm, {wavelegth_num[1]} nm and {wavelegth_num[2]} nm)"
        """non docked
        self.lens_height_plot_window=pg.plot(title=title)
        self.lens_height_plot_window.setLabel("bottom", "Radius", units=x_units)
        self.lens_height_plot_window.setLabel("left", "Height", units="m")
        self.lens_height_plot_window.addLegend()
        self.lens_height_plot_window.plot(x,h_calc,pen=None, symbol='o', symbolSize=2, symbolBrush='b')
        """
        plot=self.dock_plots("lens_height_profile_3wl", title)
        plot.setLabel("bottom", "Radius", units=x_units)
        plot.setLabel("left", "Height", units="m")
        plot.showGrid(x=True, y=True)
        plot.plot(x,h_calc,pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Calculated height")

        #analytical height overlay
        window.h_analytical=None
        if self.lens_height_window_ui.radioButtonAnalyticalH.isChecked():
            R_m=float(self.lens_height_window_ui.doubleSpinBox19AnalyticalR.value())
            init_h_m=float(self.lens_height_window_ui.doubleSpinBoxInitiHeight.value())*1e-6
            scale_um_per_px=float(self.lens_height_window_ui.doubleSpinBoxMW7scale.value())
            if scale_mode=="meters":
                h_full=ricm.lense_height(r_axis_m, R_m, init_h_m)
            else:
                h_full=ricm.lense_height_px(r_axis_px,R_m,init_h_m, scale_um_per_px)

            h_analytical=np.full_like(h_full,np.nan,dtype=np.float64)
            mask=(r_axis_m>=0) & (r_axis_m<=R_m)
            h_analytical[mask]=h_full[mask]
            window.h_analytical=h_analytical
            plot.plot(
                x,h_analytical, pen=None,symbol='o', symbolSize=2, symbolBrush='r', name="Analytical height")
            plot.addLegend()
        self.lens_height_plot_window=plot
        #allow height export
        window.I_exp1=np.asarray(profile1,dtype=np.float64)
        window.I_exp2=np.asarray(profile2,dtype=np.float64)
        window.I_exp3=np.asarray(profile3,dtype=np.float64)
        window.w1=float(wavelength1)
        window.w2=float(wavelength2)
        window.w3=float(wavelength3)
        window.n=float(n)
        window.INA=float(INA)
        window.Range=float(Range)
        window.use_basic=bool(use_basic)

        self.lens_height_window_ui.pushButtonHeightExport.setEnabled(True)
                     
    def save_lens_height_data(self) -> None:
        """
        Save calculate (optinally analytical) lens height profile to txt or csv.
        This method opens a save-file dialong and writes a 2/3 column table with:
        1. Radius coordinate (px or meters)
        2. Calculated height
        3. Analytical height (optional, only if analytical height is calculated and available)

        Returns
        -------
        None
             Saves txt or csv file with calculated lens height profile.
        
        """
        window=self.lens_height_window
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save lens height profile",
            "lens_height_profile.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        h_calc=np.asarray(window.h_calc,dtype=np.float64)
        x_px=np.asarray(window.x_px,dtype=np.float64)

        h_analytical=getattr(window,"h_analytical",None)
        if h_analytical is not None:
            h_analytical=np.asarray(h_analytical,dtype=np.float64)
            m=min(len(h_calc), len(h_analytical),len(x_px))
            h_calc=h_calc[:m]
            h_analytical=h_analytical[:m]
            x_px=x_px[:m]

        scale_mode=getattr(self,"lens_height_scale_mode","pixels")
        scale_m_per_px=getattr(self,"lens_height_scale_m_per_px",1.0)
        radius_header="Radius(m)" if scale_mode=="meters" else "Radius(px)"

        csv_ok="CSV" in selected
        filename=base_filename+(".csv" if csv_ok else ".txt")

        if csv_ok:
            with open(filename,"w", newline="") as f:
                writer=csv.writer(f)
                header=[radius_header, "Height(m)"]
                if h_analytical is not None:
                    header.append("Analytical Height(m)")
                writer.writerow(header)
                for i in range(len(x_px)):
                    r_out=float(x_px[i])*scale_m_per_px if scale_mode=="meters" else float(x_px[i])
                    row=[r_out, float(h_calc[i])]
                    if h_analytical is not None:
                        row.append(float(h_analytical[i]))
                    writer.writerow(row)
        else:
            with open(filename,"w") as f:
                header_text = f"{radius_header}\tHeight(m)"
                if h_analytical is not None:
                    header_text += "\tAnalytical Height(m)"
                f.write(header_text + "\n")

                for i in range(len(x_px)):
                    r_out=float(x_px[i])*scale_m_per_px if scale_mode=="meters" else float(x_px[i])
                    if h_analytical is not None:
                        f.write(f"{r_out}\t{float(h_calc[i])}\t{str(float(h_analytical[i]))}\n")
                    else:
                        f.write(f"{r_out}\t{float(h_calc[i])}\n")
            


    def show_lens_parametric_plot(self) -> None:
        """
        Show a parametric (intesnity-intensity) plot for the 2 wavlength lens anaylsis.
        This method plots parametric plot of measured intensity pairs against a theoretical parametric curve
        over a reference height range defined by user. 

        Returns
        -------
        None
            Sores parametric plot in a docked window and stores plotted data for export.
        """
        w=self.lens_height_window
        if not hasattr(w,"I_exp1") or not hasattr(w,"I_exp2"):
            QMessageBox.warning(self,"Error", "No height profile calculated yet. Please calculate height profile first.")
            return
        I1=np.asarray(w.I_exp1, dtype=np.float64)
        I2=np.asarray(w.I_exp2, dtype=np.float64)
        h_calc=np.asarray(w.h_calc, dtype=np.float64)
        index_max=min(len(I1), len(I2), len(h_calc))
        I1=I1[:index_max]
        I2=I2[:index_max]
        h_calc=h_calc[:index_max]

        hmin_um=float(self.lens_height_window_ui.doubleSpinBoxParametricLower.value())
        hmax_um=float(self.lens_height_window_ui.doubleSpinBoxParametriUpper.value())
        hmin_m=hmin_um*1e-6
        hmax_m=hmax_um*1e-6
        Range=float(getattr(w,"Range",getattr(w,"range_m",0.0)))
        hmin_m=max(0.0,hmin_m)
        hmax_m=min(Range,hmax_m)
        h_ref=np.linspace(hmin_m, hmax_m, 1000)
        mask=(h_calc>=hmin_m) & (h_calc<=hmax_m)
        I1_f=I1[mask]
        I2_f=I2[mask]
        h_calc_f=h_calc[mask]
        idx_f=len(I1_f)
        """
        n=float(getattr(w,"n",w.refractive_index))
        phi=float(getattr(w,"phase_shift", w.phase_shift))
        w1=float(getattr(w,"w1"))
        w2=float(getattr(w,"w2"))
        use_basic=bool(getattr(w,"use_basic",self.lens_height_window_ui.radioButton3.isChecked()))
        use_corrected=(self.lens_height_window_ui.radioButton4.isChecked())
        INA=float(getattr(w,"INA", w.INA)) if use_corrected else None
        """
        n=float(getattr(w,"n",float(self.lens_height_window_ui.doubleSpinBox17.value())))
        phase_text=self.lens_height_window_ui.comboBox14.currentText().strip().lower()
        phi=float(getattr(w,"phi", np.pi if phase_text=="pi" else 0.0))
        w1=float(getattr(w,"w1"))
        w2=float(getattr(w,"w2"))
        use_basic=bool(getattr(w,"use_basic",self.lens_height_window_ui.radioButton3.isChecked()))
        INA=float(getattr(w,"INA", float(self.lens_height_window_ui.doubleSpinBox18.value())))
        if use_basic:
            I1_th=np.array([ricm.I_func_basic(h, w1, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            I2_th=np.array([ricm.I_func_basic(h, w2, n=n, phi=phi) for h in h_ref],dtype=np.float64)
            title_mode="basic"
        else:
            I1_th=np.array([ricm.I_func_corrected(h, w1, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            I2_th=np.array([ricm.I_func_corrected(h, w2, n=n, phi=phi, INA=INA) for h in h_ref],dtype=np.float64)
            title_mode="INA corrected"
        #store for export
        w.ii_h_ref=np.asarray(h_ref,dtype=np.float64)
        w.ii_I1_theor=np.asarray(I1_th,dtype=np.float64)
        w.ii_I2_theor=np.asarray(I2_th,dtype=np.float64)
        w.ii_I1_exp=np.asarray(I1_f,dtype=np.float64)
        w.ii_I2_exp=np.asarray(I2_f,dtype=np.float64)
        w.ii_h_calc=np.asarray(h_calc_f,dtype=np.float64)

        #plot
        plot=self.dock_plots("lens_parametric_plot", title=f"Parametric plot ({title_mode} model)")
        plot.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        plot.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        plot.showGrid(x=True, y=True)
        plot.setXRange(0,1)
        plot.setYRange(0,1)
        plot.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2), name="Theoretical curve")
        plot.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b', name="Experimental points")

        """non docked
        self.lens_ii_plot_window=pg.plot(title="Paramteric plot ({title_mode} model)")
        self.lens_ii_plot_window.setLabel("bottom", f"Intensity at {w1*1e9:.0f} nm", units="normalized")
        self.lens_ii_plot_window.setLabel("left", f"Intensity at {w2*1e9:.0f} nm", units="normalized")
        self.lens_ii_plot_window.showGrid(x=True, y=True)
        self.lens_ii_plot_window.setXRange(0,1)
        self.lens_ii_plot_window.setYRange(0,1)
        self.lens_ii_plot_window.plot(I1_th,I2_th, pen=pg.mkPen('r', width=2))
        self.lens_ii_plot_window.plot(I1_f,I2_f, pen=None, symbol='o', symbolSize=2, symbolBrush='b')
        """
        n_marks=min(10,idx_f)
        if n_marks>0:
            indexs=np.linspace(0,idx_f-1,n_marks,dtype=int)
            for index in indexs:
                x=float(I1_f[index])
                y=float(I2_f[index])
                h_nm=float(h_calc_f[index]*1e9)
                txt=pg.TextItem(f"{h_nm:.1f} nm", anchor=(0,1))
                txt.setPos(x,y)
                plot.addItem(txt)
        self.lens_ii_plot_window=plot
        #enable parametric export
        self.lens_height_window_ui.pushButtonExportParamplot.setEnabled(True)
    def save_lens_parametric_plot(self) -> None:
        """
        Save lens parametric plot data to txt or csv file.
        This method exports both theoretical parametric curva and filtered measure dpoints.
        Writes a table with columns for:
        1. Reference height (m)
        2. Theoretical intensity at wavelength 1
        3. Theoretical intensity at wavelength 2
        4. Calculated height (m)
        5. Experimental intensity at wavelength 1
        6. Experimental intensity at wavelength 2

        heights are written in um but can be conveted to meters.

        Returns 
        -------
        None
                Saves txt or csv file with parametric plot data.
        """
        w=self.lens_height_window
        filename,selected=QFileDialog.getSaveFileName(self,
            "Save lens parametric plot data",
            "lens_parametric_plot.txt",
            "Txt (*.txt);; CSV (*.csv)")
        base_filename=os.path.splitext(filename)[0]
        csv_ok=("CSV" in selected)
        filename=base_filename+(".csv" if csv_ok else ".txt")

        h_ref=np.asarray(w.ii_h_ref,dtype=np.float64)
        I1_theor=np.asarray(w.ii_I1_theor,dtype=np.float64)
        I2_theor=np.asarray(w.ii_I2_theor,dtype=np.float64)
        I1_exp=np.asarray(w.ii_I1_exp,dtype=np.float64)
        I2_exp=np.asarray(w.ii_I2_exp,dtype=np.float64)
        h_calc=np.asarray(w.ii_h_calc,dtype=np.float64)
        max_len=max(len(h_ref), len(I1_exp))
        delim="," if csv_ok else "\t"
        header=["h_ref(m)","I1_theory","I2_theory","h_calc(um)", "I1_exp", "I2_exp"]
        def scaled(arr,i,scale=1.0):
            if i<len(arr):
                return arr[i]*scale
            return ""
        with open(filename,"w", newline="") as f:
            if csv_ok:
                writer=csv.writer(f,delimiter=",")
                writer.writerow(header)
                for i in range(max_len):
                    writer.writerow([
                        scaled(h_ref,i,1e6),
                                     scaled(I1_theor,i),
                                     scaled(I2_theor,i),
                                     scaled(h_calc,i,1e6),
                                     scaled(I1_exp,i),
                                     scaled(I2_exp,i),
                                     ])
            else:
                f.write(delim.join(header)+"\n")
                for i in range(max_len):
                    row=[
                    str(scaled(h_ref,i,1e6)),
                    str(scaled(I1_theor,i)),
                    str(scaled(I2_theor,i)),
                    str(scaled(h_calc,i,1e6)),
                    str(scaled(I1_exp,i)),
                    str(scaled(I2_exp,i))]
                    f.write(delim.join(row)+"\n")


def show_exception(exc_type: type[BaseException], exc_value: BaseException,
                   exc_traceback: Optional[TracebackType]) -> None:
    """
    Report unhandled exceptions in a dialog instead of letting Qt abort the application.
    """
    sys.__excepthook__(exc_type, exc_value, exc_traceback)
    if QApplication.instance() is not None:
        QMessageBox.critical(None, exc_type.__name__, str(exc_value))


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    sys.excepthook = show_exception
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api="pyqt6"))
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
