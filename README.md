# pyRICM
 Reflection Interference Contrast Microscopy (RICM) analysis toolkit.
 Supports dual and triple wavelength interferogram analysis, image alignment, intensity profile extraction and height reconstruction, 

 ## Installation
 
 ### From GitHub (recommended)
 
 '''bash
 pip install git+https://github.com/kdovstopavmojodomeno/pyricm.git
 '''

 ### From source

 '''bash
 git clone https://github.com/kdovstopavmojodomeno/pyricm.git
 cd pyricm
 pip install -e .
 '''

 ### Dependencies
 
 Installed automatically: 'numpy', 'opencv-python'. 'scipiy', 'scikit-image', 'matplotlib', 'pyqtgraph', 'PyQt6', 'qdarkstyle'

 ## Usage

 ### GUI

 After installation, launch the GUI from the command line:

 '''bash
 ricm-gui
 '''

 Or run directly:

 '''bash
 python run.py
 '''

## GUI Workflow

| Step | Description |
|------|-------------|
| 1/5 | Select interferogram type (lens/spherical cap or general sample) |
| 2/5 | Load images and enter wavelengths |
| 3/5 | Align images using SIFT feature matching |
| 4/5 | Extract and process intensity profiles |
| 5/5 | Reconstruct height from intensity profiles |

## Examples

See 'Example/' folder for Jupyter notebooks demonstrating:

- **Lens Mode** ('Example/Lens/'): Radial profile analysisof a spherical lens
- **Regular mode** ('Example/Regular'): General sample height reconstruction

 ## License