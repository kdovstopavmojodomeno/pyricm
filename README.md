# pyRICM
[![DOI](https://zenodo.org/badge/github/1174507099.svg)](https://doi.org/10.5281/zenodo.24979146)
 pyRICM is a Reflection Interference Contrast Microscopy (RICM) analysis toolkit. This package supports dual- and triple-wavelength interferogram analysis, image alignment using scale-invariant feature transform (SIFT) feature matching and RANSAC-based homography estimation, image preprocessing, and linear and radial intensity profile extraction for axially symmetric and irregular film shapes. Height reconstruction is performed using bounded nonlinear least-squares optimization. Both simple cosine and illumination numerical aperture (INA)-corrected interference intensity models are supported. The toolkit is accessible through a graphical user interface (GUI) and as a Python library.

 ## Installation
 
 ### From PyPI (recommended)
 
 ```bash
 pip install pyricm
 ```

 ### From a wheel

 ```bash
 python -m build
 pip install dist/pyricm-0.1.0-py3-none-any.whl
 ```

 ### From source (development)

 ```bash
 git clone https://github.com/kdovstopavmojodomeno/pyricm.git
 cd pyricm
 pip install -e .
 ricm-gui
 ```

 ### Dependencies
 
 Installed automatically: 'numpy', 'opencv-python', 'scipy', 'scikit-image', 'matplotlib', 'pyqtgraph', 'PyQt6', 'qdarkstyle'

 ## Usage

 ### GUI

 After installation, launch the GUI from the command line:

 ```bash
 ricm-gui
 ```

 Or run directly:

 ```bash
python -m pyricm.gui.app
```

### Python Library

Use `pyricm.ricm` as a library in your own scripts - no GUI needed, e.g. `from pyricm.ricm.processing.background import image_processing`. 

# **Core code functionality**
For a minimal, non-GUI usage example see the Example/ folder where each step of the core code is shown. Below is a simplified  representation of the processing pipeline.

### ==== Load Images ====
image=LoadImage("example.tiff")
### ====  Convert to grayscale ====
gray=gray(Image)
### ==== Bacgkround correction ====
gray_corrected=ParabolicBackgroudnSubstraction(Gray)
### ==== Normalization ====
normalized=Normalize(gray_corrected)
### === Extract intensity profile ===
# Axially symmetric case:
### ==== Detect fringe centers ====
center=FindFringeCenter(normalized)
### ==== Compute radial/ intensity profiles (axially symmetric interferogram) ====
profile=AzimuthalAverage(normalized,center,max_radius) 
# Non-symmetric case:
### ==== Compute regular intensity profiles by picking two points (axially non-symmetric interferogram) ====
profile=Profile(ChosenPoint1,ChosenPoint2)
### ==== Smooth and normalize profiles ====
profile=BranchwiseNormalize(Normalize(smooth(profile)))
### ==== Set parameters ====
wavelength1, wavelength2 = 530e-9, 617e-9
n=1.4
height_range=2e-6
initial_height=0
### ==== Height reconstruction ====
N=len(Profile)
h=zeros(N)
h_guess=initial_height

for i in range(N):
    Intenisty1=Profile1[i]
    Intensity2=Profile2[i]

    Lower_bound = h[i-1] if i > 0 else 0

    h[i]=SolveLeastSquares(
        resudial=ResidualTwoWavelengths,
        inital_guess = h_guess,
        intensities = (Intensity1, Intensity2), 
        wavelengths = (Wavelength1, Wavelength2)
    )
    h_guess=h[i]
### ==== Output ====
HeightProfile = h
### ==== Plot results ====
ReconstructedHeightProfile=Plot(HeightProfile)

## **Method overview**
Height reconstruction from two profiles is a non-linear least squares problem. We are solving for height `h` such that the theoretical intensities match the experimental ones at two wavelengths:

$$
I_{\text{theoretical}}(h, \lambda_1) \approx I_{\text{experimental}}(\lambda_1)
$$

$$
I_{\text{theoretical}}(h, \lambda_2) \approx I_{\text{experimental}}(\lambda_2)
$$

This leads to the function:

$$
\text{residual}(h) =
\left(I_{\text{theoretical}}(h, \lambda_1) - I_{\text{experimental}}(\lambda_1)\right)^2 +
\left(I_{\text{theoretical}}(h, \lambda_2) - I_{\text{experimental}}(\lambda_2)\right)^2
$$

The goal is finding the value of `h` which minimizes the residual.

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

## Authors

Filip Ferš
Peter Naglič

## License

pyricm is licensed under the [GNU General Public License](LICENSE), version 3 or any later version (GPL-3.0-or-later).
