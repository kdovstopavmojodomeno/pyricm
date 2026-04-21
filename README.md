# pyRICM

 pyRICM is a Reflection Interference Contrast Microscopy (RICM) analysis toolkit.
 This package supports dual and triple wavelength interferogram analysis, image alignment, intensity profile extraction and height reconstruction. 

 ## Installation
 
 ### From GitHub (recommended)
 
 ```bash
 pip install git+https://github.com/kdovstopavmojodomeno/pyricm.git
 ```

 ### From source

 ```bash
 git clone https://github.com/kdovstopavmojodomeno/pyricm.git
 cd pyricm
 pip install -e .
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
 python run.py
```

### Python Library

Use `ricm` as a library in your own scripts - no GUI needed. 

# **Core code functionality**
For a non-GUI example of raw code usage see Example folder where each step of the core code is shown. Below is a symbolic code of this project.

### --- Load Images ---
Image=LoadImage("example.tiff")

### ---  Convert to grayscale ---
Gray=Gray(Image)

### --- Bacgkround correction ---
Gray_corrected=ParabolicBackgroudnSubstraction(Gray)

### --- Normalization ---
Normalized=Normalize(Gray_corrected)

### --- Detect fringe centers ---
Center=FindFringeCenter

### --- Compute radial/regular intensity profiles (axially symmetric interferogram/non-symmetric interferogram) ---
Profile=AzimuthalAverage(Normalized,Center,MaxRadius) 
or
Profile=Profile(ChosenPoint1,ChosenPoint2)

### --- Smooth and normalize profiles ---
Profile=Smooth(Profile)
Profile=Normalize(Profile)
Profile=BranchwiseNormalize(Profile)

### --- Set parameters ---
Wavelength1, Wavelength2 = 530e-9, 617e-9
n=1.4
height_range=2e-6
initial_height=0

### --- Height reconstruction ---
"""
Solving for unknown height in system of equations:
IntenistyTheoretical(h,Wavelength1)=IntensityExperimental(Wavelength1)
IntenistyTheoretical(h,Wavelength2)=IntensityExperimental(Wavelength2)
Nonlinear lest-square problem; objective is to minimize the sum of squares:
residual=(IntensityTheoretical(Wavlength1)-IntensityExperimental(Wavlength1))^2+(IntensityTheoretical(Wavlength)-IntensityExperimental(Wavlength2))^2
"""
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

### --- Output ---
HeightProfile = h

### --- Plot results ---
ReconstructedHeightProfile=Plot(HeightProfile)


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
