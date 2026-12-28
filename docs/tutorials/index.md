# Tutorials

The tutorials use images from NASA’s Transiting Exoplanet Survey Satellite
(TESS), which monitors stellar brightness to detect transiting exoplanets.
Each sector corresponds to a different region of the sky observed with
the same detector (Camera 1, CCD 1).

## Experimental design

| Tutorial | Input | Measurement |
|---|---|---|
| [Basic plate solving](basic-solve.py) | Sector 01 | Match residuals and agreement with the FITS header before and after calibration |
| [Multi-image calibration](multi-image-calibration.py) | Ten sectors | Prediction errors on a field excluded from calibration |

Both pages show executed results. Zoom into the plots or click a legend
entry to hide a layer. The source files use **Jupytext percent format**.
Each `# %%` starts a Python cell and `# %% [markdown]` starts an explanation.

Download the Python sources for
<a href="basic-solve/basic-solve.py" download>basic plate solving</a> or
<a href="multi-image-calibration/multi-image-calibration.py" download>multi-image calibration</a>.

## Set up locally

From the repository root, install the package and notebook dependencies.
Download the first TESS exposure for the single-image tutorial.

```sh
python -m pip install -e . -r docs/requirements.txt jupyterlab
mkdir -p data/tess_same_ccd
base=https://storage.googleapis.com/tetra3rs-testvecs/tess_same_ccd
curl -fL "$base/sector01_cam1_ccd1.fits" -o data/tess_same_ccd/sector01_cam1_ccd1.fits
```

For multi-image calibration, add the other nine exposures in the same shell.

```sh
for sector in 02 03 04 05 06 13 14 15 17; do
    file="sector${sector}_cam1_ccd1.fits"
    curl -fL "$base/$file" -o "data/tess_same_ccd/$file"
done
```

## Run the examples

=== "JupyterLab"

    Run `jupyter lab` from the repository root. Browse to `docs/tutorials`,
    right-click a Python file and choose **Open With → Jupytext Notebook**.
    Select the Python environment with the dependencies above and run all cells.

=== "VS Code"

    Open either file in `docs/tutorials` with the Python and Jupyter extensions.
    Select the same environment and use **Run Cell** or **Run All**.

=== "Terminal"

    Run either script from the repository root. The tables print to the
    terminal and Plotly opens the interactive figure in your browser.

    ```sh
    python docs/tutorials/basic-solve.py
    python docs/tutorials/multi-image-calibration.py
    ```

If you need a local notebook copy, run
`jupytext --to ipynb docs/tutorials/basic-solve.py`. Keep edits in the
percent-format files. The documentation build executes these files directly.
