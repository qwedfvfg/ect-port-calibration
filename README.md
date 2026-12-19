# ECT port calibration

Independent, offline Python example for *Separating Mean Response and View Contrast in Multi-View Capacitance Calibration*. The core routines match the frozen numerical experiment.

With Python 3.11 and NumPy installed, run `python -B example.py`. This trains Separate and Joint on synthetic arrays and checks symmetry, positive semidefiniteness, view permutation and shared-view differences. Synthetic errors are only a software check.

## Fit and predict

See code/setport.py for the two linear systems, spectral cap and common diagonal loading. code/calibrate.py fits the pooled anchor. The learned maps operate on signed increments from two 3-by-3 arrays. Use indices 0–8 then 9–17 with both sides in the same world y,z order and z varying fastest.

To apply experimental weights, use the companion full archive. From its root run the following with a fresh output filename.

~~~sh
python ect-port-calibration/predict.py paper/data/G0_5_783.npz prediction.npz --weights weights/MeanDiff.npz --board G0
~~~

For Joint use weights/Joint.npz. Input is one object per NPZ. A and B are finite arrays of shape (views,18,18) in pF, respectively matched-air and dielectric Hybrid outputs with a shared mesh per view. feat holds unlogged volume (mm³), surface area (mm²), and the smallest and middle eigenvalues of the uniform solid position covariance divided by its largest eigenvalue. Supply optional fixed empty matrix L in pF and pose ids to obtain published capacitance and pose labels. The program does not use reference a or b for inference.

G0, G2 and G3 have grounded back spacings of 120, 150 and 135 mm respectively. G3 is a limited interpolation test. Use the complete chosen view set in one call. Outputs depend on the supplied views. This module calibrates simulations and does not generate meshes or replace a field solver. The standalone sample includes no weights, study objects or licensed assets.
