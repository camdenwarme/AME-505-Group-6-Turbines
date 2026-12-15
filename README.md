# AME505 CFD Code Collection

Selected source files organized by technical task for review and submission. This collection is not a standalone executable package. Original function names are preserved; paths inside the source files have not been updated to reflect the new folder structure.

| Folder | Contents |
|---|---|
| 01_2D_Setup_and_Solver | Two-dimensional domain, turbine and mesh configuration; initialization and steady-state solvers |
| 02_Mesh_Independence_and_Convergence | Mesh independence, post-calibration mesh validation, time-step studies and convergence checks |
| 03_FLORIS_Reference_Comparison | FLORIS reference comparisons and calibration of steady-state physical model parameters |
| 04_ML_Policy_Integration/01_MATLAB_Integration | Frozen-policy integration and transient control in MATLAB |
| 04_ML_Policy_Integration/02_Python_Transient_Integration | Python transient CFD, policy routing and actor loading |
| 05_Solver_Support | Selected numerical methods, output utilities and steady-state override functions |

Full third-party WFSim sources, trained weights, runtime data, historical results, videos, synthetic replay scripts and power-result scaling files are excluded. Physical force-coefficient calibration and unit conversions in the solver are preserved. Policy integration uses existing trained policies; these files do not implement policy training.

SOURCE_MANIFEST.csv records the original project location and SHA256 checksum of each selected source file. Original project files have not been modified.
