# AeroTwin: Physics-Informed Neural Networks (PINNs)

## About the Project

**AeroTwin** is a modular Physics-Informed Neural Network (PINN) framework built in PyTorch for 2D aerodynamic and fluid-field surrogate modeling. By embedding physical conservation laws directly into the neural network's loss function via automatic differentiation, AeroTwin reconstructs continuous velocity $(u, v)$ and pressure $(p)$ fields from sparse sensor observations while enforcing steady 2D incompressible continuity and Navier-Stokes momentum equations.

### Key Highlights
- **Physics-Informed Learning:** Enforces mass conservation ($\nabla \cdot \mathbf{u} = 0$) and 2D momentum balance alongside supervised sensor measurements.
- **Modular Architecture:** Separates configuration (`config/`), synthetic/sensor data sampling (`data/`), neural surrogate (`model/`), PDE residual computation (`physics/`), training (`train/`), and RMSE grid evaluation (`evaluate/`).
- **Reproducible Pipeline:** Single-command execution (`run_pipeline.py`) with YAML-configured hyperparameters, checkpoint export (`.pt`), and field prediction archiving (`.npz`).

