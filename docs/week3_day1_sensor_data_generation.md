
# Week 3, Day 1: Synthetic Sensor Data Generation

## 1. Project overview

AeroTwin explores scientific machine learning for transient thermal prediction. Week 1 established a supervised PyTorch baseline, while Week 2 introduced forward physics-informed neural networks (PINNs). Week 3 focuses on inverse discovery: estimating unknown thermal properties from sparse temperature observations.

The current Day 1 work prepares a synthetic sensor dataset for inverse thermal diffusivity estimation. The dataset is generated using the existing manufactured analytical heat solution. It is not real turbine sensor or experimental data.

## 2. Week 3 objectives

The Week 3 inverse-discovery work aims to estimate unknown thermal diffusivity from temperature observations at fixed spatial sensor locations over time.

The initial preparation task is to:

- Review the existing forward PINN implementation.
- Preserve the existing forward training and optimization workflows.
- Generate sparse synthetic temperature observations.
- Add controlled Gaussian measurement noise.
- Validate the generated dataset before implementing inverse training.

## 3. Existing architecture and workflow

The existing forward PINN implementation remains separate from the new inverse-discovery workflow.

Relevant existing modules include:

- `scientific_ml/model.py`: defines the temperature prediction MLP.
- `scientific_ml/pinn_physics.py`: implements the heat-equation residual, analytical temperature solution, and physics-informed loss.
- `scientific_ml/collocation.py`: generates interior, initial, and boundary collocation points.
- `scientific_ml/train_pinn.py`: implements forward PINN training using a fixed thermal diffusivity.
- `scientific_ml/optimize_pinn.py`: performs additional optimization of the existing forward PINN.

The reviewed forward workflows use a known thermal diffusivity. They do not yet implement inverse parameter estimation.

The new sensor generator is implemented separately in `scientific_ml/generate_sensors.py`. The existing forward modules have not been replaced.

## 4. Governing heat equation

The benchmark uses the three-dimensional transient heat equation:

`T_t = alpha (T_xx + T_yy + T_zz)`

where:

- `T` is temperature.
- `t` is time.
- `alpha` is thermal diffusivity.
- `T_xx`, `T_yy`, and `T_zz` are second spatial derivatives.

Thermal diffusivity is related to material properties by:

`alpha = k / (rho cp)`

For synthetic observation generation, the existing analytical temperature solution is used:

`T = 300 + 500 exp(-3 alpha pi^2 t) sin(pi x) sin(pi y) sin(pi z)`

The simulation uses the project's default diffusivity (`DEFAULT_ALPHA`, configured as 0.01).

## 5. Sensor configuration and sampling

The new generator creates 50 fixed spatial sensor locations inside the normalized three-dimensional domain.

Each sensor is assigned one `(x, y, z)` coordinate. The same spatial position is reused for all observations belonging to that sensor.

The configuration is:

Parameter - Value
- Number of sensors - 50
- Time steps per sensor - 10 
- Total observations -  500 
- Spatial coordinate interval - [0.1, 0.9] 
- Observation time interval - [0.05, 1.0] 
- Measurement noise standard deviation - 2.0 K
- Random seed - 42 

Ten observation times are generated using evenly spaced values between 0.05 and 1.0.

The resulting dataset contains 50 sensor time series, with 10 observations per sensor.

## 6. Synthetic temperature observations and noise

For each sensor and observation time, the analytical solution is evaluated at the corresponding `(x, y, z, t)` coordinate.

Gaussian measurement noise is added to simulate imperfect sensor readings:

`T_measured = T_true + epsilon`

where:

`epsilon ~ Normal(0, 2^2)`

The random generator uses seed 42 to make the generated sensor locations and noise reproducible under the same code and environment.

The true diffusivity is used only to generate the synthetic observations. It is not included as a column in the generated training CSV.

## 7. Implementation

A new file was created:

`scientific_ml/generate_sensors.py`

The implementation:

1. Imports the analytical temperature function and default diffusivity from `pinn_physics.py`.
2. Initializes a seeded NumPy random generator.
3. Samples fixed three-dimensional sensor locations.
4. Generates observation times.
5. Evaluates the analytical temperature at every sensor-time pair.
6. Adds Gaussian measurement noise.
7. Saves the observations as a CSV file.

The output directory is created automatically if it does not already exist.

## 8. Dataset output structure

The generated dataset is saved at:

`scientific_ml/data/sensor_observations.csv`

The CSV contains six columns:

Column - Description
- `sensor_id` - Unique sensor identifier
- `x` - Sensor x-coordinate
- `y` - Sensor y-coordinate
- `z` - Sensor z-coordinate
- `t` - Observation time
- `temperature` - Noisy measured temperature in Kelvin

The file contains 500 data rows, excluding the header.

No true-alpha column or separate true-temperature column is included in the generated training dataset. The simulation parameter must remain unavailable to inverse training to avoid target leakage.

## 9. Execution and validation

The generator was executed from the repository root using:

`python -m scientific_ml.generate_sensors`

The terminal reported:

- Sensor dataset generated successfully.
- Number of sensors: 50.
- Time steps per sensor: 10.
- Total observations: 500.
- Measurement noise standard deviation: 2.0 K.

The CSV was then validated using NumPy.

The observed results were:

Validation - Result 

- Dataset shape - (500, 6) 
- Unique sensor IDs - 50 
- Unique time values - 10
- Missing values - 0
- Minimum measured temperature - 355.673573 K 
- Maximum measured temperature - 738.825703 K 

The dataset passed the reported structural checks.

These checks establish the expected dataset dimensions, sensor count, time count, and absence of missing numeric values. They do not yet establish successful inverse parameter recovery.

## 10. Inverse-discovery preparation

The generated sensor observations provide the measurement component required for the inverse PINN.

The planned inverse workflow will learn both:

- The neural network parameters representing the temperature field.
- The unknown thermal diffusivity parameter.

The inverse training objective is expected to combine sensor-data error with physics, initial-condition, and boundary-condition constraints.

A positive parameterization, such as Softplus applied to a trainable raw diffusivity value, is planned to ensure that the estimated diffusivity remains positive.

The inverse model and its training loop have not yet been implemented.

## 11. Current implementation status

Completed:

- Reviewed the existing forward PINN model, physics loss, collocation sampling, and training workflow.
- Inspected the existing forward optimization script.
- Created `generate_sensors.py`.
- Generated 50 fixed sensor locations.
- Generated 10 observations per sensor.
- Added Gaussian noise with a standard deviation of 2 K.
- Saved 500 observations to `sensor_observations.csv`.
- Validated the generated dataset structure.

Not yet completed:

- Learnable thermal diffusivity implementation.
- Inverse PINN architecture.
- Sensor-data loss integration.
- Inverse training and parameter recovery.
- Held-out sensor evaluation.

## 12. Known limitations

The current observations are synthetic and generated from the manufactured analytical solution. They are not measurements from a physical turbine blade or experimental sensor system.

The simulation uses a constant known diffusivity, normalized spatial coordinates, and normalized time.

Although the dataset passed structural validation, the ability to identify the true diffusivity under the selected sensor distribution and noise level has not yet been demonstrated.

No inverse training, convergence study, or parameter-recovery evaluation was performed during this task.

## 13. Next steps

1. Implement a separate inverse PINN module while preserving the existing forward implementation.
2. Introduce a trainable positive thermal diffusivity parameter.
3. Load the generated sensor observations.
4. Implement sensor-data, PDE, initial-condition, and boundary-condition losses.
5. Train the inverse model using sensor observations without exposing the true diffusivity.
6. Evaluate the estimated diffusivity against the known simulation value using held-out sensor observations.
7. Add automated tests and document actual training and evaluation results.
