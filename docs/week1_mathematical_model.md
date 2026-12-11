# Week 1 Mathematical Model

## Heat Conduction

Heat conduction describes energy transfer through a material in response to temperature gradients. For a homogeneous isotropic solid with constant density ρ, specific heat capacity cp, conductivity k, and internal volumetric generation Q, conservation of energy gives:

`ρ cp ∂T/∂t = k (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²) + Q`.

The proposed mathematical model sets Q=0 and defines thermal diffusivity `α = k/(ρ cp)`, yielding:

`∂T/∂t = α ∇²T`.

The domain is the normalized unit cube `[0,1]³` and normalized time `[0,1]`. Properties are constant and material behavior is homogeneous and isotropic.

## Analytical Solution

For zero-source diffusion, a separated spatial eigenfunction `sin(πx) sin(πy) sin(πz)` has Laplacian eigenvalue `−3π²`.

Its time factor therefore solves:

`A'(t)=−3απ²A(t)`

So:

`A(t)=A(0) exp(−3απ²t)`.

Adding a uniform 300 K offset and choosing an initial amplitude of 500 K gives:

`T(x,y,z,t)=300 + 500 exp(−3απ²t) sin(πx) sin(πy) sin(πz)`

Where α=0.01.

The function satisfies the PDE for the excess temperature above the constant 300 K background. It implies zero excess temperature on the cube faces.

## Planned Synthetic Data Generation

The analytical temperature field will be used to generate a reproducible synthetic dataset.

The proposed dataset specifications are:

- Total samples: 12,000
- Sampling method: Seeded uniform random sampling
- Data type: float32
- Input features: x, y, z, t
- Input domain: [0,1]⁴
- Target variable: Temperature in Kelvin

The dataset will serve as a mathematical benchmark rather than actual turbine sensor data or CFD simulation results.

## Planned Neural Network Architecture

The proposed supervised baseline will use a fully connected multilayer perceptron (MLP) implemented using PyTorch.

The planned architecture includes:

- Four input features: x, y, z, t
- Four hidden layers
- 64 neurons per hidden layer
- Tanh activation function
- One scalar temperature output
- Mean Squared Error (MSE) loss

The proposed class name is `TemperaturePINN`.

The initial supervised model will not include a physics-informed loss. PDE residuals and boundary/initial-condition penalties are planned for later development.

A PINN typically incorporates governing-equation residuals and relevant initial or boundary constraints into its loss, often using automatic differentiation.

Inverse parameter estimation, DeepXDE, and GPU-specific optimization are outside the initial Week 1 scope.

## Assumptions and Limitations

- Constant material properties.
- No internal heat generation.
- Homogeneous and isotropic material.
- A normalized unit cube rather than actual turbine blade geometry.
- Normalized time with no conversion to seconds.
- The analytical field is not calibrated to physical turbine operating conditions.
- No convection, radiation, contact resistance, phase change, varying material properties, or sensor noise is modeled.
- A supervised MLP does not automatically satisfy the governing PDE.
- The planned dashboard will initially serve as a visualization prototype.

## Development Status

Day 1 focuses on establishing the mathematical foundation, defining the analytical temperature field, documenting assumptions, and planning the dataset and neural network architecture.

Dataset generation, model implementation, training, evaluation, and frontend development are subsequent development tasks.
