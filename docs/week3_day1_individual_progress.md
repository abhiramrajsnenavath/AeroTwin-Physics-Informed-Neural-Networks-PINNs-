
# Week 3, Day 1: Individual Progress Report

## 1. Objective

The objective of this session was to begin Week 3 of AeroTwin, focusing on inverse thermal discovery using synthetic sensor observations.

## 2. Work Completed

- Reviewed the existing forward PINN architecture and its mathematical foundation.
- Studied the heat equation, analytical temperature solution, and physics-informed loss.
- Reviewed collocation point generation and the existing forward PINN training workflow.
- Inspected the existing PINN optimization implementation.
- Prepared a separate Week 3 development branch based on the team's latest main branch.

## 3. Synthetic Sensor Data Generation

Developed a sensor-data generation workflow on the Week 3 feature branch.

The generator creates:
- 50 fixed spatial sensor locations.
- 10 observation times per sensor.
- 500 total temperature observations.
- Gaussian measurement noise with a standard deviation of 2 K.

The synthetic temperatures are generated using the project's analytical heat equation solution.

## 4. Dataset Validation

The generated dataset was checked using NumPy.

- Validation - Result
- Dataset shape - (500, 6) 
- Unique sensors - 50
- Unique time values - 10 
- Missing values - 0
- Temperature range - 355.673573–738.825703 K

All reported structural validation checks passed.

## 5. Git Progress

The Week 3 implementation was committed and pushed to the personal GitHub remote on:

`feature/abhiram-week3`

Commit:

`395f04c`

Commit message:

`Week 3 Day 1: Generate synthetic sensor observations`

The commit contains the sensor generator, generated CSV dataset, and technical implementation documentation.

## 6. Concepts Learned

- Forward and inverse scientific machine learning problems.
- Fixed spatial sensor locations and time-series observations.
- Synthetic sensor-data generation.
- Gaussian measurement noise.
- Reproducible random sampling.
- The importance of preventing true physical parameter leakage during inverse training.

## 7. Current Status

Completed:
- Existing forward PINN code review.
- Synthetic sensor-data generator.
- Generation of 500 sensor observations.
- Dataset structural validation.
- Week 3 technical documentation.
- Git commit and push on the Week 3 feature branch.

Pending:
- Learnable thermal diffusivity implementation.
- Inverse PINN architecture.
- Sensor-data loss integration.
- Inverse model training and parameter recovery.

## 8. Next Session

Begin implementing the inverse PINN architecture with a trainable positive thermal diffusivity parameter.

The inverse model will use sensor observations and physics-based constraints to estimate the unknown thermal diffusivity.
