
# Week 3, Day 2: Inverse PINN Design

## 1. Objective

The objective of this session is to understand the inverse Physics-Informed Neural Network approach for estimating unknown thermal diffusivity using temperature sensor observations.

## 2. Forward vs Inverse PINN

The existing forward PINN uses a known thermal diffusivity value to predict temperature.

The inverse PINN will use measured temperature observations to estimate the unknown thermal diffusivity while learning the temperature field.

## 3. Governing Equation

The heat conduction equation is:

dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

Here, alpha represents thermal diffusivity.

## 4. Inverse Model Objective

The inverse model will learn:
- Neural network parameters for temperature prediction.
- A trainable positive thermal diffusivity parameter.

The planned total loss is:

L_total = L_sensor + L_PDE + L_IC + L_BC

These terms represent sensor-data, physics, initial-condition and boundary-condition losses.

## 5. Data Availability

Synthetic sensor observations were generated during Week 3 Day 1.

The dataset contains:
- 50 sensor locations.
- 10 time observations per sensor.
- 500 total observations.
- Gaussian measurement noise with a standard deviation of 2 K.

## 6. Implementation Plan

1. Create a separate inverse PINN module.
2. Introduce a trainable positive diffusivity parameter.
3. Load the generated sensor observations.
4. Implement the combined inverse loss.
5. Train and evaluate the estimated diffusivity.
6. Add automated tests.

## 7. Current Status

This document records the inverse PINN design and implementation plan. The inverse training implementation and parameter-recovery validation are not yet completed.