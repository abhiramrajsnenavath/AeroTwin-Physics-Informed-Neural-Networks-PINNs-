import os

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np
import torch


#Thermal diffusivity
alpha = 0.01

print("DeepXDE PINN ENVIRNMENT READY ")
print("Backend: ", dde.backend.backend_name)
print("THERMAL DIFFUSIVITY: ", alpha)

#define 3d spatial dimensions

x_domain = dde.geometry.Interval(0,1)
y_domain = dde.geometry.Interval(0,1)
z_domain = dde.geometry.Interval(0,1)

#combination
spatial_domain = dde.geometry.Cuboid(
    [0, 0, 0],
    [1,1,1]
)

#define time domain
time_domain = dde.geometry.TimeDomain(0,1)

#combine space and time
geometry = dde.geometry.GeometryXTime(
    spatial_domain,
    time_domain
    )

print("3D SPATIAL GEOMETRY CREATED")
print("TIME DOMAIN CREATED")
print("SPACE-TIME DOMAIN CREATED")

#DEFINE HEAT CONDUCTION PDE

def heat_equation(inputs, temperature):

    dT_dt = dde.grad.jacobian(
        temperature, inputs, i=0, j=3
    )

    d2T_dx2 = dde.grad.hessian(
        temperature, inputs, component=0, i=0, j=0
    )

    d2T_dy2 = dde.grad.hessian(
        temperature, inputs, component=0, i=1, j=1
    )

    d2T_dz2 = dde.grad.hessian(
        temperature, inputs, component=0, i=2, j=2
    )

    laplacian = d2T_dx2 + d2T_dy2 + d2T_dz2

    return dT_dt - alpha * laplacian

print("HEAT EQUATION PDE DEFINED")

# Normalized initial temperature
def initial_temperature(inputs):

    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    z = inputs[:, 2:3]

    temperature = (
        np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    return temperature

# Normalized boundary temperature
def boundary_temperature(inputs):
    return np.zeros((len(inputs), 1))


# Boundary condition
boundary_condition = dde.icbc.DirichletBC(
    geometry,
    boundary_temperature,
    lambda inputs, on_boundary: on_boundary
)

# Initial condition
initial_condition = dde.icbc.IC(
    geometry,
    initial_temperature,
    lambda inputs, on_initial: on_initial
)

print("BOUNDARY CONDITION CREATED")
print("INITIAL CONDITION CREATED")

# Define training data
data = dde.data.TimePDE(
    geometry,
    heat_equation,
    [boundary_condition, initial_condition],
    num_domain=2000,
    num_boundary=500,
    num_initial=500
)

print("TRAINING DATA CREATED")
print("Interior points:", 2000)
print("Boundary points:", 500)
print("Initial points:", 500)

# Define PINN neural network
net = dde.nn.FNN(
    [4, 64, 64, 64, 64, 1],
    "tanh",
    "Glorot normal"
)

print("PINN NEURAL NETWORK CREATED")
print("Input neurons: 4")
print("Hidden layers: 4")
print("Neurons per hidden layer: 64")
print("Output neurons: 1")

# Create DeepXDE model
model = dde.Model(data, net)

# Compile the PINN
model.compile(
    "adam",
    lr=0.001,
    loss_weights=[1, 10, 10]
)

print("PINN MODEL COMPILED SUCCESSFULLY")
print("Optimizer: Adam")
print("Learning rate: 0.001")

# Train the PINN
print("\nSTARTING PINN TRAINING")

losshistory, train_state = model.train(
    iterations=10000,
    display_every=1000
)

print("\nPINN TRAINING COMPLETED")

# Save trained PINN model
save_path = "scientific_ml/outputs/pinn_temperature_model"

model.save(save_path)

print("PINN MODEL SAVED SUCCESSFULLY")
print("SAVE PATH:", save_path)