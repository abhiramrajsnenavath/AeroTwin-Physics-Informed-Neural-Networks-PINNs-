import torch 

alpha = 0.01

inputs =   torch.tensor(
    [2.0, 3.0, 4.0, 5.0],
    requires_grad = True
)

x,y,z,t = inputs

T = x**2+y**2+z**2+t**2

#first derivative

first_derivative = torch.autograd.grad(
    T, 
    inputs, 
    create_graph=True
    )[0]
    
#second spatial derivative

second_x = torch.autograd.grad(
    first_derivative[0], 
    inputs, 
    create_graph=True
    )[0][0]

second_y = torch.autograd.grad(
    first_derivative[1], 
    inputs, 
    create_graph=True
    )[0][1]

second_z = torch.autograd.grad(
    first_derivative[2], 
    inputs, 
    create_graph=True
    )[0][2]

#laplacian

laplacian = second_x + second_y + second_z 

#PDE residuals
pde_residual = first_derivative[3] - alpha * laplacian

print("Temperature: ", T.item())
print("Time derivative: ", first_derivative[3].item())
print("Laplacian: ", laplacian.item())
print("PDE residual: ", pde_residual.item())