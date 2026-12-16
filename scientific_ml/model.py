import torch 
import torch.nn as nn

class TemperaturePINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            #Layer input

            nn.Linear(4, 64),    #4 features -> 64 neurons
            nn.Tanh(),

            #hidden layer 2
            nn.Linear(64,64),
            nn.Tanh(),

            #hidden layer 3
            nn.Linear(64,64),
            nn.Tanh(),

            #hidden layer 4
            nn.Linear(64,64),
            nn.Tanh(),

            #output layer
            nn.Linear(64,1)     #64 neurons -> 1 Temperature

        )
    def forward(self, inputs):
        return self.network(inputs)

if __name__ == "__main__":
    model = TemperaturePINN()

    #Test with 5 sample input points

    sample_input = torch.rand(5,4)

    predictions = model(sample_input)

    print("AEROTWIN TEMPERATURE MODEL")
    print("INPUT SHAPE: ", sample_input.shape)
    print("OUTPUT SHAPE: ", predictions.shape)
    print("MODEL ARCHITECTURE: ")
    print(model)