import numpy as np
from pathlib import Path

from analytical_solution import temperature_field

def generate_dataset(samples = 12000, seed = 42):
    
    #random number generation
    rng = np.random.default_rng(seed)

    #x,y,z,t value generator
    inputs = rng.uniform(
        0.0, 1.0, size=(samples,4)
    ).astype(np.float32)

    x = inputs[:, 0]
    y = inputs[:, 1]
    z = inputs[:, 2]
    t = inputs[:, 3]

    #calculating temp
    temps = temperature_field(x, y, z, t)

    #convert temp into float32
    temps = temps.astype(np.float32)

    #combining dataset inputs and temperature in one place
    dataset = np.column_stack(
        (inputs, temps)
    ).astype(np.float32)

    return dataset

if __name__== "__main__":
        dataset = generate_dataset()

        output_dir = Path("data")
        output_dir.mkdir(exist_ok=True)

        output_file = output_dir /"synthetic_temp.csv"

        np.savetxt(
            output_file,
            dataset,
            delimiter=",",
            header="x,y,z,t,temperature",
            comments="",
            fmt="%.6f"
        )

        print("DATASET GENERATION COMPLETED")
        print("DATASET SHAPE: ", dataset.shape)
        print("DATATYPE: ", dataset.dtype)
        print("SAVED TO: ", output_file)
        