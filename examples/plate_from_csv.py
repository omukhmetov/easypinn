from pathlib import Path

from easypinn import Flux, Geometry, PoissonShape

shape = Geometry(Path(__file__).with_name("plate_with_hole.csv"))
print(shape)
shape.plot()

problem = PoissonShape(
    geometry=shape,
    source=0,
    boundary={
        "hole": 100,
        "left": 20,
        "right": 20,
        "top": Flux(0),
        "bottom": Flux(0),
    },
)
result = problem.solve()
result.plot()
result.save_csv("temperature.csv")
