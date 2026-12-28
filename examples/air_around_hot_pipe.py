"""Air in a closed box moves by itself around a hot pipe: natural convection."""

from pathlib import Path

from easypinn import FlowShape, make_convection_template

if not Path("box").exists():
    make_convection_template("box")

# The numbers of air. expansion makes warm air rise.
problem = FlowShape(
    "box/points.csv",
    "box/conditions.csv",
    viscosity=1.8e-5,
    density=1.2,
    conductivity=0.026,
    heat_capacity=1005,
    expansion=0.0032,
)
problem.check()

result = problem.solve("fast")
result.plot(units=True)
print(result.at(x=0.01, y=0.017))
result.save_csv("answer.csv")
