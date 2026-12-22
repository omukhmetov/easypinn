"""Cold fluid flows around a hot pipe: velocity, pressure and temperature are computed."""

from pathlib import Path

from easypinn import FlowShape, make_flow_template

if not Path("pipe").exists():
    make_flow_template("pipe")

problem = FlowShape(
    "pipe/points.csv",
    "pipe/conditions.csv",
    viscosity=0.1,
    density=1,
    conductivity=0.1,
    heat_capacity=1,
)
problem.check()

# Settings go to both networks; heat={...} changes them for the temperature only.
result = problem.solve(neurons=32, lbfgs_steps=1800, heat={"lbfgs_steps": 2500})
result.plot()
print(result.at(x=2, y=0.5))
result.save_csv("answer.csv")
