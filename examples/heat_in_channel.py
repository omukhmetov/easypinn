"""Water-like fluid flows between hot walls. Its velocity is given as a formula."""

from pathlib import Path

from easypinn import PoissonShape, make_channel_template

if not Path("channel").exists():
    make_channel_template("channel")

problem = PoissonShape(
    "channel/points.csv",
    "channel/conditions.csv",
    velocity=("0.015*(1-4*y^2)", 0),
    density=1000,
    heat_capacity=1,
    conductivity=1,
)
problem.check()

# The network is set by hand here; leave a setting out to use the usual value.
result = problem.solve(layers=3, neurons=32, lbfgs_steps=3000, activation="tanh", outline_weight=30)
result.plot()
