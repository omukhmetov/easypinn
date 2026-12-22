"""Creates two CSV files with a block that has a hole, then computes its temperature."""

from pathlib import Path

from easypinn import PoissonShape, make_template

if not Path("block").exists():
    make_template("block", dimensions=3)

problem = PoissonShape("block/points.csv", "block/conditions.csv", source=0, conductivity=50)
problem.check()

result = problem.solve()
result.plot()
result.save_csv("block/temperature.csv")
