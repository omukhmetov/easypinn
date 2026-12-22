"""Finds the conductivity of a plate from twelve measured temperatures. The true value is 50."""

from pathlib import Path

from easypinn import PoissonShape, make_sensor_template

if not Path("plate").exists():
    make_sensor_template("plate")

problem = PoissonShape("plate/points.csv", "plate/conditions.csv", conductivity="?", sensors="plate/sensors.csv")
result = problem.solve()
print(f"conductivity = {result.found:.3g}, possible error {result.margin:.2g}")
result.plot()
