from easypinn import Poisson2D

problem = Poisson2D(
    width=1,
    height=1,
    source=1,
    edges=0,
)
result = problem.solve()
result.plot()
