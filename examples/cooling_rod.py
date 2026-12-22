from easypinn import Heat1D

problem = Heat1D(
    length=1,
    diffusivity=0.4,
    left=0,
    right=0,
    initial="sin(pi*x)",
    time=0.5,
)
result = problem.solve()
result.plot()
