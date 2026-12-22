from easypinn import Wave1D

problem = Wave1D(
    length=1,
    speed=1,
    left=0,
    right=0,
    initial="sin(pi*x)",
    initial_velocity=0,
    time=2,
)
result = problem.solve()
result.animate()
