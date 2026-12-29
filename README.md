# easypinn

Heat transfer and fluid flow computed with neural networks (PINNs): on a page without code, or in a few lines of Python. You do not need to know anything about neural networks.

## Without code: a page in the browser

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer.
2. Unpack the archive and double-click `start-windows.bat` (Windows) or `start-mac.command` (Mac).
   On Linux: `python3 start.py`. The first run downloads the libraries it needs and takes a few minutes.
   With an NVIDIA graphics card on Windows start `start-windows-nvidia.bat` once, see [Graphics card](#graphics-card).
3. A page opens in the browser. Choose the task, load `points.csv`, set the conditions and properties, and press "Calculate".

You can choose the conditions right on the page, so the file `conditions.csv` is optional. The button "Open a ready example" fills in everything.
The steps are on the left: task, shape, conditions, properties. A finished step has a check mark and a short summary under its name.
You can leave the sensors, the points inside the shape and the neural network alone. The picture is on the right: the shape, the training points, the result or the course of the training,
with an error scale under the result: green up to 1%, yellow up to 5%, then red.
Everything is computed on your computer, and your files are not sent anywhere.

All numbers on the page are in SI units: coordinates in meters, speed in m/s, temperature in °C. The unit is shown next to every field,
on the pictures and on the scales. If your shape is drawn in millimeters, divide the coordinates in the file by 1000.

After the calculation you can change how the result is shown without computing it again: a smooth map, colored bands, contour lines with numbers,
arrows, streamlines, a graph along a line or a wall. A 3D shape can be turned with the mouse, and its cut can be moved.
Under "Colors and scale" you choose the colors (there is a rainbow, as in Ansys), the limits of the scale, and whether the mesh is shown.

While the calculation runs, the tab "Convergence" shows live how the loss and the residuals go down. It stays there afterwards,
also if you press "Stop"; see [How the training went](#how-the-training-went).

If the library is already installed, the command `python -m easypinn` opens the page.

The page is in English and Russian; the switch is at the top.

## With code

| Task | Class | Equation |
| --- | --- | --- |
| Heating and cooling of a rod | `Heat1D` | u_t = diffusivity · u_xx |
| Steady temperature of a plate | `Poisson2D` | −conductivity · (u_xx + u_yy) = source |
| The same on any shape from a CSV file, flat or 3D | `PoissonShape` | −conductivity · (u_xx + u_yy + u_zz) = source |
| How such a shape heats up and cools down | `PoissonShape` with `time` | density · heat_capacity · u_t = conductivity · (u_xx + u_yy + u_zz) + source |
| Fluid flow and the heat in it, on any shape from a CSV file, flat or 3D | `FlowShape` | the Navier–Stokes equations |
| Warm fluid that rises by itself (natural convection), flat or 3D | `FlowShape` with `expansion` | the same with the lift of warm fluid |
| How a flow starts and changes, with heat or without, also when warm fluid rises by itself, flat or 3D | `FlowShape` with `time` | the same with density · ∂u/∂t |

## Your own shape: two CSV files

A ready example of the files, which you can replace with your own data:

```python
from easypinn import PoissonShape, make_template

make_template("block", dimensions=3)   # or dimensions=2 for a flat shape

problem = PoissonShape("block/points.csv", "block/conditions.csv", source=0, conductivity=50)
problem.check()                        # show the groups and conditions before computing

result = problem.solve()
result.plot()                          # the shape from outside and a cut; choose the cut with plot(z=0.25)
result.at(x=1.2, y=0.5, z=0.25)
result.save_csv("answer.csv")
```

**points.csv** is the shape. Points on the outline have the name of their group; for points inside, the group is empty. Without a column `z` the shape is flat.

```
x,y,z,group
0,0,0,left
0.58,0.5,0.1,hole
0.31,0.4,0.2,
```

**conditions.csv** has one line for each group:

```
group,type,value
hole,temperature,100
left,temperature,20+5*z
top,flux,500
bottom,insulated,
```

- `temperature`: the temperature, a number or a formula with coordinates.
- `flux`: heat that enters through the surface. `insulated`: no heat passes.
- `Geometry("points.csv").save_conditions("conditions.csv")` makes an empty table of conditions for the groups in your file.
- You can also give the conditions in code: `PoissonShape("points.csv", {"hole": 100, "top": Flux(500)})`.
- Files from Excel with semicolons and decimal commas are read as they are.

For the shape to be recognized correctly:

- Neighboring points of the outline must be closer to each other than to the opposite wall. Thin places need more points.
- A 3D shape needs points inside, or columns `nx, ny, nz` with the outward direction at the points of the surface.
- A point on an edge may be written twice, once for each group.
- A curved surface is treated as flat faces between the points, so more points give a more accurate answer.

## Heating and cooling over time

Without `time` the library finds the steady temperature, the one that is left after a long wait. Give `time` and `initial`, and it finds
how the part gets there. `density` and `heat_capacity` tell how much heat the material stores. A steel plate with a hot hole for one hour:

```python
from easypinn import PoissonShape, make_template

make_template("part", dimensions=2)

problem = PoissonShape("part/points.csv", "part/conditions.csv", conductivity=50, density=7800, heat_capacity=480,
                       time=3600, initial=20)
result = problem.solve()

result.at(1.2, 0.5, t=600)             # the temperature after 10 minutes; without t at the end
result.time_until(40, 1.2, 0.5)        # when it first reaches 40 degrees there, None if never
result.plot(t=600)                     # a picture of one moment, any kind of picture
result.plot_over_time([(1.2, 0.5)])    # a graph over time, for one place or several
result.animate("heating.gif")          # the whole hour as a short film
result.save_csv("answer.csv")          # 11 moments; t=600 saves one
```

On the page choose "Over time" in the step with the material, or press "Example: a plate heats up for an hour". Under the picture there is a slider for the
moment.

- `initial` is a number, or a formula like `"20 + 5*x"`. `time` is in seconds if the other numbers are in SI units.
- The temperatures and fluxes from `conditions.csv` act from the first moment on. If the outline has another
  temperature than the part at the start, the jump is real: heat enters very fast at first.
- A shape on which only fluxes are given is allowed here, because the start fixes the level of the temperature.
- One network sees the place and the logarithm of time, and gets a textbook hint: how heat enters a thick wall. The balance of heat
  is checked at 16 moments together in a flat shape and at 10 in a solid; `moments=24` changes that. Each needs at least 10 points.
- The start holds exactly, so it has no weight among the settings.
- It works with a given `velocity` too, see the next section. The velocity itself does not change with time.
- What works over time: solids, heat in a given flow, and [flows](#a-flow-that-changes-with-time) with `FlowShape`, warm fluid that rises by itself
  included, all of them flat and 3D.
- With `sensors` an unknown number is found over time too, see [below](#finding-a-number-from-measurements-over-time).

### Conditions that change with time

A temperature or a flux on the outline and the heat source may change. In `conditions.csv`, on the page and in Python write

```
20; 600: 100; 1200: 20
```

for a value that is 20 at first, 100 from second 600 on, and 20 again from second 1200 on: a heater that runs for ten minutes. In Python
`{0: 20, 600: 100, 1200: 20}` means the same. A formula with the time `t` in seconds works as well, for example `20 + 10*sin(2*pi*t/86400)` for
day and night, also as one of the values between the semicolons.

Whenever something changes at once, a new stage begins with a network of its own, which starts from what the last one has found. A long
swing up and down is cut into stages too. So the calculation takes as many times longer as there are stages, at most 20.

## Heat in a flow

If a moving liquid or gas fills the shape, give its velocity: one formula or number for each axis.
This is for a velocity that is known beforehand. If it is not, `FlowShape` finds it, see below.

```python
from easypinn import PoissonShape, make_channel_template

make_channel_template("channel")   # a channel with hot walls

problem = PoissonShape("channel/points.csv", "channel/conditions.csv",
                       velocity=("0.015*(1-4*y^2)", 0),
                       density=1000, heat_capacity=1, conductivity=1)
```

In `conditions.csv` write the type `inlet` and a temperature for the inlet, and `outlet` without a value for the outlet.
The equation is density · heat_capacity · (velocity · grad u) − conductivity · Δu = source.

With `time` and `initial` it shows how the fluid warms up, or how a warm front moves through the channel. The rest is as in
[Heating and cooling over time](#heating-and-cooling-over-time):

```python
problem = PoissonShape("channel/points.csv", "channel/conditions.csv", velocity=("0.015*(1-4*y^2)", 0),
                       density=1000, heat_capacity=1, conductivity=1, time=600, initial=20)
```

## Finding an unknown number from sensors

If the thermal conductivity or a heat flux is unknown but you have measured temperatures, write `?` in place of the number:

```python
from easypinn import PoissonShape, make_sensor_template

make_sensor_template("plate")          # points.csv, conditions.csv and sensors.csv

problem = PoissonShape("plate/points.csv", "plate/conditions.csv",
                       conductivity="?", sensors="plate/sensors.csv")
result = problem.solve()
result.found                           # the number that was found
result.margin                          # its possible error because of the scatter of the sensors
```

**sensors.csv** has the columns `x,y,temperature` (and `z` for a 3D shape), one line for each sensor. An unknown flux
is marked in `conditions.csv`: `hole,flux,?`. The page works the same way: write `?` in the field and press "Load sensors.csv".

- Only one number can be found at a time.
- The conductivity can be found only if a heat flux, a source or the velocity of the flow is known. When the outline has only
  temperatures, the answer does not depend on the conductivity, and the library says so.
- Use at least 3 sensors, better 10. Put them where heat passes.
- The number found is compared with a usual method. In our checks the error was up to 2%, and 2–3% with noisy sensors.

### Finding a number from measurements over time

If the temperatures were measured while the part heated up or cooled down, add a column `t` to `sensors.csv`, the moment of each measurement in seconds,
and give `time` and `initial`:

```python
make_sensor_template("record", over_time=True)

problem = PoissonShape("record/points.csv", "record/conditions.csv", conductivity="?", density=7800, heat_capacity=480,
                       sensors="record/sensors.csv", time=3600, initial=20)
result = problem.solve()
result.found                           # the conductivity
result.at(1.2, 0.5, t=600)
```

- It works for flat and 3D shapes, with a given `velocity` and with conditions that change with time. On the page load a `sensors.csv` with a column `t`,
  or choose "Over time" and press "Open an example with sensors".
- One sensor that measured at several moments may be enough. The conductivity can be found even if only temperatures are given on the outline: how fast
  the part heats up tells it. In the steady state that is impossible.
- A usual method gives the first guess. A network is trained for it, and what the sensors say against its answer corrects the number; then a second network is trained
  for the corrected number. So it takes one and a half times as long as without sensors. The settings are those of a shape over time.
- Plate with a hot hole, sensors that are off by about 0.2 degrees, `fast` mode: a conductivity of 50 was found as 50.1, a flux of 8000 as 8030.

### Finding a number in a computed flow

`FlowShape` takes `sensors` too. The flow is computed, not given, and the conductivity of the fluid or the heat flux through one group is found from
temperatures that were measured in it:

```python
from easypinn import FlowShape, make_sensor_template

make_sensor_template("pipe", flow=True)

problem = FlowShape("pipe/points.csv", "pipe/conditions.csv", viscosity=0.05, density=1, heat_capacity=1,
                    conductivity="?", sensors="pipe/sensors.csv")
result = problem.solve()
result.found
```

- It works for flat and 3D flows, in the steady state and over time (then `sensors.csv` needs a column `t`), and for warm fluid that rises by itself.
  On the page tick the heat in "Flow and heat", load `sensors.csv` or press "Open an example with sensors".
- The way is that of a search over time: a usual method gives the first guess, and two networks correct it. A flow that does not depend on the
  temperature is trained only once; with `expansion` everything is trained twice.
- The viscosity and the speed of the flow cannot be the unknown number.

What was found in `fast` mode, with sensors that are off at random by about 0.3 degrees:

| Case | True | Usual method | Found |
| --- | --- | --- | --- |
| Conductivity, flat channel with a hot wall, 5 sensors | 0.05 | 0.0505 | 0.05047 |
| Heat flux, the same channel, 5 sensors | 7 | 7.03 | 7.01 |
| Conductivity, flat channel over time, 5 sensors at 4 moments | 0.05 | 0.0502 | 0.0502 |
| Conductivity, warm fluid that rises in a square, 5 sensors | 0.03 | 0.0294 | 0.0292 |
| Conductivity, 3D channel with hot walls, 4 sensors | 0.05 | 0.0501 | 0.0496 |
| Conductivity, warm fluid that rises in a cube, 5 sensors | 0.03 | 0.0292 | 0.0292 |
| Conductivity, 3D channel over time, 4 sensors at 4 moments | 0.05 | 0.0500 | 0.0499 |

In the 3D channel the temperature of the `fast` network is about 2.5% off, and the result says so. A steady search took 1 to 3 minutes,
the flat one over time 16 minutes, the 3D one over time 38 minutes, on one core of a busy processor.

## The flow itself, with heat

`FlowShape` finds the velocity, the pressure and, if temperatures are given, the temperature of the fluid. The shape may be flat or 3D.

```python
from easypinn import FlowShape, make_flow_template

make_flow_template("pipe")             # a channel with a hot pipe across it

problem = FlowShape("pipe/points.csv", "pipe/conditions.csv",
                    viscosity=0.1, density=1, conductivity=0.1, heat_capacity=1)
problem.check()                        # groups, conditions and the Reynolds number

result = problem.solve()
result.plot()                          # speed and temperature; plot(what="pressure") for the pressure
result.at(x=2, y=0.5)                  # all quantities at one point
result.save_csv("answer.csv")
```

In `conditions.csv` a group may have two lines, one for the motion and one for the heat:

```
group,type,value
inlet,speed,6*y*(1-y)
inlet,temperature,20
walls,wall,
walls,insulated,
pipe,temperature,80
outlet,outlet,
```

- `speed`: how fast the fluid flows in through the group. `outlet`: here it flows out.
- `wall`: a wall at rest. A group without a condition for the motion is a wall too.
- `velocity_x`, `velocity_y` (and `velocity_z` in 3D): the velocity of a moving wall.
- Heat: `temperature`, `flux` or `insulated`. Without these lines only the flow is computed.
- In a flat shape a wall with a given temperature keeps it up to its end, also if the last point, in the corner, is in the group of the outlet.

Use one system of units for all quantities, for example SI. By default the temperature does not affect the flow;
for warm fluid that rises see [Warm fluid that rises by itself](#warm-fluid-that-rises-by-itself). With heat, a calculation takes about 4 minutes on four cores, and about 35 seconds in `fast` mode.

### A flow in 3D

Everything is the same, only `points.csv` has a column `z`. A ready example is a hot ball in a square channel:

```python
make_flow_template("ball", dimensions=3)

problem = FlowShape("ball/points.csv", "ball/conditions.csv",
                    viscosity=0.05, density=1, conductivity=0.05, heat_capacity=1)
result = problem.solve("fast")
result.plot(what="speed", y=0.5)       # a cut through the ball
result.at(x=1.5, y=0.5, z=0.5)
```

On the page it opens with the button "3D example" of the task "Flow and heat". With heat a calculation takes about 4.5 minutes on four cores,
and about 2 minutes in `fast` mode. The check on a fine mesh needs about 3 GB of memory, more for a fast flow.

### Warm fluid that rises by itself

Warm air or water is lighter, so it rises even when nothing blows or pumps (natural convection). Give the thermal expansion coefficient of the
fluid, `expansion`, in 1/K, and the heat itself sets the fluid in motion. A ready example is a hot pipe in a closed box 2 x 2 cm with cool air:

```python
from easypinn import FlowShape, make_convection_template

make_convection_template("box")

problem = FlowShape("box/points.csv", "box/conditions.csv", viscosity=1.8e-5, density=1.2,
                    conductivity=0.026, heat_capacity=1005, expansion=0.0032)
problem.check()                        # groups, conditions and the Rayleigh number
result = problem.solve()
result.plot(view="streams")
```

On the page choose the task "Flow and heat" and tick "Warm fluid rises by itself", or press "Example: hot pipe in a box" (for a 3D shape "Example: hot ball in a box",
in Python `make_convection_template("box", dimensions=3)`).

- Gravity points down, against `y` in a flat shape and against `z` in a 3D one. `gravity=9.81` can be changed.
- The type `outlet` is an opening here: fluid may leave there or come in from outside, straight and with the temperature outside.
  That is the given temperature of the opening or of the entering fluid; `outside_temperature=20` sets it by hand.
- A speed at an inlet or a moving wall can be combined with the rising.
- The density changes only in the lift (Boussinesq approximation). That is good for differences up to about 30 degrees in air and a few degrees in water.
- One network finds the velocity, the pressure and the temperature together, so there is no `heat={...}` here. It takes 1.5 times the usual
  number of Newton steps, above a Rayleigh number of 50,000 2.5 times; in 3D 2.4 and 3.2 times.
- Fluid heated from below can turn one way or the other, and both are right. The answer is compared with the flow that the network has
  found, if the usual method confirms that such a flow exists and lasts; the result then says that another flow is possible too.
- It works for flat and 3D shapes, in the steady state and with `time`.

The Rayleigh number tells how strongly the fluid rises. It grows with the third power of the height: the example has 23,000, while the same
30 degrees in a box of 20 cm give 23 million. Such a flow is often not steady, and the library is not made for it: from about a million
expect larger errors, see [the table](#what-was-checked-for-warm-fluid-that-rises).

### A flow that changes with time

Give `time`, and the library finds how the flow sets out from rest and changes, up to that moment. With temperatures it needs `initial` too, the
temperature of the fluid at the start. It works for a flow alone and a flow with heat, flat and 3D, and for warm fluid that rises by itself.

```python
problem = FlowShape("pipe/points.csv", "pipe/conditions.csv", viscosity=0.1, density=1,
                    conductivity=0.1, heat_capacity=1, time=4, initial=20)
result = problem.solve("fast")

result.at(2, 0.5, t=1)                                  # all quantities at one point and moment; without t at the end
result.plot(t=1)                                        # any kind of picture of one moment
result.plot_over_time([(2, 0.5)], what="temperature")   # or "speed", "pressure", "velocity_x" and so on
result.time_until(40, 2, 0.5)                           # when the temperature first reaches 40 there; what="speed" for the speed
result.animate("flow.gif", what="speed")
result.save_csv("answer.csv")                           # 11 moments; t=1 saves one
```

On the page choose "Over time" in the step with the properties of the fluid, or press "Example: a flow sets out around a hot pipe".
With a 3D shape the example is a flow that sets out around a hot ball.

- The fluid is at rest at first. Speeds, temperatures and fluxes on the outline may change with time, written as in
  [Conditions that change with time](#conditions-that-change-with-time): `inlet,speed,0: 6*y*(1-y); 2: 0` turns the flow off after two seconds.
- A fluid cannot change its speed in no time: that would take an infinite pressure. So whatever changes at once, at the start too, changes smoothly over a
  short start-up time, in the network and in the reference calculation alike. It is the time the fluid needs to cross the width of the shape, but at
  most a tenth of `time`; the result names it. `starts_in=0.05` sets it by hand, in seconds.
- The time is cut into stages, each about as long as the fluid needs to cross one and a half widths, at most 20. In each stage a network gives the flow at 4 moments (3 in a 3D shape)
  at once (`moments`), and between them it follows a smooth curve. Each stage begins exactly where the last one ended. If the time is long compared with
  that, a steady calculation tells more for less work. After a sudden change the first stages are shorter and then grow. In 3D the very first one
  gets twice as many Newton steps.
- With heat each stage has a second network for the temperature, as in a steady flow. Warm fluid that rises needs only one for both.
- The swinging of a flow behind an obstacle builds up slowly from rest, often over more than the 20 stages that are possible. It has not been checked yet.

## Kinds of pictures

`plot()` of `PoissonShape` and `FlowShape` can do the same as the page:

```python
result.plot(view="bands", what="pressure", colors="turbo", levels=12)   # colored bands
result.plot(view="lines", what="temperature")                           # contour lines with numbers
result.plot(view="streams")                                             # streamlines
result.plot(view="line", start=(0, 0.5), end=(4, 0.5), what="speed")    # a graph along a line
result.plot(view="wall", group="pipe", what="pressure")                 # a graph along a wall
```

| Parameter | What it is |
| --- | --- |
| `view` | `"map"`, `"bands"`, `"lines"`, `"arrows"`, `"streams"`, `"line"`, `"wall"` |
| `what` | `"temperature"`, `"heat_flux"`; for a flow also `"speed"`, `"pressure"`, `"velocity_x"`, `"velocity_y"`, `"velocity_z"` (in 3D), `"vorticity"` |
| `colors`, `levels`, `low`, `high` | the colors (`"viridis"`, `"turbo"`, `"coolwarm"`, `"gray"`), the number of bands or lines, the limits of the scale |
| `points=True`, `units=True` | show the points and the mesh; write SI units |
| `x`, `y` or `z`; `turn`, `tilt` | where a 3D shape is cut, and from which side it is seen |

Arrows, streamlines and the graph along a wall exist only for flat shapes. The heat flux and the vorticity come from
derivatives of the answer and are not compared with the reference calculation; the picture itself says so.

## How the training went

```python
result.plot_convergence()                       # the graph; save="convergence.png" writes it to a file
result.save_convergence("convergence.csv")      # the numbers of every step
result.history["temperature"].loss              # the same in Python; for a flow also result.history["flow"]
```

The graph works for every kind of problem and is the same as the tab "Convergence" on the page. For each network it has two parts:

- **Loss** is the one number that the training makes smaller: all misses together, squared, each with its weight.
- **Residuals** tell how far each condition by itself still is from being met: the balance of heat or of forces, the temperature or speed on
  the outline, the heat flux, the sensors, the fluid through the outline, the outlet. They are compared with the usual size of the numbers in
  the problem and have no units. For the rod and the plate the conditions on the edges hold exactly, so only the balance of heat is left.

The scale is logarithmic. Vertical lines show where one stage of the training ends and the next begins. For a flow, small jumps up
are normal: every 5 steps the network gets new points, and during the "gentle start" the movement of the fluid is switched on little by little.

A small loss does not prove that the answer is right. That is what the comparison with the reference calculation is for.

## Points inside the shape

The neural network learns to satisfy the equation at the training points. You can change their number and placement on the page
(section "Points inside the shape") and in code. They are not the points from `points.csv`: that file gives the shape and the reference calculation.

```python
problem.show_points(points=3000, layout="walls", near="pipe")        # look at them before computing
problem.solve(points=3000, layout="walls", near="pipe")              # denser near the pipe
problem.solve(zone=((1.2, 2.5), (0.2, 0.8)), zone_share=0.4)         # 40% of the points in a zone behind the pipe
```

| Setting | What it is |
| --- | --- |
| `points` | how many points |
| `layout` | `"auto"` as usual; `"even"` evenly; `"grid"` in a regular grid; `"walls"` denser near walls |
| `near` | only for `"walls"`: the group, or a list of groups, near which the points are denser |
| `zone`, `zone_share` | the limits of a zone along each axis and the share of points in it, usually 0.3 |

During training the points are replaced by new ones several times, and a grid is shifted as a whole: with the same points all the time, the network
learns to be right only there. More points are usually more accurate but slower. Your own placement is not always better than
the usual one, so compare the errors in the report. Our checks in `normal` mode, error of velocity / pressure:

| Placement | Thin wing, Re 22 | Channel with a pipe, Re 210 |
| --- | --- | --- |
| `"auto"` | 0.3% / 4.8% | 0.5% / 1.1% |
| `"even"` | 0.5% / 6.5% | |
| `"walls"` | 0.3% / 4.9% | 0.6% / 1.3% |
| `"grid"` | 0.5% / 6.8% | 0.5% / 1.3% |
| zone, 30% of the points | 0.3% / 4.6% | |

Each case was computed once. With `"auto"`, some of the points for a flow gather by themselves where the velocity changes
most: near walls, in narrow places, in jets.

## Rod and plate

```python
from easypinn import Heat1D, Poisson2D

Heat1D(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5).solve().plot()
Poisson2D(width=1, height=1, source=100, edges=20, conductivity=50).solve().plot()
```

## Settings of the neural network

Without any settings, ready values are used. You can set any of them by hand; the others are taken from `quality`:

```python
problem.solve(layers=4, neurons=50, points=3000, newton_steps=100, activation="tanh")
```

| Setting | What it is |
| --- | --- |
| `layers`, `neurons` | hidden layers, and neurons in each of them |
| `points` | points where the equation is checked |
| `newton_steps` | steps of Newton's method (Levenberg–Marquardt), only for a shape from a CSV file |
| `adam_steps`, `lbfgs_steps` | steps of the Adam and L-BFGS optimizers, 0 turns one off |
| `learning_rate` | learning rate of Adam, usually 0.005 |
| `activation` | activation function: `"tanh"` as usual, `"sin"`, `"swish"` |
| `outline_weight` | how many times more the conditions on the outline count than the equation, only for a shape from a CSV file |
| `moments` | how many moments are looked at together, only with `time` |
| `equation_weight` | how many times the usual weight of the equation (balance of heat or forces) is taken, usually 1 |
| `passes_weight`, `outlet_weight` | the same for the amount of fluid that gets through the outline, and for the condition where it leaves; only `FlowShape` |
| `device` | where to train: `"cpu"`, the processor, as usual, or `"gpu"`, an NVIDIA graphics card; only for a shape from a CSV file, with sensors only together with `time` or in a `FlowShape` |
| `sensor_weight` | how many times more the sensors count than the equation, only for a `PoissonShape` with `sensors` in the steady state, usually 30 |

The usual numbers depend on the problem (fast / normal / high):

| Problem | Layers of neurons | `points` | `newton_steps` | `outline_weight` |
| --- | --- | --- | --- | --- |
| `PoissonShape`, flat | 3 of 24 / 3 of 32 / 4 of 36 | 1200 / 2500 / 4000 | 30 / 60 / 120 | 10, with a velocity 3 |
| `PoissonShape`, 3D | 3 of 24 / 3 of 26 / 3 of 34 | 1200 / 1500 / 2800 | 20 / 35 / 60 | 10, with a velocity 3 |
| `FlowShape`, flat: the flow | 3 of 24 / 3 of 32 / 4 of 36 | 1200 / 2500 / 4000 | 60 / 100 / 200 | 3 |
| `FlowShape` with `time`, flat, each stage | 3 of 24 / 3 of 32 / 4 of 36 | 3000 / 4000 / 8000 | 40 / 50 / 100 | 3 |
| `FlowShape` with `time`, 3D, each stage | 3 of 24 / 3 of 26 / 3 of 34 | 1500 / 1500 / 3000 | 25 / 50 / 100 | 3 |
| `FlowShape`, 3D: the flow | 3 of 24 / 3 of 26 / 3 of 34 | 1200 / 1500 / 2800 | 25 / 60 / 100 | 3 |

- For all of these `adam_steps` and `lbfgs_steps` are 0. If you turn them on, they run before the Newton steps.
- `Heat1D`, `Poisson2D` and any `PoissonShape` where a number is looked for from sensors in the steady state train without Newton's method: 3 layers of 24, 3 of 32 or
  4 of 40 neurons, 700, 1200 or 2500 points, 300, 500 or 1000 Adam steps, then 700, 1800 or 6000 L-BFGS steps. The `outline_weight` with sensors is 100.
- Quick flows get more by themselves, unless you give the number yourself: in 3D above a Reynolds number of 50 twice as many Newton steps, and
  the temperature, where the flow carries heat much faster than it spreads (Peclet number above 50), twice as many Newton steps on a flat
  shape and 2.5 times as many points in 3D.
- `FlowShape` has a second network for the temperature (not with `expansion`), with the usual numbers of `PoissonShape`. The settings apply to both networks, except
  `newton_steps` and the weights, which apply only to the flow. `heat={...}` changes only the second one:
  `problem.solve(neurons=40, heat={"newton_steps": 100})`.
- The weights tell the training which misses to repair first. Change them a little, 2 or 3 times, and compare the error in the report:
  a weight that is far too large or small spoils the answer.
- A Newton step quickly becomes expensive: with twice as many neurons it takes about ten times longer.

If the answer is not accurate, first raise `newton_steps` and `points` (`lbfgs_steps` for a rod, a plate or a search from sensors).

### Graphics card

The training can run on an NVIDIA graphics card. The usual PyTorch for Windows works only on the processor, so install the other one first:

1. Update the driver from [nvidia.com/drivers](https://www.nvidia.com/drivers).
2. Start `start-windows-nvidia.bat` (Linux: `python3 start.py --gpu`) once. It downloads several gigabytes. Later start the page as usual.
3. On the page choose "Compute on: graphics card" in the settings of the neural network, or in Python write `problem.solve(device="gpu")`.

`python start.py --compare` trains the same 3D flow on both and shows how much time a step takes and how far apart the answers are.

Measured on Windows 11 with an NVIDIA GeForce RTX 3060 against an Intel Core i5-11400F (6 cores), the ready examples in `normal` mode,
one run each:

| Example | Training, processor | Training, card | Whole run, processor | Whole run, card | Error, both |
| --- | --- | --- | --- | --- | --- |
| 3D flow around a hot ball | 279 s | 67 s | 324 s | 113 s | 2.5% |
| Flat flow around a hot pipe | 165 s | 34 s | 170 s | 39 s | 0.4% |
| Heat in a 3D solid | 78 s | 19 s | 79 s | 21 s | 0.6% |

The same computers and version 0.20.0, `fast` mode, only the training:

| Example in 3D | Processor | Card |
| --- | --- | --- |
| Channel, a flow that sets out | 359 s | 119 s |
| Box with a moving lid, over time | 326 s | 109 s |
| Channel whose walls are hot, over time | 1252 s | 441 s |
| Hot ball in a box of air | 192 s | 42 s |

- The usual calculation that checks the answer always runs on the processor, so the whole run gains less than the training.
- Points and first weights are the same on both, but a card does not round the same way each time. For the ball the trained answers
  differed by 0.8% in velocity and 0.5% in pressure. After only 10 steps the difference could reach several percent.
- A rod, a plate and a search from sensors in a steady solid or a given flow always run on the processor. A Mac has no such card.

### When the training stops

Usually it stops after the given number of steps. It can also stop as soon as the loss or the residuals are small enough:

```python
problem.solve(stop_loss=0.001)                          # when the loss falls to 0.001
problem.solve(stop_residual=0.01, newton_steps=300)     # when all residuals fall to 0.01, but after 300 steps at most
```

The numbers of steps stay the upper limit, so a target that cannot be reached does not run forever. The result says which of the two
ended the training. These are the numbers of the convergence graph; look there after a first calculation to see what can be reached,
because it differs from problem to problem. With both targets given, both must be reached. For a flow they apply to both networks, and
`heat={"stop_loss": ...}` changes the second one. On the page this is the first setting under "Neural network".

`seed=1` trains again from a different start. `easypinn.set_language("ru")` turns on messages in Russian.

## Can the answer be trusted

After `solve()` the answer is compared with a usual numerical solution (for a shape from a CSV file, the finite element method):
up to 1% the result is good, from 1 to 5% approximate, above 5% not accurate, and the library warns about it.

What does not work well yet:

- Shapes with a sharp inner corner (like the letter L): an error from 1.5% on a flat shape, about 5% on a 3D one.
- An initial temperature of the rod with a kink, for example `"1-abs(2*x-1)"`.
- Fast flows with a cold inlet and hot walls. The faster the flow, the larger the error: see the warning after the calculation.
- Fast flows in general: the higher the Reynolds number, the larger the error. The table below has measured errors.
  `check()` shows the Reynolds number; it is based on the mean width of the shape.
- The pressure right at a sharp edge. The exact value there has no limit, so the library says near which point
  and in how many places the pressure was not compared.
- The steady solution of a fast flow may not occur in reality. The library checks what happens to a small push and
  warns if the flow will start to swing (and how often) or lean to one of the walls. The swinging itself
  and turbulence are not computed.
- If the reference calculation does not find a steady flow either, the library does not start and tells you up to which speed
  or viscosity one can be found.
- Warm fluid that rises: a strong flow back into the shape through an opening, for example a slow hot stream that ends in cool air
  (velocity 18% off), and Rayleigh numbers above a million. In 3D use `normal` mode: in `fast` mode a cube heated
  from one side is about 5% off, and a ball that gets hot in a box up to 9% at the worst moment.
- 3D flows that change with time: in the first moments the pressure is 5 to 7% off.
- Heating over a very short time, when heat gets only a few millimeters into a large part: the points in the file have to be closer
  than that near the outline. The reference calculation needs them too; if it is itself in doubt, the result says by how much.
- 3D flows with sharp edges and few points in the file. Where a moving lid meets a wall at rest, the pressure is 4 to 8% off, and the check cannot tell it more exactly (see the table).
  In 3D the library does not check whether a small push would make the flow swing; above a Reynolds number of about 100 it says so.
- Heat in thin 3D parts with a strong heat flux on a small spot: a few percent (see the table).

### What was checked for heat in solids

`normal` mode, error of the temperature in percent, one calculation each. From version 0.13.0 solids are trained like flows,
with a balance of heat in small cells and Newton steps:

| Case | 0.13.0 | 0.12.0 |
| --- | --- | --- |
| Flat part, the template | 0.1 | 0.4 |
| Heat in a channel with a given velocity, the template | 0.2 | 1.5 |
| 3D part, the template | 0.6 | 0.6 |
| Thin 3D plate with three channels at given temperatures | 1.4 | 9.4 |
| The same with a strong heat flux on a small spot | 3.5 | 80 |
| Flat plate with nine holes in the form of letters | 2.7 | 76 |

A calculation takes 2 to 4 times longer than before. Between two groups with different given temperatures the temperature now
changes evenly from one point to the next; before, the reference calculation took that short piece of the outline as insulated.

### What was checked for heating over time

`normal` mode, one calculation each. The answer is compared at 13 moments, from 1% of the time to its end, and the worst of them counts.
The last column is the error at the end. Taken as a share of how much the temperature varies at all:

| Case | Worst moment, % | At the end, % |
| --- | --- | --- |
| Steel plate with a hot hole, the template, one hour | 0.8 | 0.5 |
| The same in `fast` mode, 29 s | 1.0 | 1.0 |
| Square at 1 whose whole outline is suddenly at 0 | 0.6 | 0.3 |
| Square heated by a flux through one side | < 0.1 | < 0.1 |
| Square with a heat source inside | 0.4 | 0.4 |
| Square that starts with a wave of three hot and cold spots | 1.4 | 1.4 |
| 3D steel block with a hole, the template, one hour | 7.6 | 1.6 |
| Heater switched on for a while and off again, 3 stages, `fast` mode | 0.5 | |
| Day and night on one side, `fast` mode | 0.5 | |
| Outline that warms up evenly, `fast` mode | 0.4 | |
| Warm front in a stream, Peclet number 100 | 1.1 | |
| Channel with walls that become hot, Peclet number 100 | 1.2 | |
| The same, three times as long | 1.5 | |
| Cold fluid enters between hot walls | 2.9 | |
| Channel whose walls give off a heat flux | 1.0 | |
| Warm fluid enters for a while, 3 stages | 1.1 | |
| 3D channel, walls become hot, 13 min | 2.4 | |

The 3D block shows the limit. After 36 seconds heat has come 4 cm into the block, but the points in the file are 8 cm apart, too far even for
the reference calculation: the result says that it can be off by several percent itself. From 6 minutes on the error is below 3%. When only the start is
inaccurate, the result says from which moment on it is better.
For a cube with an exact solution, the network was closer to it than the reference: 0.5 to 1.2% off.

Flat shapes took about 2 minutes, the block 6 minutes (4 calculations at the same time on a processor with 4 cores).
Steady solids now train about twice as fast as before, with the same answers.

### What was checked for flows that change with time

`fast` mode, one calculation each, compared at 12 moments from 1% of the time to its end; the worst moment counts. Error of velocity / pressure / temperature in percent.
The fluid starts from rest. Re is the Reynolds number, Ra the Rayleigh number:

| Case | Worst moment, 0.20.0 | At the end, 0.20.0 | Worst moment, 0.18.0 |
| --- | --- | --- | --- |
| Channel, Re 38 | 0.2 / 1.3 / – | 0.0 / 0.0 / – | 0.4 / 1.7 / – |
| Channel whose inlet speed changes, Re 56 | 0.4 / 1.1 / – | 0.1 / 0.8 / – | 0.5 / 1.5 / – |
| Channel with a hot wall and a heat flux, Re 56 | 0.3 / 1.3 / 1.3 | 0.1 / 0.0 / 1.3 | 0.4 / 1.4 / 1.3 |
| Hot pipe across a channel, Re 35 | 0.6 / 2.0 / 2.0 | 0.3 / 0.1 / 1.5 | 1.2 / 2.7 / 2.0 |
| Step in a channel, Re 70 | 1.3 / 3.0 / – | 0.6 / 0.5 / – | 3.5 / 5.7 / – |
| Box with a moving lid, Re 50 | 2.7 / 11.4 / – | 2.7 / 9.5 / – | 3.5 / 13.7 / – |
| Square heated from the side, Ra 10,000 | 1.0 / 0.7 / 3.4 | 0.7 / 0.7 / 1.8 | 1.9 / 0.9 / 3.1 |
| Pipe across a channel, Re 105, without heat | 1.6 / 3.1 / – | 0.6 / 0.3 / – | 3.0 / 5.5 / – |
| `normal` mode: hot pipe across a channel, Re 35 | 0.3 / 1.5 / 1.5 | 0.2 / 0.1 / 0.9 | 0.5 / 1.7 / 1.6 |
| `normal` mode: square heated from the side, Ra 10,000 | 1.0 / 0.8 / 3.8 | 0.7 / 0.7 / 2.3 | 1.9 / 0.9 / 3.3 |

In the heated square more training does not help, but more points in the file do: with 25 along each side instead of 17 `fast` gives 0.9 / 0.5 / 2.0 at the
worst moment and 0.7 / 0.4 / 1.1 at the end. The calculations took 4 to 13 minutes in `fast` mode and 26 to 32 minutes in `normal` mode, each on one core
of a busy processor.

Where the moving lid meets a wall at rest, the pressure has no limit, so there it is the weak spot, as in a steady flow. The reference calculation itself was
checked against a vortex whose motion is known exactly (velocity 0.02% off on 441 points).

The same for 3D shapes:

| Case | Worst moment, 0.20.0 | At the end, 0.20.0 | Worst moment, 0.19.0 | At the end, 0.19.0 |
| --- | --- | --- | --- | --- |
| Square channel, Re 12 | 1.1 / 5.0 / – | 0.5 / 0.2 / – | 3.4 / 9.0 / – | 1.1 / 1.8 / – |
| The same with hot walls | 0.8 / 5.1 / 2.5 | 0.4 / 0.1 / 1.0 | 3.3 / 6.2 / 8.8 | 1.1 / 2.3 / 3.4 |
| Hot ball in a channel, Re 11 (the example on the page) | 2.0 / 6.8 / 2.5 | 1.3 / 1.1 / 2.4 | 3.6 / 10.4 / 2.9 | 2.2 / 1.1 / 2.9 |
| Box with a moving lid, Re 10 | 5.8 / 6.3 / – | 5.7 / 3.8 / – | 8.2 / 45 / – | 6.0 / 31 / – |
| Ball that gets hot in a box of air, Ra 23,000 | 8.7 / 2.3 / 5.5 | 7.4 / 1.7 / 4.8 | – | – |
| `normal` mode: square channel | 0.9 / 4.8 / – | 0.4 / 0.1 / – | 3.2 / 4.6 / – | 1.0 / 2.0 / – |
| `normal` mode: the same with hot walls | 0.8 / 4.8 / 2.5 | 0.3 / 0.2 / 0.9 | – | – |
| `normal` mode: hot ball in a channel | 1.4 / 6.6 / 2.5 | 1.0 / 1.1 / 2.4 | – | – |
| `normal` mode: box with a moving lid | 5.3 / 7.5 / – | 5.2 / 3.7 / – | 5.4 / 30 / – | 4.8 / 29 / – |
| `normal` mode: ball that gets hot in a box of air | 7.8 / 2.0 / 5.5 | 6.1 / 1.8 / 4.1 | – | – |

The worst moment is in the first few hundredths of the time, while the fluid sets out; there the pressure stays 5 to 7% off, also in `normal` mode, which takes
twice as long and gains little. The files of the channel and the box have only 7 points along each edge, so the reference calculation is rough itself. In the box with the lid we compared
both with a finer one: the usual check was 11% off in pressure and 3% in velocity, the network 7 to 8.5% in pressure. So the numbers for the lid say no more than that both agree
within what the check can tell. More points in the file make both better.

Training in `fast` mode took 2 minutes for the channel and the box, 7.5 with hot walls and 10 with the ball on a graphics card (RTX 3060); on six cores of a processor 5 to 6 minutes for the flow
alone and 21 with hot walls. `normal` mode took 4 minutes for a flow alone and 15 to 21 with heat on the card.
Against a vortex whose motion is known exactly the reference calculation is 0.1% off in velocity (11 points along each edge).

### What was checked for flows

`normal` mode, different viscosities and speeds, error of velocity / pressure / temperature in percent. In 0.20.0
the Newton steps for flows were improved: at the same number of steps the errors are up to four times smaller. All versions were computed at the same
places of the same shapes; a dash means that it was not run for comparison or that the example had no temperature.

| Case | Re | 0.20.0 | 0.13.0 | 0.9.0 |
| --- | --- | --- | --- | --- |
| Thin wing | 22 | 0.2 / 2.0 / – | 0.3 / 4.8 / – | 1.1 / 5.3 / – |
| Thin wing, viscosity 5 times lower | 112 | 0.2 / 1.7 / – | 0.5 / 4.0 / – | – |
| Tilted thin plate | 55 | 0.5 / 1.7 / 1.1 | 0.8 / 2.7 / 1.0 | 3.7 / 4.4 / 167 |
| Square bar | 54 | 0.7 / 0.8 / 1.4 | 1.2 / 2.2 / 1.7 | 6.0 / 8.5 / 20 |
| Two cylinders one behind the other | 51 | 0.1 / 0.4 / 0.5 | 0.3 / 0.6 / 0.5 | 0.3 / 0.5 / 3.2 |
| Bank of several tubes | 45 | 0.6 / 0.7 / 1.7 | 1.3 / 1.3 / 1.8 | 8.4 / 15 / 152 |
| Narrow gap in a partition | 20 | 1.6 / 1.8 / 1.4 | 2.2 / 1.8 / 1.9 | – |
| Bend of a channel | 76 | 0.5 / 1.0 / 1.1 | 0.8 / 1.7 / 1.2 | 0.6 / 2.0 / 8.8 |
| Step | 112 | 0.2 / 1.1 / 0.9 | 0.3 / 1.2 / 1.0 | 1.0 / 4.7 / 12 |
| Tee, two outlets | 40 | 0.2 / 0.3 / 1.4 | 0.4 / 1.5 / 1.4 | 2.4 / 3.7 / 14 |
| Mixing of two streams, two inlets | 39 | 0.4 / 0.4 / 0.4 | 0.5 / 0.6 / 0.3 | the file could not be read |
| Contraction (nozzle) | 39 | 0.1 / 0.2 / 0.6 | 0.2 / 0.2 / 0.6 | 0.1 / 0.1 / 6.3 |
| Moving wall | 40 | 0.0 / 0.0 / 0.0 | 0.0 / 0.1 / 0.0 | – |
| Box with a moving lid | 50 | 1.8 / 0.6 / 1.2 | 1.5 / 1.0 / 1.2 | – |
| Water, 10 mm channel with a hot pipe | 105 | 0.2 / 0.4 / 3.1 | 0.3 / 0.6 / 3.0 | 0.4 / 0.7 / 24 |
| Air, 10 cm channel with a bar | 249 | 0.4 / 1.1 / 1.6 | 0.8 / 2.3 / 1.8 | 1.4 / 3.7 / 24 |
| Only the outline in the file, no points inside | 53 | 0.3 / 0.9 / 1.6 | 0.6 / 1.4 / 1.6 | – |

Faster, flow only, version 0.13.0: the step at Re 450 0.3 / 2.0; the bend at Re 306 1.2 / 3.0; the wing at Re 337 1.1 / 5.3; the box with a lid
at Re 400 1.8 / 1.5, at Re 600 2.1 / 1.4, at Re 1000 3.9 / 5.3 (where the reference calculation itself is already rough).
3D shapes, `normal` mode:

| Case | Re | 0.20.0 | 0.13.0 |
| --- | --- | --- | --- |
| Round pipe | 13 | 0.2 / 0.6 / – | 0.3 / 0.6 / – |
| Square channel | 12 | 0.2 / 0.7 / – | 0.3 / 1.0 / – |
| Bend of a square channel | 32 | 1.2 / 1.6 / – | 1.3 / 1.3 / – |
| Step | 29 | 1.0 / 1.2 / – | 1.8 / 2.2 / – |
| Cube in the middle of a channel | 11 | 2.5 / 1.9 / – | 3.2 / 2.7 / – |
| Cube on the floor of a channel | 19 | 2.4 / 3.1 / – | 2.7 / 4.5 / – |
| Hot ball in a channel (the ready example) | 11 | 1.0 / 1.7 / 1.2 | 1.4 / 1.9 / 1.3 |
| The same, viscosity and conductivity 10 times lower | 113 | 1.9 / 4.9 / 4.0 | 2.2 / 5.1 / 4.1 |
| The same in `fast` mode | 113 | 3.8 / 6.4 / 5.2 | 5.3 / 9.3 / 6.9 |
| Cube-shaped box with a moving lid | 10 | 4.5 / 8.1 / – | 4.8 / 9.1 / – |

For the faster ball and the box the reference calculation itself is not exact: compared with a finer one, around the ball the reference velocity is off
by 0.4% and the pressure by 3%. In 0.13.0 the errors in the box against the finer calculation were 3.4 / 6.9.

### What was checked for warm fluid that rises

Error of velocity / pressure / temperature in percent, Prandtl number 0.71 (air), one calculation each:

| Case | Rayleigh number | `fast` | `normal` |
| --- | --- | --- | --- |
| Square, one side hot, one cold | 10,000 | 0.3 / 0.3 / 0.1 | 0.2 / 0.2 / 0.1 |
| The same | 100,000 | 0.9 / 0.5 / 0.3 | 0.5 / 0.2 / 0.2 |
| The same | 1,000,000 | 3.9 / 0.9 / 1.1 | 2.8 / 0.9 / 0.7 |
| Square, a heat flux on one side | 100,000 | 0.4 / 0.2 / 0.4 | 0.2 / 0.1 / 0.3 |
| Hot pipe in a cold box | 100,000 | 1.0 / 0.6 / 0.6 | 0.6 / 0.5 / 0.4 |
| Hot pipe in a box of air 2 x 2 cm (the ready example) | 23,000 | 0.8 / 0.6 / 0.6 | – |
| Square heated from below | 10,000 | 0.2 / 0.9 / 0.8 | 0.1 / 0.8 / 0.8 |
| Shaft with hot walls, open below and above | 10,000 | 1.7 / 4.7 / 0.8 | 2.6 / 7.7 / 0.8 |
| Slow stream over a hot floor that ends in cool air, which flows back in | 10,000 | 18 / 92 / 25 | 18 / 102 / 24 |

For the square at 1,000,000 most of the difference may come from the check: refined once more, its own velocity would change by about 2.4%.
In the open shaft the largest errors are at the corners of the lower opening.

3D shapes, version 0.20.0:

| Case | Rayleigh number | `fast` | `normal` |
| --- | --- | --- | --- |
| Hot ball in a box of air 2 x 2 x 2 cm (the ready example) | 23,000 | 4.4 / 1.5 / 3.6 | 3.4 / 1.3 / 2.6 |
| Cube, one side hot, one cold | 10,000 | 5.2 / 6.5 / 3.6 | 2.3 / 4.5 / 1.4 |
| Shaft with a hot wall, open below and above | 8,000 | 1.1 / 5.3 / 4.9 | – |

In the cube the reference calculation is itself 2% off, and in the shaft it is in doubt by 3%.

The reference method itself was compared with published numbers for the square heated from the side (de Vahl Davis, 1983): the heat that crosses it differs
by less than 0.5% for Rayleigh numbers from 1000 to 1,000,000.

Each case was computed once. In `fast` mode the errors are several times larger: it is fine for a trial, not for conclusions.

## Installing from the folder

```
pip install .
python examples/shape_from_csv.py
```

Python 3.10 or newer is needed. Tests: `pip install -e ".[dev]"`, then `pytest`.

## How it works

A classic PINN: a multilayer network whose weights are all trained
(with Newton steps on a shape from a CSV file, else with Adam and then L-BFGS) so that the equation holds at random points of the domain.
On a shape from a file the random points are joined into small cells, and the network learns to balance the heat and the forces in them: what enters a cell
must also leave it. At sharp edges this is more reliable than looking at the equation in single points, where its terms grow without limit.
In 3D the network also gets a hint: how close a place is to a body in the flow or to a sharp edge.

## License

[MIT](LICENSE): you may freely use, change and share the code if you keep the author's name and the text of the license.
