"""How much faster the graphics card is than the processor: python -m easypinn.compare

Trains the same 3D flow around a ball on both, with the same points and first weights,
and looks how far apart the two answers are.
"""

import argparse
import tempfile
import time

import torch

from .flow import FlowShape
from .messages import EasyPinnError
from .result import percent, relative_error
from .template import make_flow_template
from .training import find_device, watching


def measure(problem, device, quality, settings):
    """The answer, seconds for one step of the training, seconds for the training and for everything."""
    moments = []
    begun = time.perf_counter()
    with watching(lambda done, total, history: moments.append(time.perf_counter())):
        result = problem.solve(quality, device=device, quiet=True, **settings)
    whole = time.perf_counter() - begun
    # The first step also gets everything ready, so it does not count.
    return result, (moments[-1] - moments[1]) / (len(moments) - 2), moments[-1] - moments[0], whole


def differences(first, second):
    """How far apart two answers are at the corners of the cells, for each quantity."""
    places = first.problem.geometry.nodes.T
    first, second = first._fields(*places), second._fields(*places)
    speeds = [torch.stack([torch.as_tensor(each[name]) for name in each if name.startswith("velocity_")]) for each in (first, second)]
    apart = {"velocity": float((speeds[1] - speeds[0]).norm() / speeds[0].norm())}
    return apart | {name: relative_error(second[name], first[name]) for name in ("pressure", "temperature")}


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="easypinn.compare", description="Compare the processor with the graphics card.")
    parser.add_argument("--quality", choices=("fast", "normal", "high"), default="normal", help="size of the network and number of points")
    parser.add_argument("--steps", type=int, default=10, help="Newton steps on each of them; 0 trains to the end")
    options = parser.parse_args(arguments)
    try:
        find_device("gpu")
    except EasyPinnError as error:
        raise SystemExit(str(error)) from None
    settings = {"newton_steps": options.steps} if options.steps else {}
    print(f"PyTorch {torch.__version__}, processor with {torch.get_num_threads()} threads, card {torch.cuda.get_device_name()}")
    print(f"3D flow around a ball, {options.quality}, " + (f"{options.steps} Newton steps" if options.steps else "trained to the end"))
    results, steps = [], []
    with tempfile.TemporaryDirectory(prefix="easypinn-") as folder:
        make_flow_template(folder, dimensions=3, quiet=True)
        for device, name in (("cpu", "processor"), ("gpu", "card")):
            problem = FlowShape(f"{folder}/points.csv", f"{folder}/conditions.csv", viscosity=0.05, conductivity=0.05)
            result, step, training, whole = measure(problem, device, options.quality, settings)
            print(f"  {name:9}  one step {step:7.3f} s   training {training:7.1f} s   with the check {whole:7.1f} s   "
                  f"error {percent(result.error)}", flush=True)
            results.append(result)
            steps.append(step)
    print(f"One step on the card is {steps[0] / steps[1]:.1f} times as fast.")
    for name, apart in differences(*results).items():
        print(f"  the two answers differ in {name} by {percent(apart)}")


if __name__ == "__main__":
    main()
