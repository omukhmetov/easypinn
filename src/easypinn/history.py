"""How the training of one network went, step by step."""

import numpy as np

STAGES = ("adam", "lbfgs", "polish", "start", "newton")


class History:
    """The loss and the residuals at every step of one training.

    Loss is the one number that the training makes smaller: all misses together, squared,
    each condition with its weight. Residuals tell how far
    each condition by itself still is from being satisfied: "equation" (or "forces"
    for a flow), "outline", "flux", "sensors", "passes" and "leaves",
    and for warm fluid that rises also "warmth" (the temperature on the outline) and "leaves_warm". They are compared
    with the usual size of the numbers in the problem, so they have no units.

    stages: which optimizer made the step: "adam", "lbfgs", "polish" (the last L-BFGS steps,
    in which the conditions on the outline count fully), "start" (Newton's steps while the
    movement of the fluid is switched on little by little) or "newton".

    targets: when to stop, {"loss": value} or {"residual": value} or both; empty if
    only the number of steps decides. reached: whether that has happened.
    """

    def __init__(self, targets=None):
        self.rows = []  # step, stage, loss, {residual: value}
        self.targets, self.reached = targets or {}, False

    def add(self, step, stage, loss, residuals):
        self.rows.append((step, stage, loss, residuals))
        # While the equation is not yet switched on fully the numbers say little.
        if self.targets and stage != "start":
            now = {"loss": loss, "residual": max(residuals.values())}
            self.reached = all(now[name] <= value for name, value in self.targets.items())
        return self.reached

    @property
    def steps(self):
        return [row[0] for row in self.rows]

    @property
    def stages(self):
        return [row[1] for row in self.rows]

    @property
    def loss(self):
        return [row[2] for row in self.rows]

    @property
    def residuals(self):
        names = self.rows[0][3] if self.rows else ()
        return {name: [row[3][name] for row in self.rows] for name in names}

    @property
    def worst_residual(self):
        """The largest of the residuals at the last step."""
        return max(self.rows[-1][3].values())

    @property
    def fell(self):
        """How many times smaller the loss became, or None if there is nothing to compare."""
        ends = [self._typical(0, 1, first=True), self._typical(0.9, 1)]
        return None if None in ends or ends[1] <= 0 else ends[0] / ends[1]

    @property
    def still_falling(self):
        """Whether the loss was still going down noticeably when the training ended.

        The last tenth of the final stage is compared with what was there a fifth of the stage earlier.
        """
        before, after = self._typical(0.7, 0.8), self._typical(0.9, 1)
        return None if before is None or after is None else after < 0.85 * before

    def _typical(self, start, end, first=False):
        """The usual loss in this part of the final stage; first: the very first loss of the training."""
        rows = [row for row in self.rows if np.isfinite(row[2])]
        if len(rows) < 2:
            return None
        if first:
            return rows[0][2]
        last = [row[2] for row in rows if row[1] == rows[-1][1]]
        if len(last) < 20:
            return last[-1] if end == 1 else None
        return float(np.median(last[int(start * len(last)) : int(end * len(last))]))


def target_words(targets):
    return ", ".join(f"{name} {value:.3g}" for name, value in targets.items())


def write_histories(histories, file):
    """All trainings as one table: a row for each step."""
    names = list(dict.fromkeys(name for history in histories.values() for name in history.residuals))
    lines = [",".join(["network", "step", "stage", "loss", *(f"residual_{name}" for name in names)])]
    for network, history in histories.items():
        for step, stage, loss, residuals in history.rows:
            values = [f"{residuals[name]:.6g}" if name in residuals else "" for name in names]
            lines.append(",".join([network, str(step), stage, f"{loss:.6g}", *values]))
    with open(file, "w", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
