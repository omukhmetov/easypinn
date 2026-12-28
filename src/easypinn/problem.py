"""The steps every problem goes through in solve()."""

from dataclasses import asdict, fields
from functools import partial

import torch

from .history import target_words
from .inputs import number
from .messages import fail, text
from .result import percent, relative_error
from .training import Settings, derivatives, settings_for, train


class Problem:
    """The answer is written as known + factor * network.

    known already has the right values on the edges and at the start, and factor
    is zero there, so the network cannot spoil them. A problem provides:

    _known(p, q), _factor(p, q)   the two parts, in dimensionless coordinates
    _points(a, b)                 unit square -> dimensionless coordinates
    _network_inputs(p, q)         dimensionless coordinates -> unit square
    _equation                     coefficients of u_p, u_q, u_pp and u_qq
    _load(p, q)                   the term without u
    """

    _hints = ()
    _waviness = (1.0, 1.0)
    _extra_settings = {}  # settings of solve() that only this problem has
    _more_settings = ()  # names of settings that a subclass reads itself
    _reference_doubt = 0.0  # how inexact the classical solver itself may be
    _quantity = "temperature"
    _networks = ("temperature",)  # what each network that is trained finds, in this order
    _name = None  # how to call it in messages, if not by its type
    _quality = None  # usual settings, if not the common ones
    _unknowns = 0  # numbers to find from measurements
    _rise = 0.5  # during this part of Newton's steps the movement of the fluid is switched on
    _outputs = 1  # of the network
    time_dependent = False
    _begin = None  # sets the first weights of the network in a special way
    _found_error = 0.0  # how far the found number is from the classical estimate

    def solve(self, quality="normal", seed=0, quiet=False, **network_settings):
        """Train the network, compare it with a classical solver and return the result.

        quality: "fast", "normal" or "high". seed: change it to train again from another start.

        Anything about the network can be set by hand; the rest comes from quality:
        layers, neurons (in each layer), points (where the equation is checked),
        adam_steps, lbfgs_steps (0 switches that optimizer off), learning_rate,
        activation ("tanh", "sin" or "swish"). device: "cpu", or "gpu" to train on an NVIDIA
        graphics card, for shapes from CSV without sensors. stop_loss or stop_residual: end the
        training as soon as the loss, or the largest residual, is that small; the
        steps are then the upper limit. plot_convergence() shows usual values. For shapes from CSV also
        outline_weight: how much more the conditions count than the equation;
        equation_weight: multiplies the usual weight of the equation, 1 changes nothing;
        layout ("auto", "even", "grid", "walls"), near, zone and zone_share: how the
        points are placed, see show_points() and placing.py. For shapes over time also
        moments: at how many of them the balance of heat is looked at together.
        """
        settings, extra = self._read_settings(quality, network_settings)
        if not quiet:
            print(self._announce(settings), flush=True)
        self, function, histories = self._train(settings, extra, seed)
        *places, reference = self._reference()
        draft = self._result_type(self, function, 0.0)
        error = max(self._miss(draft._evaluate(*places), reference), self._found_error)
        result = self._result_type(self, function, error)
        result.history = histories
        if not quiet:
            print(result.message())
            for note in self._notes() + result.stops():
                print(note)
        return result

    def _train(self, settings, extra, seed):
        """The problem with what training has found put in, its answer as a function, and how the training went."""
        network = train(partial(self._make_residual, **extra), settings, seed, self._waviness, self._outputs,
                        unknowns=self._unknowns, begin=self._begin, rise=self._rise)
        self = self._settle(network)

        def function(*place):
            return self._answer(network, *place)

        return self, function, {self._networks[-1]: network.history}

    def _miss(self, values, reference):
        """The error of the answer, a fraction."""
        return relative_error(values, reference)

    def _notes(self):
        """What the user must know about the answer besides its error."""
        if self._reference_doubt > 0.01:
            return [text("rough_reference", error=percent(self._reference_doubt))]
        return []

    def _announce(self, settings):
        given = asdict(settings)
        steps = [(name, given[f"{name}_steps"]) for name in ("adam", "lbfgs", "newton")]
        steps = ", ".join(text(f"steps_{name}", count=count) for name, count in steps if count)
        targets = {name: given[f"stop_{name}"] for name in ("loss", "residual") if given[f"stop_{name}"]}
        if targets:
            steps = text("until", steps=steps, targets=target_words(targets))
        if settings.device == "gpu":
            steps = text("on_card", steps=steps, card=torch.cuda.get_device_name())
        return text("solving", name=self._name or type(self).__name__, steps=steps, **given)

    def _settle(self, network):
        """The problem with the numbers that training has found put in."""
        return self

    def _read_settings(self, quality, network_settings):
        extra = {}
        for name, usual in self._extra_settings.items():
            extra[name] = number(name, network_settings.pop(name, usual), positive=True)
        known = [item.name for item in fields(Settings) if self._quality or item.name not in ("newton_steps", "device")] + list(extra) + list(self._more_settings)
        for name in network_settings:
            if name not in known:
                fail("unknown_setting", name=name, known=", ".join(known))
        settings = settings_for(quality, network_settings, self._quality)
        return settings, extra

    def _answer(self, network, first, second):
        p, q = self._to_unit(first, second)
        return self._known(p, q) + self._factor(p, q) * network(*self._network_inputs(p, q))

    def _make_residual(self, a, b):
        p, q = self._points(a, b)
        on_p, on_q, on_pp, on_qq = self._equation

        # Everything that does not depend on the network is computed once.
        _, k_p, k_q, k_pp, k_qq = derivatives(self._known, p, q)
        known = on_p * k_p + on_q * k_q + on_pp * k_pp + on_qq * k_qq + self._load(p, q)
        f, f_p, f_q, f_pp, f_qq = derivatives(self._factor, p, q)
        _, s_p, _, s_pp, _ = derivatives(lambda p, q: self._network_inputs(p, q)[0], p, q)
        _, _, r_q, _, r_qq = derivatives(lambda p, q: self._network_inputs(p, q)[1], p, q)
        s, r = self._network_inputs(p, q)

        # Coefficients of the network's output and its derivatives, by the
        # product and chain rules applied to factor * network.
        on_n = on_p * f_p + on_q * f_q + on_pp * f_pp + on_qq * f_qq
        on_s = (on_p * f + 2 * on_pp * f_p) * s_p + on_pp * f * s_pp
        on_r = (on_q * f + 2 * on_qq * f_q) * r_q + on_qq * f * r_qq
        on_ss = on_pp * f * s_p**2
        on_rr = on_qq * f * r_q**2
        table = torch.stack([on_n, on_s, on_r, on_ss, on_rr]) / self._scale
        known = known / self._scale

        def residual(network):
            return [("equation", 1, (table * torch.stack(network.with_derivatives(s, r))).sum(0) + known)]

        return residual

    def _load(self, p, q):
        return 0.0
