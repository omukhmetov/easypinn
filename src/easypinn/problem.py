"""The steps every problem goes through in solve()."""

import torch

from .messages import text
from .result import percent, relative_error
from .training import derivatives, settings_for, train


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
    _reference_doubt = 0.0  # how inexact the classical solver itself may be
    _quantity = "value"

    def solve(self, quality="normal", seed=0, quiet=False):
        """Train the network, compare it with a classical solver and return the result.

        quality: "fast", "normal" or "high". seed: change it to train again from another start.
        """
        settings = settings_for(quality)
        if not quiet:
            print(text("solving", name=type(self).__name__), flush=True)
        network = train(self._make_residual, settings, seed, self._waviness)

        def function(first, second):
            return self._answer(network, first, second)

        first, second, reference = self._reference()
        draft = self._result_type(self, function, 0.0)
        error = relative_error(draft._evaluate(first, second), reference)
        result = self._result_type(self, function, error)
        if not quiet:
            print(result.message())
            if self._reference_doubt > 0.01:
                print(text("rough_reference", error=percent(self._reference_doubt)))
        return result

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
            return (table * torch.stack(network.with_derivatives(s, r))).sum(0) + known

        return residual

    def _load(self, p, q):
        return 0.0
