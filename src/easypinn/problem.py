"""The steps every problem goes through in solve()."""

from .messages import text
from .result import relative_error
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
    _quantity = "value"

    def solve(self, quality="normal", seed=0, quiet=False):
        """Train the network, compare it with a classical solver and return the result.

        quality: "fast", "normal" or "high". seed: change it to train again from another start.
        """
        settings = settings_for(quality)
        if not quiet:
            print(text("solving", name=type(self).__name__), flush=True)
        network = train(self._system, settings, seed)

        def function(first, second):
            p, q = self._to_unit(first, second)
            return self._known(p, q) + self._factor(p, q) * network(*self._network_inputs(p, q))

        first, second, reference = self._reference()
        draft = self._result_type(self, function, 0.0)
        error = relative_error(draft._evaluate(first, second), reference)
        result = self._result_type(self, function, error)
        if not quiet:
            print(result.message())
        return result

    def _system(self, network, a, b):
        p, q = self._points(a, b)
        on_p, on_q, on_pp, on_qq = self._equation

        _, k_p, k_q, k_pp, k_qq = derivatives(self._known, p, q)
        vector = on_p * k_p + on_q * k_q + on_pp * k_pp + on_qq * k_qq + self._load(p, q)

        # Derivatives of factor * neuron, by the product and chain rules.
        f, f_p, f_q, f_pp, f_qq = (d[:, None] for d in derivatives(self._factor, p, q))
        _, s_p, _, s_pp, _ = (
            d[:, None] for d in derivatives(lambda p, q: self._network_inputs(p, q)[0], p, q)
        )
        _, _, r_q, _, r_qq = (
            d[:, None] for d in derivatives(lambda p, q: self._network_inputs(p, q)[1], p, q)
        )
        h, h_s, h_r, h_ss, h_rr = network.neurons(*self._network_inputs(p, q))
        h_p, h_q = h_s * s_p, h_r * r_q
        h_pp, h_qq = h_ss * s_p**2 + h_s * s_pp, h_rr * r_q**2 + h_r * r_qq
        matrix = (
            on_p * (f_p * h + f * h_p)
            + on_q * (f_q * h + f * h_q)
            + on_pp * (f_pp * h + 2 * f_p * h_p + f * h_pp)
            + on_qq * (f_qq * h + 2 * f_q * h_q + f * h_qq)
        )
        return matrix / self._scale, vector / self._scale

    def _load(self, p, q):
        return 0.0
