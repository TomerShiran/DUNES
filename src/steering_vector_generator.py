import hashlib

import numpy as np
from scipy import interpolate


# Seed-domain tag for the array-geometry perturbation stream. Kept disjoint from
# data_handler's observation/creation/split domains (0/1/2) so the miscalibration
# draw never collides with the per-sample observation RNG.
_GEOM_DOMAIN = 3


def _stable_geometry_key(*parts) -> int:
    """Stable, process-independent integer from the array identity.

    Keys the perturbation stream without relying on Python's salted ``hash()``.
    """
    canonical = "|".join(repr(p) for p in parts)
    return int.from_bytes(hashlib.blake2b(canonical.encode(), digest_size=8).digest(), "big")


class SteeringVectorGenerator:
    _instance = None  # shared across all calls
    pattern_data = None  # class default: datasets pickled without the attribute stay loadable

    def __new__(cls, array, dist_array_elems, params, pattern_data=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init_instance(array, dist_array_elems, params, pattern_data)
        return cls._instance

    def __deepcopy__(self, memo):
        # Singleton — generate() is pure given theta; safe to share across copies.
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        # Custom __new__() requires positional args the default pickle protocol
        # can't supply on unpickling (e.g. via torch.save/torch.load of a saved
        # dataset). Rebuild a standalone instance from state instead; it does not
        # register itself as the process-wide singleton (reset_instance()/a fresh
        # SteeringVectorGenerator(...) call still control that).
        return (_rebuild_steering_vector_generator, (self.__dict__,))

    def _init_instance(self, array, dist_array_elems, params, pattern_data=None):
        self.array = array
        self.params = params
        self.dist_array_elems = dist_array_elems
        dist = dist_array_elems[params.signal_type]

        # Perturbation RNG: seeded from the dataset's effective seed so the array
        # miscalibration is reproducible, shared across every method that loads the
        # same dataset file, and (via the round-dependent dataset_seed) distinct per
        # round. The key deliberately excludes eta/bias: each seed draws ONE
        # normalized error realization that eta/bias only scale (common random
        # numbers), so within a round a larger eta is the same error pattern, just
        # larger -- sweep points are paired and fewer rounds give a stable curve.
        # Falls back to the global RNG when no seed is set (legacy single runs),
        # preserving the old non-deterministic behaviour.
        dataset_seed = getattr(self.params, "dataset_seed", None)
        if dataset_seed is not None:
            geom_key = _stable_geometry_key(self.params.N, self.params.array_form)
            geom_rng = np.random.default_rng(
                np.random.SeedSequence([int(dataset_seed), _GEOM_DOMAIN, geom_key])
            )
        else:
            geom_rng = np.random  # legacy: non-deterministic global RNG

        # Unit draws in [-1, 1] scaled by bias / eta*d (draw order is fixed).
        self._uniform_bias = self.params.bias * geom_rng.uniform(-1, 1, size=1)
        self._mis_distance = self.params.eta * dist * geom_rng.uniform(-1, 1, size=self.params.N)

        # Physical sensor positions: the nominal grid a_i * d (with a common spacing
        # bias b) plus an ADDITIVE per-sensor error, independent of the sensor index:
        #   p_i = a_i * (d + b) + delta_i,   delta_i ~ U(-eta*d, eta*d)
        # e.g. at eta=0.15 the MRA-7 sensor at 17d lies in [16.85d, 17.15d].
        self.positions = self.array * (dist + self._uniform_bias) + self._mis_distance
        self.pattern_data = pattern_data  # (azimuth, phase, amps) tuple or None

    def generate(self, theta, *, f=1, rng=None):
        """Steering vector(s) of the (possibly perturbed) array for angle(s) theta.

        ``rng`` (np.random.Generator) is threaded down for the per-call SV
        measurement noise so observations are deterministic per sample. It is
        passed as an argument (never stored on this singleton) to stay safe
        across DataLoader workers. Falls back to the global np.random when None.
        """
        field_type = self.params.field_type.lower()

        if self.pattern_data is not None:
            return self._generate_antenna_pattern(theta, self.pattern_data)

        if field_type == "far":
            A = self._generate_far_field(theta, f=f, rng=rng)
        else:
            raise ValueError(f"Unknown field type: {self.params.field_type}")
        return A

    def _generate_far_field(self, theta, f=1, rng=None):
        g = rng if rng is not None else np.random
        f_sv = {"NarrowBand": 1, "Broadband": f}
        mis_geometry_noise = np.sqrt(self.params.sv_noise_var) * g.standard_normal(self.params.N) if self.params.sv_noise_var else 0
        return (
            np.exp(
                -2j * np.pi * f_sv[self.params.signal_type]
                * self.positions * np.sin(theta)
            )
            + mis_geometry_noise
        )

    @staticmethod
    def _generate_antenna_pattern(theta, antenna_pattern_data):
        theta_deg = np.rad2deg(theta)
        azimuth_base_array, phase_array, amps_array = antenna_pattern_data

        interp_phase = interpolate.interp1d(azimuth_base_array, phase_array, axis=0,
                                            bounds_error=False, fill_value="extrapolate")
        interp_amps = interpolate.interp1d(azimuth_base_array, amps_array, axis=0,
                                           bounds_error=False, fill_value="extrapolate")

        phase = np.deg2rad(interp_phase(theta_deg))
        amps = 10 ** (interp_amps(theta_deg) / 20)

        # The measured phases follow the exp(+j*pi*p*sin(theta)) convention, while
        # the ideal steering here is exp(-j*2*pi*p*sin(theta)) (_generate_far_field);
        # the conjugate matches the ideal model.
        return amps * np.exp(-1j * phase)

    @classmethod
    def reset_instance(cls):
        cls._instance = None


def _rebuild_steering_vector_generator(state):
    """Unpickling helper for SteeringVectorGenerator (see __reduce__)."""
    obj = object.__new__(SteeringVectorGenerator)
    obj.__dict__.update(state)
    return obj
