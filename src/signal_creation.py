"""Subspace-Net 
Details
----------
Name: signal_creation.py
Authors: D. H. Shmuel
Created: 01/10/21
Edited: 02/06/23

Purpose:
--------
This script defines the Samples class, which inherits from SystemModel class.
This class is used for defining the samples model.
"""

# Imports
import numpy as np
from src.system_model import SystemModel
from src.utils import D2R
from src.config.simulation_config import SystemModelParams

class Samples(SystemModel):
    """
    Class used for defining and creating signals and observations.
    Inherits from SystemModel class.

    ...

    Attributes:
    -----------
        doa (np.ndarray): Array of angels (directions) of arrival.

    Methods:
    --------
        set_doa(doa): Sets the direction of arrival (DOA) for the signals.
        samples_creation(noise_mean: float = 0, noise_variance: float = 1, signal_mean: float = 0,
            signal_variance: float = 1): Creates samples based on the specified mode and parameters.
        noise_creation(noise_mean, noise_variance): Creates noise based on the specified mean and variance.
        signal_creation(source_number, signal_mean=0, signal_variance=1): Creates signals based on the specified mode and parameters.
    """

    def __init__(self, system_model_params: SystemModelParams):
        """Initializes a Samples object.

        Args:
        -----
        system_model_params (SystemModelParams): an instance of SystemModelParams,
            containing all relevant system model parameters.

        """
        super().__init__(system_model_params)

    def set_doa(self, doa, M, rng=None):
        """
        Sets the direction of arrival (DOA) for the signals.

        Args:
        -----
            doa (np.ndarray): Array containing the DOA values.
            rng (np.random.Generator, optional): Generator for reproducible
                creation-time DOA draws; falls back to global np.random.

        """
        g = rng if rng is not None else np.random

        def create_doa_with_gap(M: int):
            """
            Create M DOA values in the given range (in degrees) such that the difference
            between consecutive values is at least 'gap' (in degrees).

            The method first reserves (M-1)*gap of the total range, then distributes the
            remaining extra space randomly among the points.

            Args:
                gap (float): Minimal gap (in degrees) between consecutive DOAs.
                M (int): Number of DOA values to generate.
                doa_range (tuple): A tuple (L, U) specifying the range in degrees.

            Returns:
                np.ndarray: An array of DOA values (sorted in ascending order) that satisfy the minimal gap.

            Raises:
                ValueError: If the range is too small for M points with the given gap.
            """
            L, U = self.params.doa_range
            total_range = U - L

            if total_range < (M - 1) * self.params.min_gap:
                raise ValueError("Invalid parameters. Use a smaller gap or a larger DOA range.")

            # The remaining space after reserving the minimum gap
            extra = total_range - (M - 1) * self.params.min_gap

            # Generate M random numbers in [0, 1] and sort them.
            r = np.sort(g.random(M) if rng is not None else np.random.rand(M))

            # Compute the DOAs: fixed gap increments plus a random extra offset.
            DOA = L + self.params.min_gap * np.arange(M) + extra * r

            return DOA

        if doa == None:
            # Generate angels with gap greater than 0.2 rad (nominal case)
            self.doa = np.array(create_doa_with_gap(M=M)) * D2R
        else:
            # Generate
            self.doa = np.array(doa) * D2R

    def samples_creation(
        self,
        noise_mean: float = 0,
        noise_variance: float = 1,
        signal_mean: float = 0,
        signal_variance: float = 1,
        source_number: int = None,
        rng=None,
        n_snapshots: int = None,
        steering_error=None,
    ):
        """Creates samples based on the specified mode and parameters.

        Args:
        -----
            noise_mean (float, optional): Mean of the noise. Defaults to 0.
            noise_variance (float, optional): Variance of the noise. Defaults to 1.
            signal_mean (float, optional): Mean of the signal. Defaults to 0.
            signal_variance (float, optional): Variance of the signal. Defaults to 1.
            rng (np.random.Generator, optional): Per-sample generator making the
                signal/noise/steering-vector draws deterministic. Falls back to
                the global np.random when None (legacy behaviour).
            n_snapshots (int, optional): Number of snapshots to generate. When
                given (e.g. Tmax), overrides self.params.T so a shorter request
                is a byte-prefix of a longer one. Narrowband only.
            steering_error (np.ndarray, optional): (N, M) multiplicative error on
                the far-field narrowband steering matrix (per element and source),
                for domain randomization. None leaves A untouched.

        Returns:
        --------
            tuple: (noise-free observations A @ s, noise).

        """
        # Draw order is fixed (signal -> noise -> steering) for byte-identity.
        # Generate signal matrix
        signal = self.signal_creation(source_number, signal_mean, signal_variance,
                                      rng=rng, n_snapshots=n_snapshots)
        # Generate noise matrix
        noise = self.noise_creation(noise_mean, noise_variance,
                                    rng=rng, n_snapshots=n_snapshots)
        # Narrowband far-field samples
        A = np.array([self.steering_vec(theta, rng=rng) for theta in self.doa]).T
        if steering_error is not None:
            A = A * steering_error
        clear_obs = A @ signal
        return clear_obs, noise

    def noise_creation(self, noise_mean, noise_variance, rng=None, n_snapshots=None):
        """Creates noise based on the specified mean and variance.

        Args:
        -----
            noise_mean (float): Mean of the noise.
            noise_variance (float): Variance of the noise.
            rng (np.random.Generator, optional): Per-sample generator; falls
                back to global np.random when None.
            n_snapshots (int, optional): Snapshot count to generate (Tmax).
                Defaults to self.params.T. Narrowband only.

        Returns:
        --------
            np.ndarray: Generated noise.

        """
        g = rng if rng is not None else np.random
        T = n_snapshots if n_snapshots is not None else self.params.T
        return (
            np.sqrt(noise_variance)
            * (np.sqrt(2) / 2)
            * (
                g.standard_normal((self.params.N, T))
                + 1j * g.standard_normal((self.params.N, T))
            )
            + noise_mean
        )

    def signal_creation(self, source_number: int, signal_mean: float = 0, signal_variance: float = 1,
                        rng=None, n_snapshots: int = None):
        """
        Creates signals based on the specified signal nature and parameters.

        Args:
        -----
            signal_mean (float, optional): Mean of the signal. Defaults to 0.
            signal_variance (float, optional): Variance of the signal. Defaults to 1.
            rng (np.random.Generator, optional): Per-sample generator; falls
                back to global np.random when None. sqrt(signal_variance) is a
                post-draw scalar and the draw count is variance-independent, so
                the standardized draw is identical across SNR (common random
                numbers) as long as the seed excludes SNR.
            n_snapshots (int, optional): Snapshot count to generate (Tmax).
                Defaults to self.params.T. Narrowband only.

        Returns:
        --------
            np.ndarray: Created signals.

        Raises:
        -------
            Exception: If the signal type is not defined.
            Exception: If the signal nature is not defined.
        """
        M = source_number
        g = rng if rng is not None else np.random
        T = n_snapshots if n_snapshots is not None else self.params.T
        if self.params.signal_nature == "non-coherent":
            # create M non-coherent signals
            return (
                (np.sqrt(2) / 2)
                * np.sqrt(signal_variance)
                * (
                    g.standard_normal((M, T))
                    + 1j * g.standard_normal((M, T))
                )
                + signal_mean
            )

        elif self.params.signal_nature == "coherent":
            # Coherent signals: same amplitude and phase for all signals
            sig = (
                (np.sqrt(2) / 2)
                * np.sqrt(signal_variance)
                * (
                    g.standard_normal((1, T))
                    + 1j * g.standard_normal((1, T))
                )
                + signal_mean
            )
            return np.repeat(sig, M, axis=0)

        raise Exception(f"signal nature {self.params.signal_nature} is not defined")
