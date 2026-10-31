"""Subspace-Net 
Details
----------
Name: system_model.py
Authors: D. H. Shmuel
Created: 01/10/21
Edited: 02/06/23

Purpose:
--------
This script defines the SystemModel class for defining the settings of the DoA estimation system model.
"""

# Imports
import numpy as np


from src.steering_vector_generator import SteeringVectorGenerator
from src.sparse_array import get_array_locations, get_virtual_ula_array
from src.config.simulation_config import SystemModelParams


def load_antenna_pattern(file_path: str):
    """Measured antenna pattern -> (azimuth [deg], phase [deg], gain [dB]).

    The file holds three blank-line-separated blocks with one row per azimuth: the
    azimuth grid, then the per-element phase and the per-element gain.
    """
    with open(file_path, 'r') as f:
        blocks = f.read().strip().split('\n\n')
    azimuth, phase, amps = (np.genfromtxt(b.splitlines(), delimiter=' ', dtype=float) for b in blocks)
    return azimuth, phase, amps


class SystemModel(object):
    def __init__(self, system_model_params: SystemModelParams):
        """Class used for defining the settings of the system model.

        Attributes:
        -----------
            field_type (str): Field environment approximation type. Only "Far" is supported.
            signal_type (str): Signals type. Only "NarrowBand" is supported.
            N (int): Number of sensors.
            M (int): Number of sources.
            dist_array_elems (dict): Distance between array elements, keyed by signal type.
            array (np.ndarray): Array of sensor locations.

        Methods:
        --------
            define_scenario_params(): Defines the signal_type parameters.
            create_array(): Creates the array of sensor locations.
            steering_vec(theta: np.ndarray, f: float = 1, array_form: str = "ULA",
                eta: float = 0, geo_noise_var: float = 0) -> np.ndarray: Computes the steering vector.

        """
        self.array = None
        self.virtual_array_ula_seg = None

        self.dist_array_elems = None
        if system_model_params.field_type != "Far" or system_model_params.signal_type != "NarrowBand":
            raise ValueError("Only far-field narrowband signals are supported (field_type='Far', "
                             f"signal_type='NarrowBand'); got field_type={system_model_params.field_type!r}, "
                             f"signal_type={system_model_params.signal_type!r}")
        self.is_sparse_array = False if system_model_params.array_form.lower() == 'ula' else True
        self.params = system_model_params
        # Assign signal type parameters
        self.define_scenario_params()

        # # Define array indices
        self.create_array(system_model_params.array_form)

        self.antenna_pattern_data = None
        if self.params.antenna_pattern:
            self.antenna_pattern_data = load_antenna_pattern(self.params.antenna_pattern)

        self.sv_generator = SteeringVectorGenerator(
            array=self.array,
            dist_array_elems=self.dist_array_elems,
            params=self.params,
            pattern_data=self.antenna_pattern_data,
        )


    def define_scenario_params(self):
        """Defines the signal type parameters (narrowband: half-wavelength element spacing)."""
        # distance between array elements
        self.dist_array_elems = {"NarrowBand": 1 / 2}

    def create_array(self, array_form: str):
        """create an array of sensors locations, around to origin."""
        if array_form.lower() == 'ula':
            self.array = np.linspace(0, self.params.N, self.params.N, endpoint=False)
        elif self.is_sparse_array:
            self.array = get_array_locations(array_form)
            self.virtual_array_ula_seg = get_virtual_ula_array(self.array)
        else:
            raise ValueError(f"{array_form} isn't supported")

    def steering_vec(self, theta, *, f: float = 1, rng=None):
        return self.sv_generator.generate(
            theta,
            f=f,
            rng=rng,
        )