"""Subspace-Net 
Details
----------
Name: models.py
Authors: Dor Haim Shmuel, Arad Gast
Created: 01/10/21
Edited: 29/05/24
"""

from src.system_model import SystemModel
from src.models_pack.sparse_net import SparseNet
from src.models_pack.PC_DUNES import PC_DUNES
from src.models_pack.dunes import DUNES
from src.models_pack.subspace_representation_learning import SubspaceRepresentationLearning


class ModelGenerator(object):
    """
    Generates an instance of the desired model, according to model configuration parameters.
    Attributes:
            model_type(str): The network type
            system_model_params(SystemModelParams): the system model parameters.
            model_params(dict): The parameters for the model.
            model(nn.Module) : An instance of the model
    """

    def __init__(self):
        """
        Initialize ModelParams object.
        """
        self.model_type: str = str(None)
        self.system_model: SystemModel = None
        self.model_params: dict = None

    def set_model_type(self, model_type: str):
        """
        Set the model type.

        Parameters:
            model_type (str): The model type.

        Returns:
            ModelGenerator: The updated ModelGenerator object.

        Raises:
            ValueError: If model type is not provided.
        """
        if not isinstance(model_type, str):
            raise ValueError(
                "ModelGenerator.set_model_type: model type has not been provided"
            )
        self.model_type = model_type
        return self

    def set_system_model(self, system_model: SystemModel):
        """
        Set the system model.

        Parameters:
            system_model (SystemModel): The system model.

        Returns:
            ModelGenerator: The updated ModelParams object.

        Raises:
            ValueError: If system_model is not provided.
        """
        if not isinstance(system_model, SystemModel):
            raise ValueError(
                "ModelGenerator.set_system_model: system model params has not been provided"
            )
        self.system_model = system_model
        return self

    def set_model_params(self, model_params: dict):
        """
        Set the model params.

        Parameters:
            model_params (dict): The model's parameters.

        Returns:
            ModelGenerator: The updated ModelParams object.

        Raises:
            ValueError: If model type is not provided.
        """
        if not isinstance(model_params, dict):
            raise ValueError(
                "ModelGenerator.set_model_params: model params has not been provided"
            )
        self.model_params = model_params
        return self

    def set_model(self):
        """
        Set the model based on the model type and system model parameters.

        Parameters:
            system_model_params (SystemModelParams): The system model parameters.

        Returns:
            ModelParams: The updated ModelParams object.

        Raises:
            Exception: If the model type is not defined.
        """
        if self.model_type.startswith("SparseNet"):
            self.__set_sparse_net()
        elif self.model_type.startswith("DUNES"):
            self.__set_dunes()
        elif self.model_type.startswith("PC_DUNES"):
            self.__set_pc_dunes()
        elif self.model_type.startswith("SRL"):
            self.__set_srl()
        else:
            raise Exception(f"ModelGenerator.set_model: Model type {self.model_type} is not defined")

        return self

    def __set_sparse_net(self):
        self.model = SparseNet(system_model=self.system_model, **self.model_params)

    def __set_pc_dunes(self):
        self.model = PC_DUNES(system_model=self.system_model, **self.model_params)

    def __set_srl(self):
        self.model = SubspaceRepresentationLearning(
            system_model=self.system_model,
            **self.model_params,
        )

    def __set_dunes(self):
        self.model = DUNES(system_model=self.system_model, **self.model_params)
