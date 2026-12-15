from .extract_model_info import extract_model_info, extract_resnn_model_info
from .eclipsE import ECLipsE
from .eclipsE_fast import ECLipsE_Fast
from .local_lipschitz import get_lip_estimates as compute_local_lip
from .resnn_core import ResNNLipschitzEstimator
import torch
import numpy as np

class LipConstEstimator():
    def __init__(
        self,
        model=None,
        weights=None,
        biases=None,
        alphas=None,
        betas=None,
        A=None,
        B=None,
        activation=None,
    ):
        if model is not None and weights is not None:
            raise ValueError("You cannot provide both 'model' and 'weights'. Please provide only one or neither.")
        if model is not None and (A is not None or B is not None):
            raise ValueError("Provide either a ResNN model or branch weights with A and B, not both.")
        self.model = model
        self.resnn_estimator = None
        self.lipConstE = None
        self.lipConstEfast = None
        self.lipConstTrivial = None

        if (A is None) != (B is None):
            raise ValueError("Residual networks require both 'A' and 'B'.")
        if (A is not None or B is not None) and weights is None:
            raise ValueError("Provide branch 'weights' when setting residual matrices A and B.")

        if model is not None and all(hasattr(model, name) for name in ("branch", "A", "B")):
            info = extract_resnn_model_info(model)
            self.weights = info["weights"]
            self.biases = info["biases"]
            self.sizes = info["sizes"]
            self.activations = [info["activation"]] * max(len(self.weights) - 1, 0)
            self.alphas = [0.0] * max(len(self.weights) - 1, 0)
            self.betas = [1.0] * max(len(self.weights) - 1, 0)
            self.num_layers = len(self.weights)
            self.resnn_estimator = ResNNLipschitzEstimator(
                self.weights,
                self.biases,
                info["A"],
                info["B"],
                info["activation"],
            )
            self.network_type = "ResNN"
        elif model is not None:
            extracted_weights, extracted_biases, sizes, activations, alphas, betas, num_layers = extract_model_info(model)
            self.weights = extracted_weights
            self.biases = extracted_biases
            self.sizes = sizes
            self.activations = activations
            self.alphas = alphas
            self.betas = betas
            self.num_layers = num_layers
            self.network_type = "FNN"
        elif weights is not None and A is not None:
            self.resnn_estimator = ResNNLipschitzEstimator(
                weights,
                biases,
                A,
                B,
                activation if activation is not None else "relu",
            )
            self.weights = self.resnn_estimator.weights
            self.biases = self.resnn_estimator.biases
            self.sizes = [tuple(weight.shape) for weight in self.weights]
            self.activations = [self.resnn_estimator.activation] * max(
                len(self.weights) - 1, 0
            )
            self.alphas = [0.0] * max(len(self.weights) - 1, 0)
            self.betas = [1.0] * max(len(self.weights) - 1, 0)
            self.num_layers = len(self.weights)
            self.network_type = "ResNN"
        elif weights is not None and biases is not None:
            self.weights = weights
            self.biases = biases
            self.sizes = None
            self.activations = None
            self.alphas = alphas if alphas is not None else [0] * (len(weights)-1)
            self.betas = betas if betas is not None else [1] * (len(weights)-1)
            self.num_layers = len(weights)
            self.network_type = "FNN"
        elif weights is not None:
            self.weights = weights
            self.biases = [None] * len(weights)
            self.sizes = None
            self.activations = None
            self.alphas = alphas if alphas is not None else [0] * (len(weights)-1)
            self.betas = betas if betas is not None else [1] * (len(weights)-1)
            self.num_layers = len(weights)
            self.network_type = "FNN"
        else:
            self.weights = None
            self.biases = None
            self.sizes = None
            self.activations = None
            self.alphas = None
            self.betas = None
            self.num_layers = 0
            self.network_type = None

    def model_review(self):
        if self.resnn_estimator is not None:
            print('MODEL INFO')
            print(
                f'Residual network: input size = {self.resnn_estimator.weights[0].shape[1]}, '
                f'output size = {self.resnn_estimator.weights[-1].shape[0]}, '
                f'activation = {self.resnn_estimator.activation}.'
            )
        elif self.model is None:
            print('No models detected. Please set a model.')
        else:
            print('MODEL INFO')
            for i_layer in range(self.num_layers):
                print(f'Layer #{i_layer}: input size = {self.sizes[i_layer][1]}, output size = {self.sizes[i_layer][0]}, activation = {self.activations[i_layer]}.')
            print('REMARK: Feedforward estimators apply to fully connected neural networks.')

    def generate_random_weights(self, layers, seed=None):
        self.resnn_estimator = None
        self.network_type = "FNN"
        if seed is not None:
            torch.manual_seed(seed)
        self.weights = []
        for l in range(1, len(layers)):
            self.weights.append(torch.rand([layers[l], layers[l-1]], dtype=torch.float64))
        self.biases = None
        self.sizes = [tuple(weight.shape) for weight in self.weights]
        self.activations = [None] * len(self.weights)
        self.num_layers = len(self.weights)
        self.alphas = [0] * (self.num_layers - 1)
        self.betas = [1] * (self.num_layers - 1)

    def estimate(self, method):
        if any(a > b for a, b in zip(self.alphas, self.betas)):
            raise ValueError("Each alpha must be less than or equal to its corresponding beta (element-wise). Please check your alphas and betas.")
        if method == 'trivial':
            # trivial = 1
            # for i in range(len(self.weights)):
            #     trivial *= torch.linalg.norm(self.weights[i])**2
            # return torch.sqrt(trivial)
            return np.sqrt(np.prod(list([torch.linalg.norm(self.weights[i])**2] for i in range(len(self.weights)))))
        elif method == 'ECLipsE':
            Lip_est, exit_code = ECLipsE(self.weights, self.alphas, self.betas)
            if exit_code == 0:
                return Lip_est
            elif exit_code == 1:
                print('Optimization reached a boundary solution. Falling back to ECLipsE-Fast for the current stage.')
                if any(a * b < 0 for a, b in zip(self.alphas, self.betas)):
                    raise ValueError("Alphas and betas must have the same sign (element-wise) for ECLipsE_Fast.")
            return ECLipsE_Fast(self.weights, self.alphas, self.betas)
        elif method == 'ECLipsE_Fast':
            if any(a * b < 0 for a, b in zip(self.alphas, self.betas)):
                raise ValueError("Alphas and betas must have the same sign (element-wise) for ECLipsE_Fast.")
            return ECLipsE_Fast(self.weights, self.alphas, self.betas)
        else:
            print('INVALID METHOD')

    def estimate_gen_local(self, center, epsilon, actv='relu', algo='Fast'):
        """
        Compute local Lipschitz constant estimate for a neural network using ECLipsE-Gen-Local.
        
        Args:
            center: Center point for local region (d0 x 1 or flat array)
            epsilon: Radius of local region
            actv: Activation function name ('relu', 'leakyrelu', 'sigmoid', 'tanh', 'elu', 'silu', 'swish', 'softplus')
            biases: List of bias vectors (each is di x 1). If None, assumes zero biases.
            algo: Algorithm to use ('Acc', 'Fast', or 'CF')
        
        Returns:
            tuple: (Lip, time_used, ext)
                - Lip: Lipschitz constant estimate
                - time_used: Computation time
                - ext: Exit code (0 = success, -1 = failure)
        """
        if any(a > b for a, b in zip(self.alphas, self.betas)):
            raise ValueError("Each alpha must be less than or equal to its corresponding beta (element-wise). Please check your alphas and betas.")
        if algo == 'CF' and any(a * b < 0 for a, b in zip(self.alphas, self.betas)):
            raise ValueError("Alphas and betas must have the same sign (element-wise) for ECLipsE-Gen-Local CF. Try using 'Fast' or 'Acc' instead.")
        return compute_local_lip(self.weights, center, epsilon, actv, self.biases, algo)

    def estimate_resnn_global(self, algo='Fast'):
        """Return ``(bound, elapsed_seconds, info)`` for a global ResNN bound."""
        if self.resnn_estimator is None:
            raise ValueError("No residual network is configured. Provide a ResNN model or A and B.")
        return self.resnn_estimator.estimate(scope='global', algo=algo)

    def estimate_resnn_local(self, center, epsilon, algo='Fast'):
        """Return ``(bound, elapsed_seconds, info)`` for a local ResNN bound."""
        if self.resnn_estimator is None:
            raise ValueError("No residual network is configured. Provide a ResNN model or A and B.")
        return self.resnn_estimator.estimate(
            scope='local', center=center, epsilon=epsilon, algo=algo
        )
