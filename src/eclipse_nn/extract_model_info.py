from torch import nn


def _linear_parameters(layer):
    weight = layer.weight.detach().cpu().clone().double()
    bias = None
    if layer.bias is not None:
        bias = layer.bias.detach().cpu().clone().double().reshape(-1, 1)
    return weight, bias


def _resnn_activation_name(layer):
    if isinstance(layer, nn.ReLU):
        return "relu"
    if isinstance(layer, nn.LeakyReLU) and layer.negative_slope == 0.01:
        return "leakyrelu"
    if isinstance(layer, nn.ELU) and layer.alpha == 1.0:
        return "elu"
    if isinstance(layer, nn.Sigmoid):
        return "sigmoid"
    if isinstance(layer, nn.Tanh):
        return "tanh"
    if isinstance(layer, nn.Softplus):
        if layer.beta == 1.0 and layer.threshold == 20.0:
            return "softplus"
    if isinstance(layer, nn.SiLU):
        return "silu"
    return None


def extract_model_info(model):
    """
    Given a PyTorch model, returns:
    - weights: list of weight tensors
    - biases: list of bias tensors (or None if no bias)
    - sizes: list of weight shapes
    - activations: list of activation function names (or None)
    - num_layers: number of parameterized layers
    """
    weights_list = []
    biases_list = []
    sizes_list = []
    activations_list = []
    alpha_list = []
    beta_list = []

    modules = list(model.modules())[1:]  # skip the top-level model itself

    for i, layer in enumerate(modules):
        if isinstance(layer, (nn.Linear)):
            # Store weights and shapes
            weight, bias = _linear_parameters(layer)
            weights_list.append(weight)
            sizes_list.append(tuple(layer.weight.shape))
            
            # Store biases
            biases_list.append(bias)
            
            # Look ahead for activation
            act_name = None
            if i + 1 < len(modules):
                next_layer = modules[i + 1]
                if isinstance(next_layer, (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU, nn.Softmax)):
                    act_name = next_layer.__class__.__name__
            
            activations_list.append(act_name)
            alpha_list.append(0.0)  # Placeholder for alpha
            beta_list.append(1.0) if act_name != 'Sigmoid' else beta_list.append(0.25)
            
    num_layers = len(weights_list)
    return weights_list, biases_list, sizes_list, activations_list, alpha_list, beta_list, num_layers


def extract_resnn_model_info(model):
    """Extract the branch and residual matrices from ``A z + B f(z)`` models.

    The model must expose ``branch``, ``A``, and ``B`` attributes. The branch
    must contain linear layers separated by one supported, shared activation.
    """
    branch = getattr(model, "branch", None)
    skip_layer = getattr(model, "A", None)
    branch_layer = getattr(model, "B", None)
    if not isinstance(branch, nn.Module):
        raise ValueError("A ResNN model must expose its feedforward branch as 'branch'.")
    if not isinstance(skip_layer, nn.Linear) or not isinstance(branch_layer, nn.Linear):
        raise ValueError("A ResNN model must expose its residual matrices as Linear layers 'A' and 'B'.")

    modules = list(branch.modules())[1:]
    linears = [module for module in modules if isinstance(module, nn.Linear)]
    if not linears:
        raise ValueError("The ResNN branch must contain at least one Linear layer.")

    positions = [modules.index(layer) for layer in linears]
    activations = []
    for module_index in positions[:-1]:
        if module_index + 1 >= len(modules):
            raise ValueError("Every hidden branch Linear layer must be followed by an activation.")
        name = _resnn_activation_name(modules[module_index + 1])
        if name is None:
            raise ValueError(
                "Each hidden branch Linear layer must be followed by a supported activation."
            )
        activations.append(name)

    if len(set(activations)) > 1:
        raise ValueError("The ResNN estimator requires the same activation at every hidden layer.")
    last_module_index = positions[-1]
    if (
        last_module_index + 1 < len(modules)
        and _resnn_activation_name(modules[last_module_index + 1]) is not None
    ):
        raise ValueError("The final branch Linear layer must be affine (no following activation).")

    weights = []
    biases = []
    sizes = []
    for layer in linears:
        weight, bias = _linear_parameters(layer)
        weights.append(weight)
        biases.append(bias)
        sizes.append(tuple(layer.weight.shape))

    skip_weight, _ = _linear_parameters(skip_layer)
    residual_weight, _ = _linear_parameters(branch_layer)
    return {
        "weights": weights,
        "biases": biases,
        "sizes": sizes,
        "A": skip_weight,
        "B": residual_weight,
        "activation": activations[0] if activations else "relu",
    }