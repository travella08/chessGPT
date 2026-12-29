import random

from chessgpt.engine import Value


class Neuron:
    """tanh(w . x + b)"""

    def __init__(self, nin):
        """
        Args:
            nin: number of inputs

        Weights self.w and bias self.b are drawn uniformly from [-1, 1].
        """
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
    def __call__(self, x):
        """
        Args:
            x: list of nin numbers or Values

        Returns:
            one Value
        """
        res = 0
        for i in range(len(x)):
            res += self.w[i] * x[i]
        res += self.b
        return res.tanh()

    def parameters(self):
        """All trainable Values: weights, then bias."""
        return self.w + [self.b]


class Layer:
    """nout independent neurons that all see the same input."""

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
        
    def __call__(self, x):
        """Returns a list of nout Values, or a single Value when nout is 1."""
        outs = []
        for n in self.neurons:
            outs.append(n(x)) 
        return outs
    def parameters(self):
        params = []
        for n in self.neurons:
            params += n.parameters()
        return params


class MLP:
    """Layers applied one after another. MLP(3, [4, 4, 1]) has 3 inputs and 1 output."""

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params += layer.parameters()
        return params


def train(model, xs, ys, lr=0.05, epochs=100):
    """
    Full-batch gradient descent on the summed squared error.

    Args:
        model: an MLP with one output
        xs: list of input lists
        ys: list of target numbers
        lr: learning rate
        epochs: number of steps

    Returns:
        list of the loss (plain floats) at each step
    """
    losses = []
    for epoch in range(epochs):
        loss = 0
        for x, y in zip(xs, ys):
            pred = model(x)[0]
            loss += (pred - y)**2

        for p in model.parameters():
            p.grad = 0.0

        loss.backward()

        for p in model.parameters():
            p.data -= lr * p.grad

        losses.append(loss.data)
    return losses
