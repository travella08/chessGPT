import math


class Value:
    """
    A single number that remembers how it was computed.

    Attributes:
        data: the number itself
        grad: d(output)/d(this value), filled in by output.backward()
        _prev: the Values this one was computed from
        _backward: function that passes this node's grad on to the nodes in _prev
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        """self + other, where other is a Value or a plain number."""
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        """self * other, where other is a Value or a plain number."""
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        """self ** k, where k is a plain int or float (not a Value)."""
        out = Value(self.data ** k, (self,), "**")

        def _backward():
            self.grad += k*self.data**(k-1) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        """e ** self"""
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += math.exp(self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        """tanh(self)"""
        out = Value(math.tanh(self.data), (self,), "tanh")

        def _backward():
            self.grad += (1-math.tanh(self.data)**2) * out.grad
        out._backward = _backward
        return out
    
    def backward(self):
        """Backpropagate from self, filling in .grad for every Value it depends on."""
        order = []  
        visited = set()
        def visit(v):
            if v not in visited:
                visited.add(v)
                for node in v._prev:
                    visit(node)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for n in reversed(order):
            n._backward()
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return -self + other

    def __rtruediv__(self, other):
        return self**-1 * other
