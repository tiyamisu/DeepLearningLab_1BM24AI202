"""Adam optimizer implemented with NumPy arrays."""
import numpy as np


class Adam:
    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8):
        if learning_rate <= 0 or epsilon <= 0 or not (0 <= beta1 < 1) or not (0 <= beta2 < 1):
            raise ValueError("invalid Adam hyperparameters")
        self.learning_rate = float(learning_rate)
        self.beta1, self.beta2, self.epsilon = float(beta1), float(beta2), float(epsilon)
        self.step_count = 0
        self.first_moment = {}
        self.second_moment = {}

    def step(self, parameters, gradients):
        if parameters.keys() != gradients.keys():
            raise ValueError("parameter and gradient names must match")
        self.step_count += 1
        for name, param in parameters.items():
            grad = gradients[name]
            if grad.shape != param.shape:
                raise ValueError(f"gradient shape mismatch for {name}")
            if name not in self.first_moment:
                self.first_moment[name] = np.zeros_like(param)
                self.second_moment[name] = np.zeros_like(param)
            m, v = self.first_moment[name], self.second_moment[name]
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * np.square(grad)
            m_hat = m / (1.0 - self.beta1 ** self.step_count)
            v_hat = v / (1.0 - self.beta2 ** self.step_count)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
