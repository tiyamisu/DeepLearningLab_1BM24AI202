"""Multi-kernel CNN; noise policy is implemented in its training dataset."""
from .multikernel_cnn import MultiKernelCNN


class ExtendedCNN(MultiKernelCNN):
    """Same capacity as original CNN for a controlled augmentation ablation."""
    pass
