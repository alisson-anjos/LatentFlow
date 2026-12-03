"""Image operations as graph nodes.

``base`` defines what an operation is and keeps the registry; each other module holds one family of
operations. Registering an operation is all it takes: its node, parameters and executor follow from the class.
"""

from latentflow.transforms.base import OPERATIONS, AppliedOp, ImageOp, apply_ops, output_size
from latentflow.transforms import channels, color, compose, filters, geometry  # noqa: F401  (registration)

__all__ = ["OPERATIONS", "AppliedOp", "ImageOp", "apply_ops", "output_size"]
