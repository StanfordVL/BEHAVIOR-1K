"""Launch sizes for deterministic Newton kernels."""

from mujoco_warp._src import solver

# Each reduction uses one block per world. These sizes fix the floating-point
# reduction trees, so changing them can change the replay trajectory.
LINE_SEARCH_THREADS = 256
CHOLESKY_THREADS = 128
GRADIENT_THREADS = 128

# Use the same row groups as MuJoCo Warp for both J.T @ f and the Hessian.
# The grid strides over all rows, so the group count only limits parallelism.
LANES_PER_GROUP = solver._JTDAJ_THREADS_PER_GROUP
GROUPS_PER_WORLD = 256

# Bound the quadratic work of pairwise ranking. Larger lists use merge sort.
# Each thread combines several comparisons into one integer atomic update.
RANK_WINDOW = 2048
COMPARISONS_PER_THREAD = 8
