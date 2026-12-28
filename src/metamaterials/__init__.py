"""Physical contrastive learning in non-reciprocal elastic metamaterial chains."""

from .params import (
    PhysicsConfig,
    NetworkParams,
    WIRING_MODES,
    assemble_active_matrix,
    assemble_stiffness_matrix,
    make_initial_params,
)
from .solver import (
    ForwardResult,
    compute_motor_torque,
    solve_forward,
    solve_forward_ivp,
    solve_forward_rk4,
    solve_linear_static,
    solve_batch_equilibrium,
    check_reciprocity,
    check_bistability,
)
from .metrics import (
    compute_eigenvalues,
    gershgorin_disks,
    gershgorin_margins,
    evaluate_mse,
    cosine_similarity,
    compute_switching_barrier,
)
from .tasks import (
    TargetPair,
    TaskSpec,
    make_task_a,
    make_task_b,
    make_task_c_dataset,
    make_task_d,
)
from .learning import (
    TrainConfig,
    EpochLog,
    TrainResult,
    train_local_contrastive,
    train_local_contrastive_batch,
    train_centralized_oracle_scipy,
    train_centralized_oracle_torch,
)
from .realism import RealismConfig, apply_hardware_realism
from .calibration import (
    CalibrationData,
    CalibratedUnitModel,
    calibrate_chain,
    generate_synthetic_calibration_data,
)
from .fast_backend import (
    get_fast_lib,
    solve_forward_cpp_rk4,
    train_batch_cpp_rk4,
    run_continual_learning_cpp,
)
from .lattice2d import (
    LatticeGraph,
    make_1d_chain_graph,
    make_2d_square_graph,
    make_2d_triangulated_graph,
    train_graph_local_batch,
    train_graph_oracle_torch_batch,
)
from .nonlinear_tasks import (
    run_mechanical_xor_experiment,
    run_trained_locomotion_experiment,
    run_multiattractor_string_experiment,
    compute_string_minimum_work_path,
)
from .cad_generator import (
    MATERIALS,
    HingeCADDesign,
    design_flexural_hinge,
    export_cad_bundle,
)

__all__ = [
    "PhysicsConfig",
    "NetworkParams",
    "WIRING_MODES",
    "assemble_active_matrix",
    "assemble_stiffness_matrix",
    "make_initial_params",
    "ForwardResult",
    "compute_motor_torque",
    "solve_forward",
    "solve_forward_ivp",
    "solve_forward_rk4",
    "solve_linear_static",
    "solve_batch_equilibrium",
    "check_reciprocity",
    "check_bistability",
    "compute_eigenvalues",
    "gershgorin_disks",
    "gershgorin_margins",
    "evaluate_mse",
    "cosine_similarity",
    "compute_switching_barrier",
    "TargetPair",
    "TaskSpec",
    "make_task_a",
    "make_task_b",
    "make_task_c_dataset",
    "make_task_d",
    "TrainConfig",
    "EpochLog",
    "TrainResult",
    "train_local_contrastive",
    "train_local_contrastive_batch",
    "train_centralized_oracle_scipy",
    "train_centralized_oracle_torch",
    "RealismConfig",
    "apply_hardware_realism",
    "CalibrationData",
    "CalibratedUnitModel",
    "calibrate_chain",
    "generate_synthetic_calibration_data",
]
