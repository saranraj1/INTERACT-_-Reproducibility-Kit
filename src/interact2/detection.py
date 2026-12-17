"""
Anomaly Detection Module for INTERACT-2.
Implements the Joint Perceptual-Latent Residual and CUSUM sequential test
calibrated strictly on stationary baseline observations.
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np

from src.data.gridworld import pos_to_tensor, tensor_to_pos
from .theory import Theory


def compute_step_residual(
    theory: Theory,
    x_t: Tuple[int, int],
    action_char: str,
    x_next_true: Tuple[int, int],
    alpha_disc: float = 0.70
) -> Tuple[float, float, float]:
    """
    Compute joint perceptual-latent discrepancy:
    delta = 0.70 * delta_coord + 0.30 * delta_nll
    Returns (delta, delta_coord, delta_nll).
    """
    x_tensor = pos_to_tensor(x_t[0], x_t[1]).unsqueeze(0).to(theory.device)
    s = theory.encode(x_tensor)
    s_next = theory.forward_step(s, action_char)
    y_hat_dist = theory.decode(s_next)  # (1, 1, 10, 10)

    # 1. Coordinate error: I(pred != true)
    pred_pos = tensor_to_pos(y_hat_dist.squeeze(0))
    delta_coord = 1.0 if (pred_pos != x_next_true) else 0.0

    # 2. Categorical NLL on true coordinate
    true_r, true_c = x_next_true
    flat_dist = y_hat_dist.view(-1)
    grid_size = int(np.sqrt(flat_dist.numel()))
    true_idx = true_r * grid_size + true_c
    prob_true = float(flat_dist[true_idx].item())
    delta_nll = float(-np.log(max(prob_true, 1e-12)))

    # Normalized combination
    delta = float(alpha_disc * delta_coord + (1.0 - alpha_disc) * min(delta_nll, 10.0))
    return delta, float(delta_coord), delta_nll


def calibrate_cusum_threshold(
    theory: Theory,
    stationary_trajectories: List[Dict[str, Any]],
    alpha_disc: float = 0.70,
    quantile: float = 0.999
) -> Dict[str, Any]:
    """
    Calibrate CUSUM reference slack k_ref and threshold tau_detect from
    held-out stationary baseline trajectories (N=600 under Condition T).
    Strictly isolated from any post-intervention data.
    """
    all_residuals = []
    traj_residuals = []

    for traj_data in stationary_trajectories:
        prog = traj_data['program']
        states = traj_data['states']  # List of [r, c] length L+1
        residuals = []
        for t in range(len(prog)):
            curr_pos = tuple(states[t])
            action = prog[t]
            next_pos = tuple(states[t + 1])
            delta, _, _ = compute_step_residual(theory, curr_pos, action, next_pos, alpha_disc=alpha_disc)
            residuals.append(delta)
            all_residuals.append(delta)
        traj_residuals.append(residuals)

    mean_delta = float(np.mean(all_residuals))
    std_delta = float(np.std(all_residuals))
    k_ref = float(mean_delta + 0.5 * std_delta)

    # Compute maximum CUSUM statistic per stationary trajectory
    s_max_list = []
    for residuals in traj_residuals:
        s_m = 0.0
        s_max = 0.0
        for delta in residuals:
            s_m = max(0.0, s_m + delta - k_ref)
            if s_m > s_max:
                s_max = s_m
        s_max_list.append(s_max)

    tau_detect = float(np.quantile(s_max_list, quantile))
    # Guarantee a minimal positive floor
    tau_detect = max(tau_detect, 0.50)

    return {
        'num_calibration_trajectories': len(stationary_trajectories),
        'mean_residual': mean_delta,
        'std_residual': std_delta,
        'k_ref': k_ref,
        'tau_detect': tau_detect,
        'quantile_target': quantile,
        'max_calibration_cusum': float(np.max(s_max_list))
    }


calibrate_detection_threshold = calibrate_cusum_threshold


class AnomalyDetector:
    """
    Sequential Anomaly Detector applying calibrated CUSUM on runtime observations.
    """

    def __init__(
        self,
        theory: Theory,
        k_ref: float,
        tau_detect: float,
        alpha_disc: float = 0.70
    ):
        self.theory = theory
        self.k_ref = k_ref
        self.tau_detect = tau_detect
        self.alpha_disc = alpha_disc
        self.s_cusum = 0.0
        self.step_history: List[float] = []

    def reset(self) -> None:
        """Reset internal CUSUM filter state."""
        self.s_cusum = 0.0
        self.step_history.clear()

    def process_step(
        self,
        curr_pos: Tuple[int, int],
        action: str,
        next_pos: Tuple[int, int]
    ) -> Tuple[bool, float, float]:
        """
        Process single transition. Returns (is_anomalous, delta, current_cusum).
        """
        delta, _, _ = compute_step_residual(
            self.theory, curr_pos, action, next_pos, alpha_disc=self.alpha_disc
        )
        self.s_cusum = max(0.0, self.s_cusum + delta - self.k_ref)
        self.step_history.append(self.s_cusum)
        is_anomalous = (self.s_cusum >= self.tau_detect)
        return is_anomalous, delta, self.s_cusum

    def monitor_trajectory(
        self,
        program: str,
        states: List[Tuple[int, int]],
        reset_state: bool = True,
    ) -> Tuple[bool, Optional[int], List[float]]:
        """
        Monitor a complete trajectory.
        Returns (anomaly_flag, first_flagged_timestep, cusum_trajectory).
        When `reset_state=False`, accumulates CUSUM sequentially across traces.
        """
        if reset_state:
            self.reset()
        for t in range(len(program)):
            flag, delta, cusum = self.process_step(states[t], program[t], states[t + 1])
            if flag:
                return True, t, list(self.step_history)
        return False, None, list(self.step_history)

    def monitor_traces_stream(
        self,
        traces: List[Dict[str, Any]],
    ) -> Tuple[bool, Optional[int], List[float]]:
        """Monitor a list of observation traces sequentially without resetting CUSUM per length-1 trace."""
        self.reset()
        global_step = 0
        for trace in traces:
            prog = trace['program']
            states = [tuple(s) for s in trace['states']]
            for t in range(len(prog)):
                flag, _, _ = self.process_step(states[t], prog[t], states[t + 1])
                if flag:
                    return True, global_step, list(self.step_history)
                global_step += 1
        return False, None, list(self.step_history)
