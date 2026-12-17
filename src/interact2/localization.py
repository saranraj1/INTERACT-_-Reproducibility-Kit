"""
Abductive Fault Localization Module for INTERACT-2.
Implements Step-Conditional Likelihood Ratio (SCLR) credit assignment with
first-failure masking to isolate anomalous primitive mechanisms without oracle labels.
"""

from typing import List, Dict, Any

from .theory import Theory


class AbductiveFaultLocalizer:
    """
    Abductive Fault Localizer computing SCLR across an observation window of failing traces.
    """

    def __init__(
        self,
        theory: Theory,
        confidence_threshold: float = 0.80,
        laplace_smoothing: float = 0.50
    ):
        self.theory = theory
        self.gamma_loc = confidence_threshold
        self.eps0 = laplace_smoothing
        self.primitives = ['U', 'R', 'D', 'L']

    def localize(
        self,
        trace_window: List[Dict[str, Any]],
        is_teacher_forced: bool = True
    ) -> Dict[str, Any]:
        """
        Compute Step-Conditional Likelihood Ratio for each primitive across observed traces.
        Each trace in trace_window is a dict:
          'program': str,
          'states': List[Tuple[int, int]] of length len(program) + 1
        """
        n_fail = {p: 0 for p in self.primitives}
        n_total = {p: 0 for p in self.primitives}

        for trace in trace_window:
            program = trace['program']
            states = [tuple(s) for s in trace['states']]
            l_prog = len(program)

            # Find first divergence timestep t*
            t_star = None
            step_evaluations = []
            for t in range(l_prog):
                s_curr = states[t]
                act = program[t]
                s_next_true = states[t + 1]
                pred_pos = self.theory.predict_next_pos(s_curr, act)
                is_divergent = (pred_pos != s_next_true)
                step_evaluations.append((act, is_divergent))
                if is_divergent and t_star is None:
                    t_star = t

            # Step inclusion: If teacher-forced, include all steps.
            # If open-loop, apply First-Failure Masking (include only steps t <= t*).
            for t, (act, is_div) in enumerate(step_evaluations):
                if not is_teacher_forced and t_star is not None and t > t_star:
                    continue  # Mask out post-divergence steps
                n_total[act] += 1
                if is_div:
                    n_fail[act] += 1

        total_failures = sum(n_fail.values())
        if total_failures == 0:
            # No observed failures: return uniform uninformative posterior (no trial-count bias)
            uniform = 1.0 / len(self.primitives)
            return {
                'culprit': None,
                'confidence': uniform,
                'is_confident': False,
                'posterior': {p: uniform for p in self.primitives},
                'lambda_scores': {p: 1.0 for p in self.primitives},
                'counts_fail': n_fail,
                'counts_total': n_total,
                'num_traces_analyzed': len(trace_window)
            }

        # Compute Step-Conditional Likelihood Ratios (SCLR)
        lambda_scores = {}
        for p in self.primitives:
            k_a = n_fail[p]
            n_a = n_total[p]

            k_not_a = sum(n_fail[other] for other in self.primitives if other != p)
            n_not_a = sum(n_total[other] for other in self.primitives if other != p)

            p_fail_given_a = (k_a + self.eps0) / (n_a + 2.0 * self.eps0)
            p_fail_given_not_a = (k_not_a + self.eps0) / (n_not_a + 2.0 * self.eps0)

            lambda_scores[p] = float(p_fail_given_a / p_fail_given_not_a)

        # Normalize into posterior distribution over primitives
        sum_lambda = sum(lambda_scores.values())
        posterior = {p: float(lambda_scores[p] / sum_lambda) for p in self.primitives}

        best_primitive = max(self.primitives, key=lambda p: posterior[p])
        confidence = float(posterior[best_primitive])

        is_confident = (confidence >= self.gamma_loc)
        culprit = best_primitive if is_confident else None

        return {
            'culprit': culprit,
            'confidence': confidence,
            'is_confident': is_confident,
            'posterior': posterior,
            'lambda_scores': lambda_scores,
            'counts_fail': n_fail,
            'counts_total': n_total,
            'num_traces_analyzed': len(trace_window)
        }
