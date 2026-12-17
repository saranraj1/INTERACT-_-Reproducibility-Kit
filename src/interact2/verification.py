"""
Verification Gate and Abstention Module for INTERACT-2.
Enforces the 3-part verification test (Regression, Generalization, Rollout Stability)
and formal 5-trigger abstention policy.
"""

from typing import List, Dict, Tuple, Optional, Any
from .theory import Theory


def evaluate_regression_bank(
    base_theory: Theory,
    candidate_theory: Theory,
    regression_bank: List[Dict[str, Any]],
) -> Tuple[float, float, float]:
    """Evaluate base and candidate accuracies on `regression_bank` and return (base_acc, cand_acc, delta)."""
    base_regress_correct = 0
    cand_regress_correct = 0
    n_regress = len(regression_bank)

    for item in regression_bank:
        start_pos = tuple(item['start_pos'])
        act = item['action']
        true_pos = tuple(item['target_pos'])

        if base_theory.predict_next_pos(start_pos, act) == true_pos:
            base_regress_correct += 1
        if candidate_theory.predict_next_pos(start_pos, act) == true_pos:
            cand_regress_correct += 1

    acc_base = base_regress_correct / n_regress if n_regress > 0 else 1.0
    acc_cand = cand_regress_correct / n_regress if n_regress > 0 else 1.0
    return acc_base, acc_cand, (acc_base - acc_cand)


class VerificationGate:
    """
    Automated Verification Gate enforcing regression invariance, held-out
    generalization, and rollout stability before committing any theory edit.
    """

    def __init__(
        self,
        equiv_margin: float = 0.025,
        generalization_threshold: float = 0.50
    ):
        self.epsilon_equiv = equiv_margin
        self.gen_threshold = generalization_threshold

    def verify_candidate(
        self,
        base_theory: Theory,
        candidate_theory: Theory,
        culprit_action: str,
        regression_bank: List[Dict[str, Any]],
        heldout_test_transitions: List[Dict[str, Any]],
        rollout_stability_programs: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate candidate theory against the three verification tests.
        """
        # -------------------------------------------------------------
        # TEST 1: REGRESSION BANK INVARIANCE
        # -------------------------------------------------------------
        acc_base_regress, acc_cand_regress, delta_regress = evaluate_regression_bank(
            base_theory, candidate_theory, regression_bank
        )
        passes_regression = (delta_regress <= self.epsilon_equiv)

        if not passes_regression:
            return {
                'verified': False,
                'status': 'REJECT',
                'failure_reason': 'ERR_VER_REGRESS',
                'delta_regress': delta_regress,
                'acc_cand_regress': acc_cand_regress,
                'acc_base_regress': acc_base_regress
            }

        # -------------------------------------------------------------
        # TEST 2: HELDOUT MECHANISM GENERALIZATION
        # -------------------------------------------------------------
        cand_gen_correct = 0
        n_gen = len(heldout_test_transitions)

        for item in heldout_test_transitions:
            start_pos = tuple(item['start_pos'])
            act = item['action']
            true_pos = tuple(item['target_pos'])

            cand_pred = candidate_theory.predict_next_pos(start_pos, act)
            if cand_pred == true_pos:
                cand_gen_correct += 1

        acc_gen = cand_gen_correct / n_gen if n_gen > 0 else 0.0
        passes_generalization = (acc_gen >= self.gen_threshold)

        if not passes_generalization:
            return {
                'verified': False,
                'status': 'REJECT',
                'failure_reason': 'ERR_VER_OVERFIT',
                'acc_generalization': acc_gen,
                'delta_regress': delta_regress
            }

        # -------------------------------------------------------------
        # TEST 3: ROLLOUT STABILITY (If programs provided)
        # -------------------------------------------------------------
        passes_rollout = True
        delta_pre = 0.0

        if rollout_stability_programs is not None and len(rollout_stability_programs) > 0:
            pre_base_correct = 0
            pre_cand_correct = 0
            pre_total = 0

            for item in rollout_stability_programs:
                prog = item['program']
                states = [tuple(s) for s in item['states']]
                aff_idx = item.get('first_affected_timestep', len(prog))

                # Evaluate pre-intervention steps
                for t in range(min(aff_idx, len(prog))):
                    s_curr = states[t]
                    act = prog[t]
                    s_next = states[t + 1]

                    p_base = base_theory.predict_next_pos(s_curr, act)
                    p_cand = candidate_theory.predict_next_pos(s_curr, act)

                    pre_total += 1
                    if p_base == s_next:
                        pre_base_correct += 1
                    if p_cand == s_next:
                        pre_cand_correct += 1

            if pre_total > 0:
                acc_pre_base = pre_base_correct / pre_total
                acc_pre_cand = pre_cand_correct / pre_total
                delta_pre = acc_pre_base - acc_pre_cand
                passes_rollout = (delta_pre <= 0.000)

            if not passes_rollout:
                return {
                    'verified': False,
                    'status': 'REJECT',
                    'failure_reason': 'ERR_ROLLOUT_UNST',
                    'delta_pre': delta_pre,
                    'acc_generalization': acc_gen,
                    'delta_regress': delta_regress
                }

        return {
            'verified': True,
            'status': 'COMMIT',
            'delta_regress': delta_regress,
            'acc_cand_regress': acc_cand_regress,
            'acc_base_regress': acc_base_regress,
            'acc_generalization': acc_gen,
            'delta_pre': delta_pre
        }


def check_contradictory_evidence(
    adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> bool:
    """Check if adaptation dataset contains deterministic contradictions (same start, different target)."""
    seen = {}
    for start_pos, target_pos in adaptation_data:
        if start_pos in seen:
            if seen[start_pos] != target_pos:
                return True
        else:
            seen[start_pos] = target_pos
    return False
