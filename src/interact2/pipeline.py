"""
Pipeline Orchestrator Module for INTERACT-2.
Integrates Detection -> Localization -> Search -> Verification -> Commit/Abstain.
"""

from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass

from .theory import Theory
from .detection import AnomalyDetector
from .localization import AbductiveFaultLocalizer
from .search import AGMHypothesisSearch
from .verification import VerificationGate, check_contradictory_evidence, evaluate_regression_bank


@dataclass
class RevisionResult:
    """Complete, auditable record of an INTERACT-2 revision execution."""
    seed: int
    scenario: str
    n_adapt: int
    status: str  # 'COMMIT' or 'ABSTAIN'
    outcome_code: str  # 'OUTCOME_1_SUCCESS', 'OUTCOME_2_ENTANGLED', etc.
    failure_code: Optional[str]

    # Stage 1: Detection
    anomaly_detected: bool
    detection_step: Optional[int]

    # Stage 2: Localization
    localized_culprit: Optional[str]
    localization_confidence: float
    localization_posterior: Dict[str, float]

    # Stage 3: Search
    tier_selected: Optional[int]
    tier_name: Optional[str]
    param_cost: int
    adapt_loss: float

    # Stage 4: Verification
    verification_passed: bool
    delta_regress: float
    acc_generalization: float
    acc_cand_regress: float
    acc_base_regress: float

    # Final Theory
    theory: Theory


class TheoryRevisionPipeline:
    """
    Full Epistemic Pipeline orchestrating autonomous theory revision.
    """

    def __init__(
        self,
        base_theory: Theory,
        detector: AnomalyDetector,
        localizer: AbductiveFaultLocalizer,
        searcher: AGMHypothesisSearch,
        verifier: VerificationGate
    ):
        self.base_theory = base_theory
        self.detector = detector
        self.localizer = localizer
        self.searcher = searcher
        self.verifier = verifier

    def run_revision_cycle(
        self,
        observation_traces: List[Dict[str, Any]],
        adaptation_transitions: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        regression_bank: List[Dict[str, Any]],
        heldout_test_transitions: List[Dict[str, Any]],
        scenario_name: str = "scenario1_aliased",
        rollout_stability_programs: Optional[List[Dict[str, Any]]] = None,
        accumulate_cusum: bool = False,
    ) -> RevisionResult:
        """
        Execute the complete autonomous revision cycle.
        """
        seed = self.base_theory.seed
        n_adapt = len(adaptation_transitions)

        # -------------------------------------------------------------
        # 1. ABSTENTION PRE-CHECK: EVIDENCE INTEGRITY
        # -------------------------------------------------------------
        if n_adapt < 3:
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='ABSTAIN', outcome_code='OUTCOME_4_ABSTAIN',
                failure_code='ABSTAIN_INSUFFICIENT_EVIDENCE',
                anomaly_detected=False, detection_step=None,
                localized_culprit=None, localization_confidence=0.0,
                localization_posterior={},
                tier_selected=None, tier_name=None, param_cost=0, adapt_loss=1.0,
                verification_passed=False, delta_regress=0.0,
                acc_generalization=0.0, acc_cand_regress=0.0, acc_base_regress=0.0,
                theory=self.base_theory.clone()
            )

        if check_contradictory_evidence(adaptation_transitions):
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='ABSTAIN', outcome_code='OUTCOME_4_ABSTAIN',
                failure_code='ABSTAIN_CONTRADICTORY_DATA',
                anomaly_detected=False, detection_step=None,
                localized_culprit=None, localization_confidence=0.0,
                localization_posterior={},
                tier_selected=None, tier_name=None, param_cost=0, adapt_loss=1.0,
                verification_passed=False, delta_regress=0.0,
                acc_generalization=0.0, acc_cand_regress=0.0, acc_base_regress=0.0,
                theory=self.base_theory.clone()
            )

        # -------------------------------------------------------------
        # 2. STAGE 1: ANOMALY DETECTION
        # -------------------------------------------------------------
        if accumulate_cusum or (
            observation_traces and all(len(tr.get('program', '')) == 1 for tr in observation_traces)
        ):
            anomaly_flag, first_flagged_step, _ = self.detector.monitor_traces_stream(observation_traces)
        else:
            anomaly_flag = False
            first_flagged_step = None
            for trace in observation_traces:
                prog = trace['program']
                states = [tuple(s) for s in trace['states']]
                flag, step, _ = self.detector.monitor_trajectory(prog, states)
                if flag:
                    anomaly_flag = True
                    first_flagged_step = step
                    break

        if not anomaly_flag:
            # Stationary inertia: zero anomaly -> evaluate regression bank honestly and commit no-op
            acc_base_reg, _, _ = evaluate_regression_bank(
                self.base_theory, self.base_theory, regression_bank
            )
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='COMMIT', outcome_code='OUTCOME_INERTIA_PASS',
                failure_code=None,
                anomaly_detected=False, detection_step=None,
                localized_culprit=None, localization_confidence=0.0,
                localization_posterior={},
                tier_selected=None, tier_name='NO_OP_INERTIA', param_cost=0, adapt_loss=0.0,
                verification_passed=True, delta_regress=0.0,
                acc_generalization=0.0, acc_cand_regress=acc_base_reg, acc_base_regress=acc_base_reg,
                theory=self.base_theory.clone()
            )

        # -------------------------------------------------------------
        # 3. STAGE 2: ABDUCTIVE FAULT LOCALIZATION
        # -------------------------------------------------------------
        loc_res = self.localizer.localize(observation_traces, is_teacher_forced=True)
        culprit = loc_res['culprit']
        confidence = loc_res['confidence']
        posterior = loc_res['posterior']

        if culprit is None or not loc_res['is_confident']:
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='ABSTAIN', outcome_code='OUTCOME_4_ABSTAIN',
                failure_code='ABSTAIN_AMBIGUOUS_FAULT',
                anomaly_detected=True, detection_step=first_flagged_step,
                localized_culprit=None, localization_confidence=confidence,
                localization_posterior=posterior,
                tier_selected=None, tier_name=None, param_cost=0, adapt_loss=1.0,
                verification_passed=False, delta_regress=0.0,
                acc_generalization=0.0, acc_cand_regress=0.0, acc_base_regress=0.0,
                theory=self.base_theory.clone()
            )

        # -------------------------------------------------------------
        # 4. STAGE 3: HIERARCHICAL HYPOTHESIS SEARCH
        # -------------------------------------------------------------
        search_res = self.searcher.execute_search(culprit, adaptation_transitions)

        if not search_res['success']:
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='ABSTAIN', outcome_code='OUTCOME_3_EXPRESSIVITY_LIMIT',
                failure_code='ABSTAIN_EXPRESSIVITY_LIMIT',
                anomaly_detected=True, detection_step=first_flagged_step,
                localized_culprit=culprit, localization_confidence=confidence,
                localization_posterior=posterior,
                tier_selected=None, tier_name=None, param_cost=0,
                adapt_loss=search_res.get('final_loss', 1.0),
                verification_passed=False, delta_regress=0.0,
                acc_generalization=0.0, acc_cand_regress=0.0, acc_base_regress=0.0,
                theory=self.base_theory.clone()
            )

        candidate_theory = search_res['candidate_theory']
        tier_sel = search_res['tier']
        tier_nm = search_res['tier_name']
        p_cost = search_res['param_cost']
        a_loss = search_res['adapt_loss']

        # -------------------------------------------------------------
        # 5. STAGE 4: AUTOMATED VERIFICATION GATE
        # -------------------------------------------------------------
        ver_res = self.verifier.verify_candidate(
            base_theory=self.base_theory,
            candidate_theory=candidate_theory,
            culprit_action=culprit,
            regression_bank=regression_bank,
            heldout_test_transitions=heldout_test_transitions,
            rollout_stability_programs=rollout_stability_programs
        )

        if not ver_res['verified']:
            fail_code = ver_res['failure_reason']
            outcome = 'OUTCOME_2_ENTANGLED' if fail_code == 'ERR_VER_REGRESS' else 'OUTCOME_OVERFIT'
            return RevisionResult(
                seed=seed, scenario=scenario_name, n_adapt=n_adapt,
                status='ABSTAIN', outcome_code=outcome,
                failure_code=fail_code,
                anomaly_detected=True, detection_step=first_flagged_step,
                localized_culprit=culprit, localization_confidence=confidence,
                localization_posterior=posterior,
                tier_selected=tier_sel, tier_name=tier_nm, param_cost=p_cost, adapt_loss=a_loss,
                verification_passed=False, delta_regress=ver_res.get('delta_regress', 0.0),
                acc_generalization=ver_res.get('acc_generalization', 0.0),
                acc_cand_regress=ver_res.get('acc_cand_regress', 0.0),
                acc_base_regress=ver_res.get('acc_base_regress', 0.0),
                theory=self.base_theory.clone()
            )

        # -------------------------------------------------------------
        # 6. STAGE 5: COMMIT REVISED THEORY
        # -------------------------------------------------------------
        return RevisionResult(
            seed=seed, scenario=scenario_name, n_adapt=n_adapt,
            status='COMMIT', outcome_code='OUTCOME_1_SUCCESS',
            failure_code=None,
            anomaly_detected=True, detection_step=first_flagged_step,
            localized_culprit=culprit, localization_confidence=confidence,
            localization_posterior=posterior,
            tier_selected=tier_sel, tier_name=tier_nm, param_cost=p_cost, adapt_loss=a_loss,
            verification_passed=True, delta_regress=ver_res['delta_regress'],
            acc_generalization=ver_res['acc_generalization'],
            acc_cand_regress=ver_res['acc_cand_regress'],
            acc_base_regress=ver_res['acc_base_regress'],
            theory=candidate_theory
        )
