"""
Automated Scientific & LaTeX Verification Audit for INTERACT Manuscript.

Checks:
1. All required source files, vector PDFs, PNGs (Figures 1-7), and modular tables (Tables 1-6 + 4B) exist.
2. All \\ref{...} resolve to defined \\label{...} and all labels are referenced.
3. All \\cite{...} resolve to references.bib and all bib entries are cited.
4. Model parameter counts (56,736 Executor; 55,430 Programmer; 96 Codebook) match real PyTorch modules.
5. Stale/retracted manuscript claims or undefined internal acronyms are absent.
6. Every key empirical statistic from JSON artifacts (including E5 closure) matches tables and prose.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.models.codebook import VectorQuantizer  # noqa: E402
from src.models.networks import ProgramExecutor, TheoryProgrammer  # noqa: E402


def _read_all_tex(sub_dir: Path) -> Dict[str, str]:
    files = {"interact_manuscript.tex": (sub_dir / "interact_manuscript.tex").read_text(encoding="utf-8")}
    for tbl in sorted((sub_dir / "tables").glob("*.tex")):
        files[f"tables/{tbl.name}"] = tbl.read_text(encoding="utf-8")
    return files


def verify_package() -> List[str]:
    failures: List[str] = []
    sub_dir = repo_root / "manuscript"

    required_figs = [
        "figure1_pipeline",
        "figure2_neo_forensics",
        "figure3_latent_geometry",
        "figure4_e3_grounding",
        "figure5_e4_factorial",
        "figure6_evidence_boundary",
        "figure7_equivariant_closure",
        "figure8_equivariant_domains",
    ]
    for stem in required_figs:
        for ext in (".pdf", ".png"):
            p = sub_dir / "figures" / f"{stem}{ext}"
            if not p.exists() or p.stat().st_size == 0:
                failures.append(f"Missing or empty figure asset: {p}")

    required_tables = [
        "table1_neo_forensics.tex",
        "table2_e3.tex",
        "table3_e4_design.tex",
        "table4_e4_results.tex",
        "table4b_e4_confirmation.tex",
        "table5_claim_boundary.tex",
        "table6_equivariant_stage2.tex",
        "table7_extended_domains.tex",
    ]
    for tbl in required_tables:
        p = sub_dir / "tables" / tbl
        if not p.exists() or p.stat().st_size == 0:
            failures.append(f"Missing or empty table file: {p}")

    tex_map = _read_all_tex(sub_dir)
    main_tex = tex_map["interact_manuscript.tex"]
    combined_tex = "\n".join(tex_map.values())

    for tbl in required_tables:
        if f"tables/{tbl}" not in main_tex and f"tables/{tbl[:-4]}" not in main_tex:
            failures.append(f"Table {tbl} is not \\input in interact_manuscript.tex")

    labels: Set[str] = set(re.findall(r"\\label\{([^}]+)\}", combined_tex))
    refs: Set[str] = set(re.findall(r"\\ref\{([^}]+)\}", combined_tex))
    missing_labels = sorted(refs - labels)
    unused_labels = sorted(labels - refs)
    if missing_labels:
        failures.append(f"Undefined \\ref labels: {missing_labels}")
    if unused_labels:
        failures.append(f"Unreferenced \\label definitions: {unused_labels}")

    bib_text = (sub_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys: Set[str] = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_groups = re.findall(r"\\cite\{([^}]+)\}", combined_tex)
    cited_keys: Set[str] = {k.strip() for grp in cite_groups for k in grp.split(",") if k.strip()}
    missing_cites = sorted(cited_keys - bib_keys)
    uncited_bib = sorted(bib_keys - cited_keys)
    if missing_cites:
        failures.append(f"Undefined citation keys: {missing_cites}")
    if uncited_bib:
        failures.append(f"Uncited entries in references.bib: {uncited_bib}")

    exec_params = sum(p.numel() for p in ProgramExecutor().parameters())
    prog_params = sum(p.numel() for p in TheoryProgrammer().parameters())
    cb_params = sum(p.numel() for p in VectorQuantizer().parameters())
    if exec_params != 56736 or "56,736" not in combined_tex:
        failures.append(f"Executor parameter count mismatch: live={exec_params}")
    if prog_params != 55430 or "55,430" not in combined_tex:
        failures.append(f"Programmer parameter count mismatch: live={prog_params}")
    if cb_params != 96 or "96" not in combined_tex:
        failures.append(f"Codebook parameter count mismatch: live={cb_params}")

    forbidden_patterns = [
        r"first 100 updates",
        r"Off-by-one index mismatch",
        r"schematic normal",
        r"INTERACT-1A",
        r"INTERACT-2",
        r"Outcome D",
        r"TODO",
        r"FIXME",
    ]
    for pat in forbidden_patterns:
        if re.search(pat, combined_tex, flags=re.IGNORECASE):
            failures.append(f"Forbidden stale/placeholder/jargon string matched: {pat!r}")

    if re.search(r"(?<!\d)0\.00\\%", tex_map.get("tables/table5_claim_boundary.tex", "")):
        failures.append("Table 5 still claims 0.00% legacy baseline accuracy instead of 2.44%.")

    legacy = json.loads((repo_root / "results/summaries/gridworld_alpha033_multiseed_summary.json").read_text())
    e4 = json.loads((repo_root / "experiments/e4_factorial_multiplicity/results/E4_FINAL_RESULTS.json").read_text())
    conf = json.loads((repo_root / "results/e4_confirmation_suite/e4_confirmation_summary.json").read_text())
    rdg = json.loads((repo_root / "results/relative_displacement_grounding/metrics/control_matrix_evaluation_report.json").read_text())
    e5 = json.loads((repo_root / "results/e5_equivariant_closure/e5_closure_summary.json").read_text())
    e6 = json.loads((repo_root / "results/e6_extended_domains/e6_extended_summary.json").read_text())

    expected_tokens = [
        f"{legacy['methods']['NEO']['comp_transf_mean'] * 100:.2f}",
        f"{e4['condition_aggregates']['C1']['acc_cardinal_mean']:.2f}",
        f"{e4['condition_aggregates']['C3']['acc_cardinal_mean']:.2f}",
        f"{e4['condition_aggregates']['C4']['acc_cardinal_mean']:.2f}",
        f"{conf['expanded_n10_factorial_log_ce']['stats']['C1']['mean']:.2f}",
        f"{conf['expanded_n10_factorial_log_ce']['stats']['C4']['mean']:.2f}",
        f"{conf['strict_target_disjoint_holdout_n3']['stats']['C4_strict']['mean']:.2f}",
        f"{conf['equivariant_positive_control']['mean']:.2f}",
        f"{rdg['aggregates']['C2']['M4_native_otib_transfer']['mean']:.2f}",
        f"{e5['stage1_film_mlp']['E5A_equivariant_cnn']['stats']['acc_cardinal']['mean']:.2f}",
        f"{e5['otib_stage2_n10k']['S0_standard_vae_joint']['stats']['comp_transf']['mean']:.2f}",
        f"{e5['otib_stage2_n10k']['S1_equiv_cnn_vae_joint']['stats']['comp_transf']['mean']:.2f}",
        f"{e5['otib_stage2_n10k']['S3A_equiv_cnn_stage2_decoupled']['stats']['comp_transf']['mean']:.2f}",
        f"{e5['otib_stage2_n10k']['S3_equiv_linear_stage2_decoupled']['stats']['comp_transf']['mean']:.2f}",
        f"{e6['domains']['arena']['otib']['equivariant_staged']['stats']['comp_transf']['mean']:.2f}",
        f"{e6['domains']['arena']['otib']['equivariant_joint']['stats']['comp_transf']['mean']:.2f}",
        f"{e6['domains']['arithmetic']['stage1_film_mlp']['equiv_linear']['stats']['acc_cardinal']['mean']:.2f}",
        f"{e6['domains']['arithmetic']['otib']['equivariant_staged_amortized']['stats']['comp_transf']['mean']:.2f}",
        f"{e6['domains']['arithmetic']['otib']['equivariant_neo_search']['stats']['comp_transf']['mean']:.2f}",
    ]
    for tok in expected_tokens:
        if tok not in combined_tex:
            failures.append(f"Missing verified empirical statistic '{tok}' in LaTeX manuscript/tables.")

    rep_path = repo_root / "results/repaired_baseline_v2/gridworld_alpha033_multiseed_summary.json"
    if not rep_path.exists():
        failures.append(f"Missing repaired baseline summary: {rep_path}")
    else:
        rep = json.loads(rep_path.read_text())
        rep_tok = f"{rep['methods']['NEO']['comp_transf_mean'] * 100:.2f}"
        if rep_tok not in combined_tex:
            failures.append(f"Missing repaired NEO Comp OOD statistic '{rep_tok}' in LaTeX manuscript/tables.")

    return failures


def main() -> None:
    failures = verify_package()
    if failures:
        print("VERIFICATION FAILED:")
        for item in failures:
            print(f"  [FAIL] {item}")
        sys.exit(1)
    print("VERIFICATION PASSED: All 8 figures, 8 tables, cross-references, citations, model specs, and E1-E6 JSON claims verified cleanly.")


if __name__ == "__main__":
    main()
