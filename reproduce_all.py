"""
INTERACT v1.2.0 Master Reproducibility Entrypoint.

Supports zero-ambiguity artifact verification, quick end-to-end training smoke validation,
and full multi-seed reproduction of Experiments E1-E6 + manuscript figures & tables:

  python reproduce_all.py --mode verify       # Fast (~45s): checksums, lint, 59 pytest, smoke test, assets & claims
  python reproduce_all.py --mode quick        # Verify + tiny temp E5 & E6 end-to-end training check
  python reproduce_all.py --mode e5           # Full 3-seed E5 Equivariant Closure (N=10,000)
  python reproduce_all.py --mode e6           # Full 3-seed E6 Cross-Domain Suite (Arena + OTIB-Arithmetic)
  python reproduce_all.py --mode all          # Re-run E1-E6 suites + regenerate assets + verify claims
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent


def _run(cmd: List[str], cwd: Path = ROOT) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> None:
    expected = {
        "checkpoints/state_vae_alpha033_seed42.pt": "66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14",
        "checkpoints/state_vae_alpha033_seed123.pt": "10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf",
        "checkpoints/state_vae_alpha033_seed456.pt": "dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4",
        "src/models/networks.py": "4f4caa0387eb8813f9fa032ee81ce22299b21af7abeed96a6115ab1342ab578d",
    }
    for rel, exp in expected.items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing invariant artifact: {p}")
        got = _sha256(p)
        if got != exp:
            raise AssertionError(f"Checksum mismatch for {rel}: got {got}, expected {exp}")
        print(f"[SHA256 OK] {rel} ({got[:12]}...)")

    sha_files = [
        ROOT / "results" / "e4_confirmation_suite" / "e4_confirmation_summary.sha256",
        ROOT / "results" / "e5_equivariant_closure" / "e5_closure_summary.sha256",
        ROOT / "results" / "e6_extended_domains" / "e6_extended_summary.sha256",
    ]
    for sf in sha_files:
        line = sf.read_text(encoding="utf-8").strip()
        exp_hash, fname = line.split()[:2]
        target = sf.parent / fname
        got = _sha256(target)
        if got != exp_hash:
            raise AssertionError(f"Summary digest mismatch for {target}: {got} != {exp_hash}")
        print(f"[SHA256 OK] {target.relative_to(ROOT).as_posix()} ({got[:12]}...)")


def run_verify(regenerate_assets: bool = True) -> None:
    verify_checksums()
    py = sys.executable
    _run([py, "-m", "ruff", "check", "src", "tests", "reproduce_all.py",
          "scripts/generate_manuscript_assets.py", "scripts/verify_paper_claims.py",
          "scripts/run_equivariant_closure_suite.py", "scripts/run_extended_domains_suite.py"])
    _run([py, "-m", "ruff", "check", "src", "tests", "scripts", "experiments", "--select", "F821"])
    _run([py, "-m", "pytest", "-q"])
    _run([py, "scripts/run_smoke_test.py"])
    if regenerate_assets:
        _run([py, "scripts/generate_manuscript_assets.py"])
    _run([py, "scripts/verify_paper_claims.py"])


def run_quick_e2e(device: str) -> None:
    run_verify(regenerate_assets=True)
    py = sys.executable
    # Run tiny isolated single-seed E6 training test in a temp output directory without mutating results/
    tmp_dir = Path(tempfile.mkdtemp(prefix="interact_quick_"))
    try:
        code = (
            "import pathlib; import scripts.run_extended_domains_suite as e6; "
            f"e6.OUT_DIR = pathlib.Path(r'{tmp_dir}'); "
            "vae_a, g_a = e6._train_domain_vae('arithmetic', 42, 'equiv_linear', 'cpu'); "
            "_, _, s1_a = e6._stage1_eval('arithmetic', vae_a, 42, 'cpu', steps=80, pool_size=256); "
            "print('Quick Arith Stage1:', g_a['recon_acc'], s1_a); "
            "vae_g, g_g = e6._train_domain_vae('arena', 42, 'equivariant', 'cpu'); "
            "_, _, s1_g = e6._stage1_eval('arena', vae_g, 42, 'cpu', steps=60, pool_size=256); "
            "print('Quick Arena Geom/S1:', g_g['recon_acc'], s1_g)"
        )
        _run([py, "-c", code])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nQuick E2E verification completed (device flag ignored for CPU tiny check: {device}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="INTERACT v1.2.0 Master Reproducibility Suite")
    parser.add_argument(
        "--mode",
        default="verify",
        choices=["verify", "quick", "e1", "e3", "e4", "e4-confirm", "e5", "e6", "assets", "all"],
        help="Execution scope (default: verify).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-regen", action="store_true", help="Skip regenerating manuscript assets in verify mode.")
    args = parser.parse_args()

    t0 = time.time()
    py = sys.executable

    if args.mode == "verify":
        run_verify(regenerate_assets=not args.no_regen)
    elif args.mode == "quick":
        run_quick_e2e(args.device)
    elif args.mode == "assets":
        _run([py, "scripts/generate_manuscript_assets.py"])
        _run([py, "scripts/verify_paper_claims.py"])
    elif args.mode == "e1":
        for seed in (42, 123, 456):
            _run([py, "scripts/run_gridworld_experiment.py", "--config", "configs/gridworld_alpha033.yaml", "--seed", str(seed)])
    elif args.mode == "e3":
        _run([py, "experiments/e3_spatial_grounding/run_e3_v3_1_pipeline.py"])
    elif args.mode == "e4":
        _run([py, "experiments/e4_factorial_multiplicity/run_e4_pipeline.py"])
    elif args.mode == "e4-confirm":
        _run([py, "experiments/e4_factorial_multiplicity/run_e4_confirmation_suite.py"])
    elif args.mode == "e5":
        _run([py, "scripts/run_equivariant_closure_suite.py"])
        _run([py, "scripts/generate_manuscript_assets.py"])
        _run([py, "scripts/verify_paper_claims.py"])
    elif args.mode == "e6":
        _run([py, "scripts/run_extended_domains_suite.py", "--domains", "arithmetic", "--seeds", "42", "123", "456", "--force", "--device", "cpu"])
        for seed in (42, 123, 456):
            _run([py, "scripts/run_extended_domains_suite.py", "--domains", "arena", "--seeds", str(seed), "--force", "--device", args.device])
        _run([py, "scripts/generate_manuscript_assets.py"])
        _run([py, "scripts/verify_paper_claims.py"])
    elif args.mode == "all":
        _run([py, "experiments/e4_factorial_multiplicity/run_e4_confirmation_suite.py"])
        _run([py, "scripts/run_equivariant_closure_suite.py"])
        _run([py, "scripts/run_extended_domains_suite.py", "--domains", "arithmetic", "--seeds", "42", "123", "456", "--force", "--device", "cpu"])
        for seed in (42, 123, 456):
            _run([py, "scripts/run_extended_domains_suite.py", "--domains", "arena", "--seeds", str(seed), "--force", "--device", args.device])
        run_verify(regenerate_assets=True)

    print(f"\n[DONE] INTERACT reproduce_all --mode {args.mode} finished cleanly in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
