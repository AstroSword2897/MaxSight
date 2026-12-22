#!/usr/bin/env python3
"""Canonical product pipeline runner. Dispatches to train, validate, export, package, smoke per docs/productization/03_pipeline_declutter_map.md."""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _run(cmd: list, env=None) -> int:
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


def cmd_train(args) -> int:
    script = REPO / "scripts" / "ops" / "train_maxsight.py"
    if not script.exists():
        print("train_maxsight.py not found", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script)]
    if getattr(args, "data_dir", None):
        cmd += ["--data-dir", args.data_dir]
    if getattr(args, "checkpoint_dir", None):
        cmd += ["--checkpoint-dir", args.checkpoint_dir]
    if getattr(args, "config", None):
        cmd += ["--config", args.config]
    if getattr(args, "epochs", None) is not None:
        cmd += ["--epochs", str(args.epochs)]
    if getattr(args, "batch_size", None) is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if getattr(args, "device", None):
        cmd += ["--device", args.device]
    cmd += args.extra or []
    return _run(cmd)


def cmd_validate(args) -> int:
    # Run test suite first.
    pytest_args = ["tests/", "-v", "--tb=short"]
    if getattr(args, "skip_export_tests", False):
        pytest_args += ["--ignore=tests/test_export_validation.py"]
    if getattr(args, "no_x", False):
        pass
    else:
        pytest_args += ["-x"]
    code = _run([sys.executable, "-m", "pytest"] + pytest_args)
    if code != 0:
        return code
    if getattr(args, "data", False):
        script = REPO / "scripts" / "ops" / "validate_data_pipeline.py"
        if script.exists():
            code = _run([sys.executable, str(script)])
            if code != 0:
                return code
    if getattr(args, "checkpoint", None):
        ckpt = Path(args.checkpoint)
        if ckpt.exists():
            # Quick load + forward pass.
            sys.path.insert(0, str(REPO))
            import torch
            from ml.models.maxsight_cnn import create_model

            from ml.training.checkpoint_io import load_model_weights

            model = create_model()
            load_model_weights(model, ckpt)
            model.eval()
            x = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                out = model(x)
            print("Checkpoint load and forward pass OK.")
        else:
            print(f"Checkpoint not found: {ckpt}", file=sys.stderr)
            return 1
    return 0


def cmd_export(args) -> int:
    cmd = [sys.executable, "-m", "ml.training.export", "--device", "cpu"]
    if getattr(args, "checkpoint", None):
        cmd += ["--checkpoint", args.checkpoint]
    if getattr(args, "format", None):
        cmd += ["--format", args.format]
    if getattr(args, "output", None):
        cmd += ["--output", args.output]
    return _run(cmd)


def cmd_package(args) -> int:
    script = REPO / "scripts" / "ops" / "export_for_xcode.py"
    if not script.exists():
        print("export_for_xcode.py not found", file=sys.stderr)
        return 1
    ckpt = getattr(args, "checkpoint", None) or "checkpoints/final_model.pt"
    out = getattr(args, "output", None) or "maxsight_ios_bundle"
    return _run([sys.executable, str(script), ckpt, out])


def cmd_transfer(args) -> int:
    """Transfer T2 (or compatible) checkpoint into T5; save initial T5 checkpoint for fine-tuning."""
    try:
        import torch
        import yaml
        from ml.models.maxsight_cnn import CapabilityTier, TierConfig, create_model
        from ml.training.transfer_learning import TierTransferManager
    except ImportError as e:
        print(f"Transfer failed: {e}", file=sys.stderr)
        return 1
    source = Path(getattr(args, "source", "") or "")
    if not source.exists():
        print(f"Source checkpoint not found: {source}", file=sys.stderr)
        return 1
    config_path = getattr(args, "config", None) and Path(args.config)
    transfer_config = {}
    if config_path and config_path.exists():
        with open(config_path) as f:
            transfer_config = yaml.safe_load(f) or {}
    target_dir = Path(
        transfer_config.get("target", {}).get("checkpoint_dir", "checkpoints/t5_temporal_transfer")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "t5_from_t2_init.pt"
    model = create_model(tier_config=TierConfig.for_tier(CapabilityTier.T5_TEMPORAL))
    manager = TierTransferManager(source, model, transfer_config.get("transfer", {}))
    if not manager.validate_source_checkpoint():
        print("Source checkpoint validation failed.", file=sys.stderr)
        return 1
    stats = manager.transfer_weights(strict=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 0,
            "val_loss": float("inf"),
            "transfer_stats": stats,
        },
        target_path,
    )
    print(
        f"Transferred T2 -> T5; saved to {target_path}. Fine-tune with: run.py train --resume-from {target_path} ..."
    )
    return 0


def cmd_gate(args) -> int:
    """Run pre-flight gates: train-loop contracts, runtime contracts, and optionally pre-SageMaker."""
    gates = {
        "train_loop": REPO / "scripts" / "infra" / "validate_train_loop_contracts.py",
        "runtime": REPO / "scripts" / "infra" / "validate_runtime_contracts.py",
        "stage_a_isolation": REPO / "scripts" / "infra" / "validate_stage_a_isolation.py",
        "pre_sagemaker": REPO / "scripts" / "infra" / "pre_sagemaker_gate.py",
    }
    targets = getattr(args, "checks", None) or list(gates.keys())
    overall = 0
    for name in targets:
        script = gates.get(name)
        if script is None:
            print(f"Unknown gate: {name}", file=sys.stderr)
            overall = 1
            continue
        if not script.exists():
            print(f"Gate script not found (skipping): {script}", file=sys.stderr)
            continue
        code = _run([sys.executable, str(script)])
        if code != 0:
            print(f"Gate FAILED: {name}", file=sys.stderr)
            overall = code
        else:
            print(f"Gate OK: {name}")
    return overall


def cmd_certify(args) -> int:
    """Run safety-gate CI and optionally sign only when all_passed."""
    script = REPO / "scripts" / "infra" / "run_safety_gate_ci.py"
    out = Path(args.output)
    cmd = [
        sys.executable,
        str(script),
        "--output",
        str(out),
        "--platform",
        args.platform,
    ]
    if getattr(args, "artifact", None):
        cmd += ["--artifact", args.artifact]
    if getattr(args, "ground_truth_manifest", None):
        cmd += ["--ground-truth-manifest", args.ground_truth_manifest]
    if getattr(args, "hazard_gt", False):
        cmd.append("--hazard-gt")
    if getattr(args, "tools_missing", False):
        cmd.append("--tools-missing")
    code = _run(cmd)
    if code != 0:
        print("certify: manifest not all_passed — refuse to sign", file=sys.stderr)
        return code
    if not getattr(args, "sign", False):
        return 0
    import json

    from ml.infra.artifact_signing import ManifestNotAllPassedError, SigningKeyError, sign_artifact

    manifest = json.loads(out.read_text(encoding="utf-8"))
    artifact = Path(args.artifact) if args.artifact else None
    if artifact is None or not artifact.is_file():
        print("certify: --artifact required to sign", file=sys.stderr)
        return 1
    if args.release_number is None:
        print("certify: --release-number required to sign", file=sys.stderr)
        return 1
    try:
        # <artifact>.sig.json is written next to the artifact: that is where devices look for it.
        sig = sign_artifact(artifact, manifest, release_number=args.release_number)
    except (ManifestNotAllPassedError, SigningKeyError, ValueError) as exc:
        print(f"certify: {exc}", file=sys.stderr)
        return 1
    print(f"certify: signed {sig}")
    return 0


def cmd_smoke(args) -> int:
    script = REPO / "scripts" / "ops" / "smoke_train.py"
    if not script.exists():
        print("smoke_train.py not found", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script), "--force-cpu"]
    if getattr(args, "epochs", None) is not None:
        cmd += ["--epochs", str(args.epochs)]
    code = _run(cmd)
    if code != 0:
        return code
    # Quick inference smoke: create model and one forward.
    sys.path.insert(0, str(REPO))
    import torch
    from ml.models.maxsight_cnn import create_model

    model = create_model()
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        model(x)
    print("Smoke: training + inference OK.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="MaxSight canonical product pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train production model")
    p_train.add_argument("--data-dir", required=True, help="Data root")
    p_train.add_argument("--checkpoint-dir", default="./checkpoints")
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument(
        "--config", help="YAML config (e.g. ml/training/configs/t2_hybrid_vit.yaml)"
    )
    p_train.add_argument("extra", nargs="*", help="Extra args for train_maxsight.py")

    # validate
    p_val = sub.add_parser("validate", help="Run tests and optional checkpoint/data checks")
    p_val.add_argument("--checkpoint", help="Optional checkpoint to load and run one forward")
    p_val.add_argument("--data", action="store_true", help="Run validate_data_pipeline.py")
    p_val.add_argument(
        "--skip-export-tests",
        action="store_true",
        help="Skip test_export_validation (JIT trace can be flaky per docs/status.md)",
    )

    # export
    p_exp = sub.add_parser("export", help="Export checkpoint to CoreML/JIT/ONNX/ExecuTorch")
    p_exp.add_argument("--checkpoint", required=True)
    p_exp.add_argument(
        "--format", choices=["jit", "coreml", "onnx", "executorch"], default="coreml"
    )
    p_exp.add_argument("--output", required=True)

    # package
    p_pkg = sub.add_parser("package", help="Build Xcode-ready bundle")
    p_pkg.add_argument("--checkpoint", default="checkpoints/final_model.pt")
    p_pkg.add_argument("--output", default="maxsight_ios_bundle")

    # transfer
    p_xfer = sub.add_parser(
        "transfer", help="Transfer T2 checkpoint into T5; save init checkpoint for fine-tuning"
    )
    p_xfer.add_argument(
        "--source", required=True, help="Path to T2 (or compatible) checkpoint .pth/.pt"
    )
    p_xfer.add_argument("--config", help="Path to t2_to_t5_transfer.yaml (optional)")

    # certify
    p_cert = sub.add_parser(
        "certify",
        help="Run fail-closed safety-gate CI; optional sign only if all_passed",
    )
    p_cert.add_argument("--output", required=True, help="Manifest JSON path")
    p_cert.add_argument("--platform", default="torch_ref")
    p_cert.add_argument("--artifact", help="Artifact path for hashing/signing")
    p_cert.add_argument("--ground-truth-manifest", help="Human-reviewed hazard ground truth manifest (JSONL)")
    p_cert.add_argument("--hazard-gt", action="store_true", help="Deprecated: requires --ground-truth-manifest")
    p_cert.add_argument("--tools-missing", action="store_true")
    p_cert.add_argument("--sign", action="store_true", help="Sign only when all_passed")
    p_cert.add_argument(
        "--release-number", type=int, help="Required with --sign; higher than every release before it"
    )

    # smoke
    p_smoke = sub.add_parser("smoke", help="Short training + inference sanity")
    p_smoke.add_argument("--epochs", type=int, default=2)

    # gate
    p_gate = sub.add_parser(
        "gate", help="Run pre-flight CI gates (train_loop, runtime, pre_sagemaker)"
    )
    p_gate.add_argument(
        "--checks",
        nargs="*",
        choices=["train_loop", "runtime", "stage_a_isolation", "pre_sagemaker"],
        help="Gates to run (default: all)",
    )

    args = parser.parse_args()
    if args.command == "train":
        return cmd_train(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "export":
        return cmd_export(args)
    if args.command == "package":
        return cmd_package(args)
    if args.command == "transfer":
        return cmd_transfer(args)
    if args.command == "certify":
        return cmd_certify(args)
    if args.command == "smoke":
        return cmd_smoke(args)
    if args.command == "gate":
        return cmd_gate(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
