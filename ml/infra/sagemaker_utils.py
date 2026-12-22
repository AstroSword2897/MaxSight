"""SageMaker session, role, and job-configuration helpers.

Abstracts the SageMaker SDK so the rest of the codebase can reference
``get_session()`` / ``get_execution_role()`` without touching boto3 directly.

IAM reference: see ``infra/iam/sagemaker_execution_role.json`` for the trust
policy and permission boundaries required by this role. Set SAGEMAKER_ROLE_ARN
to the resolved ARN before running any ``scripts/ops/`` launcher.

Usage
-----
from ml.infra.sagemaker_utils import get_session, get_execution_role, SMConfig

cfg = SMConfig.from_env()
session = get_session(cfg.region)
role = get_execution_role(cfg.role_name_or_arn)
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

from ml.training.observability import cloudwatch_health_metric_definitions

# CloudWatch metrics parsed from ProductionTrainLoop logs (train_loop.py).
TRAINING_METRIC_DEFINITIONS = [
    {"Name": "train:loss", "Regex": r"Train Loss: ([0-9.eE+-]+)"},
    {"Name": "val:loss", "Regex": r"Val Loss: ([0-9.eE+-]+)"},
    {"Name": "val:mAP", "Regex": r"Val mAP: ([0-9.eE+-]+)"},
    {"Name": "val:mAP50", "Regex": r"Val mAP@0.5: ([0-9.eE+-]+)"},
    {"Name": "val:mAP75", "Regex": r"Val mAP@0.75: ([0-9.eE+-]+)"},
    {"Name": "val:precision", "Regex": r"Precision: ([0-9.eE+-]+)"},
    {"Name": "val:recall", "Regex": r"Recall: ([0-9.eE+-]+)"},
    {"Name": "val:f1", "Regex": r"F1: ([0-9.eE+-]+)"},
] + list(cloudwatch_health_metric_definitions())

# AWS has no Python 3.15 image, so every job runs the image built from infra/sagemaker/Dockerfile.
IMAGE_ENV = "MAXSIGHT_SM_IMAGE"

# Where SageMaker mounts things in a training container. Set per training job, not in the image:
# Processing jobs use other paths, and ml/pipeline/sagemaker_config.py lets these variables win.
TRAINING_PATHS = {
    "SM_MODEL_DIR": "/opt/ml/model",
    "SM_OUTPUT_DATA_DIR": "/opt/ml/output/data",
    "SM_CHANNEL_TRAIN": "/opt/ml/input/data/train",
    "SM_CHANNEL_VAL": "/opt/ml/input/data/val",
    "SM_CHANNEL_GOLD": "/opt/ml/input/data/gold",
}


def _csv_env_ids(name: str) -> tuple[str, ...]:
    """Parse comma-separated subnet or security group IDs from an env var."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    return tuple(x.strip() for x in raw.split(",") if x.strip())


@dataclass
class SMConfig:
    """All SageMaker configuration in one place."""

    bucket: str
    prefix: str = "maxsight"
    region: str = "us-east-1"
    role_arn: str = ""
    instance_type_train: str = "ml.g5.2xlarge"
    instance_type_infer: str = "ml.g5.xlarge"
    instance_count: int = 1
    volume_size_gb: int = 100
    max_run_hours: int = 48
    output_s3_prefix: str = ""
    tags: list[dict[str, str]] = field(default_factory=list)
    # VPC-only training/inference: set both SM_SUBNET_IDS and SM_SECURITY_GROUP_IDS (comma-separated).
    subnets: tuple[str, ...] = ()
    security_group_ids: tuple[str, ...] = ()
    # Optional KMS key ARNs for volume and endpoint model artifacts (org policy).
    volume_kms_key_id: str = ""

    @classmethod
    def from_env(cls) -> SMConfig:
        """Load from environment variables (with sensible defaults)."""
        return cls(
            bucket=os.environ.get("MAXSIGHT_S3_BUCKET", "maxsight-ml"),
            prefix=os.environ.get("MAXSIGHT_S3_PREFIX", "maxsight"),
            region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
            role_arn=os.environ.get("SAGEMAKER_ROLE_ARN", ""),
            instance_type_train=os.environ.get("SM_TRAIN_INSTANCE", "ml.g5.2xlarge"),
            instance_type_infer=os.environ.get("SM_INFER_INSTANCE", "ml.g5.xlarge"),
            max_run_hours=int(os.environ.get("SM_MAX_HOURS", "48")),
            subnets=_csv_env_ids("SM_SUBNET_IDS"),
            security_group_ids=_csv_env_ids("SM_SECURITY_GROUP_IDS"),
            volume_kms_key_id=os.environ.get("SM_VOLUME_KMS_KEY_ID", "").strip(),
        )

    @property
    def output_path(self) -> str:
        pfx = self.output_s3_prefix or self.prefix
        return f"s3://{self.bucket}/{pfx}/output"

    @property
    def checkpoint_s3_path(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}/checkpoints"

    @property
    def container_image(self) -> str:
        """Address of our container image; there is no default to fall back to."""
        image = os.environ.get(IMAGE_ENV, "").strip()
        if not image:
            raise RuntimeError(
                f"{IMAGE_ENV} is not set. Build infra/sagemaker/Dockerfile, push it to ECR and set "
                "this to the image address, preferably with its digest (repository@sha256:...)."
            )
        return image

    @property
    def network(self) -> dict[str, list[str]]:
        """Private-network settings, or an empty dict when none are configured."""
        if bool(self.subnets) != bool(self.security_group_ids):
            raise RuntimeError(
                "SM_SUBNET_IDS and SM_SECURITY_GROUP_IDS must both be set, or neither. "
                "Refusing to run outside the private network."
            )
        if not self.subnets:
            return {}
        return {
            "subnets": list(self.subnets),
            "security_group_ids": list(self.security_group_ids),
        }


# ── Session / role ────────────────────────────────────────────────────────────


def get_session(region: str | None = None):
    """Return a SageMaker Session (creates boto3 Session internally)."""
    import boto3  # type: ignore[import-not-found]  # optional AWS dep stubs missing in CI venv
    import sagemaker  # type: ignore

    boto_session = boto3.Session(region_name=region)
    return sagemaker.Session(boto_session=boto_session)


def _assert_role_matches_caller(role_arn: str) -> None:
    """Raise RuntimeError if the role ARN account differs from the caller's AWS account.

    Catches wrong-account deploys before anything is submitted. Skip by setting
    MAXSIGHT_SKIP_ROLE_ASSERT=1 (e.g. intentional cross-account scenarios).
    See infra/iam/sagemaker_execution_role.json for the expected trust policy.
    """
    if os.environ.get("MAXSIGHT_SKIP_ROLE_ASSERT", "").strip() == "1":
        return
    match = re.match(r"arn:aws(?:-[a-z]+)*:iam::(\d+):", role_arn)
    if not match:
        # Non-standard ARN (e.g. GovCloud partition); skip rather than false-positive.
        return
    role_account = match.group(1)
    try:
        import boto3  # type: ignore[import-not-found]  # optional AWS dep stubs missing in CI venv

        caller = boto3.client("sts").get_caller_identity()
        caller_account = caller["Account"]
    except Exception:
        # No credentials available (local dev without AWS config); skip assertion.
        return
    if role_account != caller_account:
        raise RuntimeError(
            f"Role ARN account {role_account} does not match caller account {caller_account}. "
            "Check SAGEMAKER_ROLE_ARN. See infra/iam/sagemaker_execution_role.json. "
            "Set MAXSIGHT_SKIP_ROLE_ASSERT=1 to disable this check for cross-account use."
        )


def get_execution_role(role_arn: str = "") -> str:
    """Return a SageMaker execution role ARN.

    Falls back to the attached IAM role when running inside SageMaker.
    Validates that the resolved ARN belongs to the caller's AWS account unless
    MAXSIGHT_SKIP_ROLE_ASSERT=1. See infra/iam/sagemaker_execution_role.json.
    """
    resolved: str
    if role_arn:
        resolved = role_arn
    else:
        role_env = os.environ.get("SAGEMAKER_ROLE_ARN", "")
        if role_env:
            resolved = role_env
        else:
            try:
                import sagemaker  # type: ignore

                resolved = sagemaker.get_execution_role()
            except Exception:
                raise RuntimeError(
                    "Cannot determine SageMaker execution role. "
                    "Set SAGEMAKER_ROLE_ARN env var or run inside a SageMaker context."
                )
    _assert_role_matches_caller(resolved)
    return resolved


# ── Training job config builder ───────────────────────────────────────────────


def _training_environment(hyperparameters: dict[str, Any]) -> dict[str, str]:
    """SageMaker's mount paths plus one SM_HP_* variable per setting, read by sagemaker_entry.py."""
    settings = {
        f"SM_HP_{key.upper().replace('-', '_')}": str(value)
        for key, value in hyperparameters.items()
        if key != "config"
    }
    return {**TRAINING_PATHS, **settings}


def build_estimator(
    cfg: SMConfig,
    hyperparameters: dict[str, Any],
    *,
    use_spot: bool = False,
    metric_definitions: list[dict[str, str]] | None = None,
    emit_cloudwatch_metrics: bool = True,
):
    """Build a training job that runs the code baked into our container image.

    ``hyperparameters["config"]`` is the tier YAML path inside the repository. The rest are explicit
    overrides of it.
    """
    from sagemaker.estimator import Estimator  # type: ignore

    config = hyperparameters.get("config")
    if not config:
        raise ValueError('hyperparameters["config"] is required: the tier YAML path')

    if metric_definitions is None and emit_cloudwatch_metrics:
        metric_definitions = TRAINING_METRIC_DEFINITIONS

    optional: dict[str, Any] = dict(cfg.network)
    if use_spot:
        optional["use_spot_instances"] = True
        optional["max_wait"] = cfg.max_run_hours * 3600
    if metric_definitions:
        optional["metric_definitions"] = metric_definitions
    if cfg.volume_kms_key_id:
        optional["volume_kms_key"] = cfg.volume_kms_key_id

    return Estimator(
        image_uri=cfg.container_image,
        role=get_execution_role(cfg.role_arn),
        container_entry_point=["python", "-m", "ml.training.sagemaker_entry"],
        container_arguments=["--config", str(config)],
        environment=_training_environment(hyperparameters),
        hyperparameters=hyperparameters,
        instance_type=cfg.instance_type_train,
        instance_count=cfg.instance_count,
        volume_size=cfg.volume_size_gb,
        output_path=cfg.output_path,
        checkpoint_s3_uri=cfg.checkpoint_s3_path,
        sagemaker_session=get_session(cfg.region),
        max_run=cfg.max_run_hours * 3600,
        tags=cfg.tags,
        debugger_hook_config=False,  # needs AWS's own framework images
        **optional,
    )


def build_data_channels(
    cfg: SMConfig,
    *,
    train_s3_uri: str | None = None,
    val_s3_uri: str | None = None,
    gold_index_s3_uri: str | None = None,
) -> dict[str, Any]:
    """Build SageMaker data channel inputs for a training job."""
    from sagemaker.inputs import TrainingInput  # type: ignore

    channels: dict[str, Any] = {}
    if train_s3_uri:
        channels["train"] = TrainingInput(train_s3_uri, content_type="application/json")
    if val_s3_uri:
        channels["val"] = TrainingInput(val_s3_uri, content_type="application/json")
    if gold_index_s3_uri:
        channels["gold"] = TrainingInput(gold_index_s3_uri, content_type="application/json")
    return channels


# ── Endpoint helpers ──────────────────────────────────────────────────────────


def build_model(cfg: SMConfig, model_data_s3: str, *, model_server_workers: int = 1):
    """A servable model: our container image plus a trained model.tar.gz."""
    from sagemaker.model import Model  # type: ignore

    network = cfg.network
    vpc_config = (
        {"Subnets": network["subnets"], "SecurityGroupIds": network["security_group_ids"]}
        if network
        else None
    )
    return Model(
        image_uri=cfg.container_image,
        model_data=model_data_s3,
        role=get_execution_role(cfg.role_arn),
        sagemaker_session=get_session(cfg.region),
        env={"MAXSIGHT_SERVER_WORKERS": str(model_server_workers)},
        vpc_config=vpc_config,
    )


def deploy_model(
    cfg: SMConfig,
    model_data_s3: str,
    endpoint_name: str = "maxsight-inference",
    *,
    model_server_workers: int = 1,
) -> None:
    """Deploy a trained model to a real-time SageMaker endpoint."""
    build_model(cfg, model_data_s3, model_server_workers=model_server_workers).deploy(
        initial_instance_count=1,
        instance_type=cfg.instance_type_infer,
        endpoint_name=endpoint_name,
    )
    logger.info("Endpoint live: %s", endpoint_name)


def get_latest_training_job_output(job_name: str, cfg: SMConfig) -> str:
    """Return the S3 URI for the model.tar.gz from a completed training job."""
    import boto3  # type: ignore[import-not-found]  # optional AWS dep stubs missing in CI venv

    sm = boto3.client("sagemaker", region_name=cfg.region)
    resp = sm.describe_training_job(TrainingJobName=job_name)
    return resp["ModelArtifacts"]["S3ModelArtifacts"]


# ── Spot-instance resume helper ───────────────────────────────────────────────


def checkpoint_s3_uri_for_run(cfg: SMConfig, run_id: str) -> str:
    return f"{cfg.checkpoint_s3_path}/{run_id}"


def latest_checkpoint_key(cfg: SMConfig, run_id: str) -> str | None:
    """Find the most recent checkpoint key for a run in S3."""
    from ml.infra.s3_client import S3Client

    client = S3Client(cfg.bucket, cfg.prefix)
    keys = client.list_checkpoints(run_id)
    if not keys:
        return None
    return sorted(keys)[-1]
