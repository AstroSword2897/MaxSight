"""What the launchers send to SageMaker: one image, private network and keys, both data channels.

The SDK classes are replaced by recorders, so nothing reaches AWS. Where the real SDK is installed,
each recorder also checks its arguments against the real signature.
"""

from __future__ import annotations

import inspect
import sys
import types
from importlib import import_module
from importlib.util import find_spec

import pytest
import scripts.ops.sagemaker_deploy as deploy_script
import scripts.ops.sagemaker_processing_submit as processing_script
import scripts.ops.sagemaker_train as train_script
from ml.infra import sagemaker_utils
from ml.infra.sagemaker_utils import SMConfig, build_estimator, deploy_model

IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/maxsight:abc"
ROLE = "arn:aws:iam::123456789012:role/Test"
CONFIG = "ml/training/configs/t0_baseline.yaml"
SDK_CLASSES = {
    "sagemaker.estimator": ["Estimator"],
    "sagemaker.model": ["Model"],
    "sagemaker.processing": ["ScriptProcessor", "ProcessingInput", "ProcessingOutput"],
    "sagemaker.network": ["NetworkConfig"],
    "sagemaker.inputs": ["TrainingInput"],
}


def _recorder(name: str, calls: dict, real: type | None):
    def check(method: str, args: tuple, kwargs: dict) -> None:
        if real is None:
            return
        signature = inspect.signature(getattr(real, method))
        signature.bind(None, *args, **kwargs)
        unknown = set(kwargs) - set(signature.parameters)
        assert not unknown, f"{name}.{method} does not declare {unknown}"

    class Recorder:
        def __init__(self, *args, **kwargs):
            check("__init__", args, kwargs)
            calls[name] = kwargs
            self.kwargs = kwargs

        def _call(self, method, *args, **kwargs):
            check(method, args, kwargs)
            calls[f"{name}.{method}"] = {"args": args, **kwargs}
            return self

        def deploy(self, *args, **kwargs):
            # The real method also accepts **kwargs, which would hide a misspelt argument.
            return self._call("deploy", *args, **kwargs)

        def fit(self, *args, **kwargs):
            return self._call("fit", *args, **kwargs)

        def run(self, *args, **kwargs):
            return self._call("run", *args, **kwargs)

        def transformer(self, *args, **kwargs):
            return self._call("transformer", *args, **kwargs)

        def transform(self, *args, **kwargs):
            calls[f"{name}.transform"] = kwargs

    return Recorder


@pytest.fixture
def calls(monkeypatch):
    recorded: dict = {}
    have_sdk = find_spec("sagemaker") is not None
    if not have_sdk:
        monkeypatch.setitem(sys.modules, "sagemaker", types.ModuleType("sagemaker"))
    for module_name, names in SDK_CLASSES.items():
        real = import_module(module_name) if have_sdk else None
        fake = types.ModuleType(module_name)
        for name in names:
            setattr(fake, name, _recorder(name, recorded, getattr(real, name, None)))
        monkeypatch.setitem(sys.modules, module_name, fake)
    session = object()
    for module in (sagemaker_utils, processing_script):
        monkeypatch.setattr(module, "get_session", lambda region=None: session)
    monkeypatch.setenv("MAXSIGHT_SM_IMAGE", IMAGE)
    monkeypatch.setenv("MAXSIGHT_SKIP_ROLE_ASSERT", "1")
    monkeypatch.setenv("SM_SUBNET_IDS", "subnet-a,subnet-b")
    monkeypatch.setenv("SM_SECURITY_GROUP_IDS", "sg-1")
    monkeypatch.setenv("SM_VOLUME_KMS_KEY_ID", "key-1")
    monkeypatch.setenv("SAGEMAKER_ROLE_ARN", ROLE)
    monkeypatch.setenv("MAXSIGHT_S3_BUCKET", "bucket")
    return recorded


def _run(monkeypatch, script, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["script", *argv])
    return script.main()


def _train(monkeypatch, tmp_path, *argv: str) -> int:
    monkeypatch.setattr(train_script, "S3Client", lambda **_: None)
    root = ("--medallion-root", str(tmp_path))
    return _run(monkeypatch, train_script, "--config", CONFIG, *root, *argv)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_image_is_an_error(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MAXSIGHT_SM_IMAGE", raising=False)
    else:
        monkeypatch.setenv("MAXSIGHT_SM_IMAGE", value)

    with pytest.raises(RuntimeError, match="MAXSIGHT_SM_IMAGE"):
        _ = SMConfig(bucket="b").container_image


def test_estimator_uses_our_image_and_passes_settings_as_environment(calls):
    build_estimator(
        SMConfig.from_env(), hyperparameters={"config": CONFIG, "batch-size": "4", "lr": "1e-4"}
    )

    job = calls["Estimator"]
    assert job["image_uri"] == IMAGE
    assert job["container_entry_point"] == ["python", "-m", "ml.training.sagemaker_entry"]
    assert job["container_arguments"] == ["--config", CONFIG]
    env = job["environment"]
    assert (env["SM_HP_BATCH_SIZE"], env["SM_HP_LR"]) == ("4", "1e-4")
    assert "SM_HP_CONFIG" not in env
    assert env["SM_MODEL_DIR"] == "/opt/ml/model"
    assert env["SM_OUTPUT_DATA_DIR"] == "/opt/ml/output/data"
    assert env["SM_CHANNEL_TRAIN"] == "/opt/ml/input/data/train"
    assert env["SM_CHANNEL_VAL"] == "/opt/ml/input/data/val"
    assert job["subnets"] == ["subnet-a", "subnet-b"]
    assert job["security_group_ids"] == ["sg-1"]
    assert job["volume_kms_key"] == "key-1"


def test_estimator_needs_a_config(calls):
    with pytest.raises(ValueError, match="config"):
        build_estimator(SMConfig.from_env(), hyperparameters={})


def test_train_launcher_sends_both_channels_and_the_network(calls, monkeypatch, tmp_path):
    rc = _train(
        monkeypatch, tmp_path, "--train-s3", "s3://bucket/train/", "--val-s3", "s3://bucket/val/"
    )

    assert rc == 0
    channels = calls["Estimator.fit"]["args"][0]
    assert {"train", "val"} <= set(channels)
    assert calls["Estimator"]["subnets"] == ["subnet-a", "subnet-b"]
    assert calls["Estimator"]["volume_kms_key"] == "key-1"


@pytest.mark.parametrize("missing", ["--train-s3", "--val-s3"])
def test_train_launcher_refuses_to_submit_without_data(
    calls, monkeypatch, tmp_path, capsys, missing
):
    given = {"--train-s3": "s3://bucket/train/", "--val-s3": "s3://bucket/val/"}
    del given[missing]

    rc = _train(monkeypatch, tmp_path, *[part for pair in given.items() for part in pair])

    assert rc == 1
    assert missing in capsys.readouterr().err
    assert "Estimator" not in calls


def test_endpoint_uses_our_image_inside_the_private_network(calls):
    deploy_model(SMConfig.from_env(), "s3://bucket/model.tar.gz", "ep", model_server_workers=3)

    model = calls["Model"]
    assert model["image_uri"] == IMAGE
    assert model["vpc_config"] == {
        "Subnets": ["subnet-a", "subnet-b"],
        "SecurityGroupIds": ["sg-1"],
    }
    assert model["env"] == {"MAXSIGHT_SERVER_WORKERS": "3"}
    assert calls["Model.deploy"]["endpoint_name"] == "ep"


@pytest.mark.parametrize("only", ["SM_SUBNET_IDS", "SM_SECURITY_GROUP_IDS"])
def test_half_a_network_setting_is_an_error(calls, monkeypatch, only):
    other = {"SM_SUBNET_IDS", "SM_SECURITY_GROUP_IDS"} - {only}
    monkeypatch.delenv(other.pop())

    with pytest.raises(RuntimeError, match="must both be set"):
        deploy_model(SMConfig.from_env(), "s3://bucket/model.tar.gz")

    assert "Model" not in calls


def test_batch_uses_our_image_inside_the_private_network(calls, monkeypatch):
    rc = _run(
        monkeypatch,
        deploy_script,
        *("batch", "--model-data", "s3://bucket/m.tar.gz"),
        *("--input", "s3://bucket/in", "--output", "s3://bucket/out"),
    )

    assert rc == 0
    assert calls["Model"]["image_uri"] == IMAGE
    assert calls["Model"]["vpc_config"]["Subnets"] == ["subnet-a", "subnet-b"]


def test_processing_uses_our_image_inside_the_private_network(calls, monkeypatch):
    rc = _run(
        monkeypatch,
        processing_script,
        *("--input-s3", "s3://bucket/in/", "--output-s3", "s3://bucket/out/"),
    )

    assert rc == 0
    job = calls["ScriptProcessor"]
    assert (job["image_uri"], job["command"]) == (IMAGE, ["python"])
    assert calls["NetworkConfig"] == {
        "subnets": ["subnet-a", "subnet-b"],
        "security_group_ids": ["sg-1"],
    }
    assert calls["ScriptProcessor.run"]["code"].endswith("ml/pipeline/sagemaker_entrypoint.py")
