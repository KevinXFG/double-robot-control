import os

from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_onnx

from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


def _get_policy(alg):
    """兼容不同 rsl_rl 版本的 policy 获取方式。"""
    if hasattr(alg, "get_policy"):
        return alg.get_policy()
    if hasattr(alg, "policy"):
        return alg.policy
    raise AttributeError(f"Cannot find policy in algorithm: {type(alg)}")


def _get_obs_normalizer(runner):
    """兼容不同 runner 版本的 normalizer 属性名。"""
    if hasattr(runner, "obs_normalizer"):
        return runner.obs_normalizer
    if hasattr(runner, "observation_normalizer"):
        return runner.observation_normalizer
    return None


class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)

        policy = _get_policy(self.alg)
        normalizer = _get_obs_normalizer(self)

        policy_path = os.path.dirname(path)
        run_name = os.path.basename(policy_path.rstrip("/"))
        filename = f"{run_name}.onnx"
        onnx_path = os.path.join(policy_path, filename)

        export_ok = False
        try:
            export_policy_as_onnx(
                policy,
                normalizer=normalizer,
                path=policy_path,
                filename=filename,
            )
            export_ok = os.path.exists(onnx_path)
        except Exception as e:
            print(f"[WARNING] ONNX export failed: {e}")

        if export_ok:
            try:
                attach_onnx_metadata(
                    self.env.unwrapped,
                    "none",
                    path=policy_path,
                    filename=filename,
                )
            except Exception as e:
                print(f"[WARNING] attach_onnx_metadata failed: {e}")
        else:
            print(f"[WARNING] Skip attach_onnx_metadata because ONNX file was not created: {onnx_path}")


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device="cpu",
        registry_name: str = None,
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)

        policy = _get_policy(self.alg)
        normalizer = _get_obs_normalizer(self)

        policy_path = os.path.dirname(path)
        run_name = os.path.basename(policy_path.rstrip("/"))
        filename = f"{run_name}.onnx"
        onnx_path = os.path.join(policy_path, filename)

        export_ok = False
        try:
            export_motion_policy_as_onnx(
                self.env.unwrapped,
                policy,
                normalizer=normalizer,
                path=policy_path,
                filename=filename,
            )
            export_ok = os.path.exists(onnx_path)
        except Exception as e:
            print(f"[WARNING] motion ONNX export failed: {e}")

        if export_ok:
            try:
                attach_onnx_metadata(
                    self.env.unwrapped,
                    "none",
                    path=policy_path,
                    filename=filename,
                )
            except Exception as e:
                print(f"[WARNING] attach_onnx_metadata failed: {e}")
        else:
            print(f"[WARNING] Skip attach_onnx_metadata because ONNX file was not created: {onnx_path}")

        self.registry_name = None