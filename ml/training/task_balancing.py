"""Task Balancing for Multi-Head Training."""

import logging
from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.training.losses import MultiHeadLoss

logger = logging.getLogger(__name__)


class GradNormBalancer(nn.Module):
    """GradNorm: Gradient normalization for adaptive loss balancing."""

    def __init__(
        self,
        num_tasks: int,
        alpha: float = 1.5,  # Restoring force hyperparameter.
        initial_task_weights: list[float] | None = None,
    ):
        """Initialize GradNorm balancer."""
        super().__init__()
        self.num_tasks = num_tasks
        self.alpha = alpha

        # Learnable task weights (initialized to 1.0)
        if initial_task_weights is None:
            initial_task_weights = [1.0] * num_tasks
        self.task_weights = nn.Parameter(torch.tensor(initial_task_weights, dtype=torch.float32))

        # Track initial loss values (for relative loss computation)
        self.register_buffer("initial_losses", torch.zeros(num_tasks))
        self.register_buffer("loss_history", torch.zeros(num_tasks))
        self.initialized = False

    def compute_gradient_norms(
        self, model: nn.Module, shared_params: list[nn.Parameter], task_losses: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute gradient norms for each task."""
        # Apply learnable task weights to balance loss magnitudes.
        weighted_losses = [self.task_weights[i] * loss for i, loss in enumerate(task_losses)]

        # Compute gradient norms for each task. Retain_graph=True keeps computation graph alive for multiple backward passes.
        gradient_norms = []
        for i, weighted_loss in enumerate(weighted_losses):
            model.zero_grad()
            weighted_loss.backward(retain_graph=True)

            # Compute L2 norm of gradients on shared parameters.
            grad_norm = 0.0
            for param in shared_params:
                if param.grad is not None:
                    grad_norm += param.grad.norm(p=2) ** 2
            grad_norm = grad_norm**0.5
            gradient_norms.append(grad_norm)

        model.zero_grad()  # Clear gradients after computing norms.
        gradient_norms_tensor = torch.stack(gradient_norms)
        return torch.stack(weighted_losses), gradient_norms_tensor

    def update_task_weights(
        self, task_losses: list[torch.Tensor], gradient_norms: torch.Tensor, iteration: int
    ) -> dict[str, float]:
        """Update task weights using GradNorm algorithm."""
        # Initialize reference losses on first iteration.
        if not self.initialized:
            self.initial_losses = torch.stack([loss.detach() for loss in task_losses])
            self.initialized = True

        # Compute relative losses (current / initial) to track training progress per task.
        current_losses = torch.stack([loss.detach() for loss in task_losses])
        relative_losses = current_losses / (self.initial_losses + 1e-8)

        # Average gradient norm across all tasks (target for balancing)
        avg_grad_norm = gradient_norms.mean()

        # Relative inverse training rates: tasks with higher relative loss need more learning.
        # Alpha controls restoring force (higher = stronger rebalancing)
        relative_inverse_rates = relative_losses**self.alpha

        # Target gradient norms: tasks that are behind get larger gradient targets.
        target_grad_norms = avg_grad_norm * relative_inverse_rates

        # GradNorm loss: minimize difference between actual and target gradient norms.
        gradnorm_loss = F.l1_loss(gradient_norms, target_grad_norms)

        # Update task weights via gradient descent on gradnorm_loss.
        # Run separately from the main training loop.
        # In practice, you'd optimize task_weights with respect to gradnorm_loss.

        # For now, return metrics for monitoring.
        metrics = {
            "gradnorm_loss": gradnorm_loss.item(),
            "avg_grad_norm": avg_grad_norm.item(),
            "task_weights": {
                f"task_{i}": self.task_weights[i].item() for i in range(self.num_tasks)
            },
            "relative_losses": {
                f"task_{i}": relative_losses[i].item() for i in range(self.num_tasks)
            },
            "gradient_norms": {
                f"task_{i}": gradient_norms[i].item() for i in range(self.num_tasks)
            },
        }

        return metrics

    def get_task_weights(self) -> torch.Tensor:
        """Get current task weights."""
        return self.task_weights.detach()


class PCGradBalancer:
    """PCGrad: Projected Conflicting Gradients for multi-task learning."""

    def __init__(self):
        """Initialize PCGrad balancer."""
        pass

    def project_conflicting_gradients(self, gradients: list[torch.Tensor]) -> list[torch.Tensor]:
        """Project conflicting gradients to resolve conflicts."""
        projected_grads = []

        for i, grad_i in enumerate(gradients):
            grad_i_proj = grad_i.clone()

            # Project grad_i onto other gradients to resolve conflicts.
            for j, grad_j in enumerate(gradients):
                if i != j:
                    # Negative dot product indicates conflicting update directions.
                    dot_product = (grad_i * grad_j).sum()

                    if dot_product < 0:  # Gradients point in opposite directions.
                        # Project grad_i onto plane orthogonal to grad_j (remove conflict component)
                        grad_i_proj = (
                            grad_i_proj - (dot_product / (grad_j.norm() ** 2 + 1e-8)) * grad_j
                        )

            projected_grads.append(grad_i_proj)

        return projected_grads


class PerHeadLossMonitor:
    """Monitor per-head loss magnitudes over time."""

    def __init__(self, window_size: int = 100):
        """Initialize loss monitor. Arguments: window_size: Number of iterations to track."""
        self.window_size = window_size
        self.loss_history: dict[str, list[float]] = defaultdict(list)
        self.iteration = 0

    def update(self, head_losses: dict[str, torch.Tensor]):
        """Update loss history. Arguments: head_losses: Dictionary mapping head names to loss values."""
        self.iteration += 1

        for head_name, loss in head_losses.items():
            loss_val = loss.item() if torch.is_tensor(loss) else loss

            # Add to history.
            self.loss_history[head_name].append(loss_val)

            # Keep only window_size most recent.
            if len(self.loss_history[head_name]) > self.window_size:
                self.loss_history[head_name].pop(0)

    def detect_issues(self) -> dict[str, list[str]]:
        """Detect potential gradient warfare issues. Returns: Dictionary mapping issue types to affected heads."""
        issues = {
            "dominant": [],  # Loss decaying too fast.
            "oscillating": [],  # Loss oscillating.
            "plateaued": [],  # Loss not improving.
            "conflicting": [],  # Losses moving in opposite directions.
        }

        for head_name, history in self.loss_history.items():
            if len(history) < 20:  # Need enough history.
                continue

            recent = history[-20:]
            early = history[-50:-30] if len(history) >= 50 else history[:20]

            # Check for dominance (decaying too fast)
            if len(recent) > 0 and len(early) > 0:
                recent_avg = sum(recent) / len(recent)
                early_avg = sum(early) / len(early)
                decay_rate = (early_avg - recent_avg) / (early_avg + 1e-8)

                if decay_rate > 0.5:  # Decayed by >50%.
                    issues["dominant"].append(head_name)

            # Check for oscillation.
            if len(recent) > 10:
                variance = sum((x - sum(recent) / len(recent)) ** 2 for x in recent) / len(recent)
                mean_val = sum(recent) / len(recent)
                cv = (variance**0.5) / (mean_val + 1e-8)  # Coefficient of variation.

                if cv > 0.3:  # High variance relative to mean.
                    issues["oscillating"].append(head_name)

            # Check for plateau.
            if len(recent) > 10:
                recent_trend = (recent[-1] - recent[0]) / (len(recent) - 1)
                if abs(recent_trend) < 1e-6:  # No improvement.
                    issues["plateaued"].append(head_name)

        return issues

    def get_summary(self) -> dict[str, Any]:
        """Get summary statistics for all heads."""
        summary = {}

        for head_name, history in self.loss_history.items():
            if len(history) == 0:
                continue

            summary[head_name] = {
                "current": history[-1],
                "mean": sum(history) / len(history),
                "min": min(history),
                "max": max(history),
                "trend": (history[-1] - history[0]) / len(history) if len(history) > 1 else 0.0,
            }

        return summary


class GradNormMultiHeadLoss(nn.Module):
    """MultiHeadLoss with task weights that GradNorm adjusts.

    The head losses, and the errors for a missing output or target, come from MultiHeadLoss. Every
    ``update_interval`` training steps, each task's gradient norm on the shared layers is compared with
    ``mean_norm * (loss / first_loss) ** alpha``, and its weight moves towards that target by at most 0.1%,
    within [0.1, 10]. This is a multiplicative rule, not an optimizer step: the weights are constants in the
    total loss, so the main optimizer never changes them.

    A task without labels in a batch has no gradient. It adds nothing, and its weight stays as it is.
    """

    MAX_RELATIVE_CHANGE = 0.1
    STEP_SIZE = 0.01
    WEIGHT_RANGE = (0.1, 10.0)

    def __init__(
        self,
        head_losses: dict[str, nn.Module],
        shared_params: list[nn.Parameter] | None = None,
        alpha: float = 1.5,
        update_interval: int = 100,
        initial_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self._multi_head = MultiHeadLoss(head_losses)
        self.head_names = list(head_losses.keys())
        self.num_heads = len(self.head_names)
        self.alpha = alpha
        self.update_interval = update_interval
        weights = initial_weights or {}
        self.task_weights = nn.Parameter(
            torch.tensor([float(weights.get(name, 1.0)) for name in self.head_names]), requires_grad=False
        )
        # Each task's loss at its first update; 0 until the task has had labels.
        self.register_buffer("initial_losses", torch.zeros(self.num_heads))
        self.shared_params = shared_params
        self.iteration = 0

    @property
    def head_losses(self) -> nn.ModuleDict:
        """The loss module of each task."""
        return self._multi_head.loss_functions

    def set_shared_params(self, shared_params: list[nn.Parameter]) -> None:
        """Set the layers on which the tasks' gradient norms are compared."""
        self.shared_params = shared_params

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return the weighted total and metrics. Pass ``model`` in training to let GradNorm update."""
        result = self._multi_head(outputs, targets)
        losses = [result[name] for name in self.head_names]

        gradnorm_metrics: dict[str, Any] = {}
        if model is not None:
            self.iteration += 1
            # A non-finite loss reaches the caller, which skips the batch. It must not move the weights.
            finite = all(bool(torch.isfinite(loss)) for loss in losses)
            if finite and self.iteration % self.update_interval == 0:
                gradnorm_metrics = self._update_task_weights(losses, model)

        total = sum(weight * loss for weight, loss in zip(self.task_weights, losses, strict=True))
        metrics = {
            "total_loss": total.item(),
            "head_losses": {name: loss.item() for name, loss in zip(self.head_names, losses, strict=True)},
            **gradnorm_metrics,
        }
        return total, metrics

    def _gradient_norm(self, loss: torch.Tensor, shared: list[nn.Parameter]) -> torch.Tensor:
        """Norm of one loss's gradient on the shared layers. Leaves every ``.grad`` untouched."""
        grads = torch.autograd.grad(loss, shared, retain_graph=True, allow_unused=True)
        norms = [g.detach().norm() for g in grads if g is not None]
        return torch.stack(norms).norm() if norms else loss.new_zeros(())

    def _update_task_weights(self, losses: list[torch.Tensor], model: nn.Module) -> dict[str, Any]:
        """Apply the GradNorm rule to every task that has a gradient on the shared layers."""
        candidates = self.shared_params if self.shared_params is not None else list(model.parameters())
        shared = [p for p in candidates if p.requires_grad]
        if not shared:
            return {}
        values = torch.stack([loss.detach().float() for loss in losses]).to(self.task_weights.device)
        raw_norms = [
            self._gradient_norm(loss, shared).float() if loss.requires_grad else loss.new_zeros(()).float()
            for loss in losses
        ]
        norms = self.task_weights * torch.stack(raw_norms).to(self.task_weights.device)
        labelled = (values > 0) & (norms > 0)
        started = labelled & (self.initial_losses > 0)
        self.initial_losses = torch.where(labelled & ~started, values, self.initial_losses)

        metrics: dict[str, Any] = {}
        if started.any():
            relative = torch.where(started, values / self.initial_losses.clamp(min=1e-12), torch.ones_like(values))
            target = norms[started].mean() * relative**self.alpha
            change = ((target - norms) / norms.clamp(min=1e-12)).clamp(
                -self.MAX_RELATIVE_CHANGE, self.MAX_RELATIVE_CHANGE
            )
            updated = (self.task_weights * (1.0 + self.STEP_SIZE * change)).clamp(*self.WEIGHT_RANGE)
            with torch.no_grad():
                self.task_weights.copy_(torch.where(started, updated, self.task_weights))
            metrics = {
                "gradnorm_loss": (norms - target)[started].abs().mean().item(),
                "avg_grad_norm": norms[started].mean().item(),
                "relative_losses": dict(zip(self.head_names, relative.tolist(), strict=True)),
                "task_weights": dict(zip(self.head_names, self.task_weights.tolist(), strict=True)),
                "gradient_norms": dict(zip(self.head_names, norms.tolist(), strict=True)),
            }
        return metrics


class GradNormStressIntegrator:
    """Integrates GradNormMultiHeadLoss with MaxSight Stress Test Suite."""

    def __init__(
        self,
        loss_module: GradNormMultiHeadLoss,
        monitor_window: int = 100,
        alert_thresholds: dict[str, float] | None = None,
        auto_dampen: bool = False,
        damp_factor: float = 0.9,
    ):
        """Initialize GradNorm stress integrator."""
        self.loss_module = loss_module
        self.monitor = PerHeadLossMonitor(window_size=monitor_window)
        self.alert_thresholds = alert_thresholds or {
            "dominant": 0.5,
            "oscillating": 0.3,
            "plateaued": 1e-6,
        }
        self.auto_dampen = auto_dampen
        self.damp_factor = damp_factor
        self.iteration = 0
        self.alert_history: list[dict[str, Any]] = []

    def step(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute total loss, update task weights, monitor head trends, and return metrics."""
        self.iteration += 1

        # Compute loss and update task weights via GradNorm.
        total_loss, metrics = self.loss_module(outputs, targets, model=model)

        # Extract head losses for monitoring.
        head_losses = metrics.get("head_losses", {})

        # Convert to format expected by PerHeadLossMonitor. PerHeadLossMonitor expects Dict[str, torch.Tensor].
        monitor_losses = {}
        for head_name, loss_val in head_losses.items():
            if isinstance(loss_val, (int, float)):
                monitor_losses[head_name] = torch.tensor(float(loss_val))
            elif torch.is_tensor(loss_val):
                monitor_losses[head_name] = loss_val
            else:
                continue

        # Update monitor with current losses.
        self.monitor.update(monitor_losses)

        # Detect issues if enough history accumulated.
        issues = self.monitor.detect_issues()

        # Handle detected issues (optional auto-dampening)
        if issues and self.auto_dampen:
            self._handle_issues(issues)

        # Build dashboard metrics for MaxSight stress suite.
        dashboard_metrics = {
            "iteration": self.iteration,
            "total_loss": total_loss.item() if torch.is_tensor(total_loss) else total_loss,
            "task_weights": metrics.get("task_weights", {}),
            "gradient_norms": metrics.get("gradient_norms", {}),
            "relative_losses": metrics.get("relative_losses", {}),
            "head_issues": issues,
            "monitor_summary": self.monitor.get_summary(),
        }

        # Log critical alerts.
        if any(issues.values()):
            alert = {
                "iteration": self.iteration,
                "issues": issues,
                "task_weights": metrics.get("task_weights", {}),
                "gradient_norms": metrics.get("gradient_norms", {}),
            }
            self.alert_history.append(alert)
            # Keep only last 100 alerts.
            if len(self.alert_history) > 100:
                self.alert_history.pop(0)

            # Log warning for critical issues.
            for issue_type, heads in issues.items():
                if heads:
                    logger.warning(
                        f"Iteration {self.iteration}: {issue_type} heads detected: {heads}"
                    )

        # Merge dashboard metrics into main metrics.
        metrics.update(dashboard_metrics)

        return total_loss, metrics

    def _handle_issues(self, issues: dict[str, list[str]]):
        """Automatically dampen task weights for heads flagged as problematic."""
        for issue_type, heads in issues.items():
            for head_name in heads:
                if head_name in self.loss_module.head_names:
                    idx = self.loss_module.head_names.index(head_name)

                    with torch.no_grad():
                        old_weight = self.loss_module.task_weights.data[idx].item()
                        self.loss_module.task_weights.data[idx] *= self.damp_factor
                        new_weight = self.loss_module.task_weights.data[idx].item()

                        logger.warning(
                            f"Dampened {head_name} weight: {old_weight:.3f} -> {new_weight:.3f} "
                            f"due to {issue_type}"
                        )

    def get_alerts(self, max_alerts: int = 10) -> list[dict[str, Any]]:
        """Get recent alerts. Arguments: max_alerts: Maximum number of alerts to return Returns: List of alert dictionaries."""
        return self.alert_history[-max_alerts:]

    def get_metrics_summary(self) -> dict[str, Any]:
        """Get comprehensive metrics summary for stress testing."""
        return {
            "current_iteration": self.iteration,
            "head_loss_summary": self.monitor.get_summary(),
            "detected_issues": self.monitor.detect_issues(),
            "task_weights": {
                name: self.loss_module.task_weights[i].item()
                for i, name in enumerate(self.loss_module.head_names)
            },
            "recent_alerts": self.get_alerts(max_alerts=10),
        }

    def reset_monitoring(self):
        """Reset monitoring state (useful for new training runs)."""
        self.monitor = PerHeadLossMonitor(window_size=self.monitor.window_size)
        self.alert_history.clear()
        self.iteration = 0
        logger.info("GradNorm stress monitoring reset")
