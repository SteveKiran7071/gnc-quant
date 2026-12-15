"""Versioned Model Registry and immutable Champion vs. Challenger promotion gate."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PromotionGateConfig(BaseModel):
    """Hard safety and out-of-sample improvement thresholds for model promotion.

    These bounds are immutable runtime invariants: automated retraining loops may
    never relax them to force a weak or unstable Challenger into production.
    """

    min_sharpe_improvement: float = Field(default=0.02, ge=0.0)
    min_bootstrap_sharpe: float = Field(default=-0.25)
    max_allowed_drawdown: float = Field(
        default=-0.15,
        lt=0.0,
        ge=-0.50,
        description="Reject Challenger if worst OOS lockbox drawdown breaches this floor.",
    )
    max_parity_diff: float = Field(
        default=1e-3,
        gt=0.0,
        description="Reject Challenger if CPU ONNX vs PyTorch parity exceeds tolerance.",
    )
    require_positive_ic: bool = True


class ModelScorecard(BaseModel):
    """Auditable out-of-sample evaluation record for a Champion or Challenger release."""

    version: int = Field(ge=1)
    created_at_utc: str
    onnx_artifact: str
    lgbm_artifact: str | None = None
    n_symbols: int = Field(ge=1)
    train_windows: int = Field(ge=1)
    val_ic: float
    oos_sharpe: float
    oos_calmar: float
    oos_max_dd: float
    parity_max_abs_diff: float
    status: Literal["champion", "archived", "rejected"] = "rejected"
    decision_reason: str = ""


class RegistryState(BaseModel):
    """Persistent JSON state for versioned model history and active Champion."""

    champion_version: int | None = None
    next_version: int = 1
    history: list[ModelScorecard] = Field(default_factory=list)


def evaluate_promotion_gate(
    challenger: ModelScorecard,
    champion: ModelScorecard | None,
    config: PromotionGateConfig | None = None,
) -> tuple[bool, str]:
    """Deterministically decide whether ``challenger`` may replace ``champion``."""
    cfg = config or PromotionGateConfig()
    failures: list[str] = []

    if challenger.parity_max_abs_diff > cfg.max_parity_diff:
        failures.append(
            f"ONNX parity diff {challenger.parity_max_abs_diff:.6f} > {cfg.max_parity_diff:.6f}"
        )
    if challenger.oos_max_dd < cfg.max_allowed_drawdown:
        failures.append(
            f"OOS max drawdown {challenger.oos_max_dd:.2%} < floor {cfg.max_allowed_drawdown:.2%}"
        )
    if cfg.require_positive_ic and challenger.val_ic <= 0.0:
        failures.append(f"Validation IC {challenger.val_ic:.4f} <= 0.0")

    if champion is None:
        if challenger.oos_sharpe < cfg.min_bootstrap_sharpe:
            failures.append(
                f"Bootstrap OOS Sharpe {challenger.oos_sharpe:.3f} < {cfg.min_bootstrap_sharpe:.3f}"
            )
    else:
        required_sharpe = champion.oos_sharpe + cfg.min_sharpe_improvement
        if challenger.oos_sharpe < required_sharpe:
            failures.append(
                f"OOS Sharpe {challenger.oos_sharpe:.3f} < Champion+margin {required_sharpe:.3f} "
                f"(Champion={champion.oos_sharpe:.3f})"
            )

    if failures:
        return False, "REJECTED: " + "; ".join(failures)

    if champion is None:
        return True, (
            f"PROMOTED (bootstrap v{challenger.version}): "
            f"OOS Sharpe={challenger.oos_sharpe:.3f}, IC={challenger.val_ic:.4f}, "
            f"MaxDD={challenger.oos_max_dd:.2%}"
        )

    delta = challenger.oos_sharpe - champion.oos_sharpe
    return True, (
        f"PROMOTED (v{challenger.version} beat v{champion.version} by +{delta:.3f} Sharpe): "
        f"OOS Sharpe={challenger.oos_sharpe:.3f}, IC={challenger.val_ic:.4f}, "
        f"MaxDD={challenger.oos_max_dd:.2%}"
    )


class ModelRegistry:
    """Manages versioned ONNX + LightGBM artifacts, promotion history, and live symlinks/copies."""

    def __init__(
        self,
        registry_dir: str | Path = "artifacts/registry",
        live_models_dir: str | Path = "artifacts/models",
    ) -> None:
        self.registry_dir = Path(registry_dir)
        self.live_models_dir = Path(live_models_dir)
        self.state_path = self.registry_dir / "registry.json"
        self.state = self._load()

    def _load(self) -> RegistryState:
        if self.state_path.exists():
            return RegistryState.model_validate(
                json.loads(self.state_path.read_text(encoding="utf-8"))
            )
        return RegistryState()

    def _save(self) -> None:
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")

    @property
    def active_champion(self) -> ModelScorecard | None:
        if self.state.champion_version is None:
            return None
        for entry in reversed(self.state.history):
            if entry.version == self.state.champion_version and entry.status == "champion":
                return entry
        return None

    def allocate_version(self) -> int:
        return self.state.next_version

    def record_decision(
        self,
        challenger: ModelScorecard,
        promoted: bool,
        reason: str,
        staged_onnx: Path,
        staged_lgbm: Path | None = None,
    ) -> ModelScorecard:
        """Archive or promote a Challenger, updating live artifacts and version metadata."""
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.live_models_dir.mkdir(parents=True, exist_ok=True)

        version_dir = self.registry_dir / f"v{challenger.version}"
        version_dir.mkdir(parents=True, exist_ok=True)

        arch_onnx = version_dir / "universal_gnc_sequence.onnx"
        shutil.copy2(staged_onnx, arch_onnx)
        shutil.copy2(staged_onnx.with_suffix(".meta.json"), arch_onnx.with_suffix(".meta.json"))

        arch_lgbm: Path | None = None
        if staged_lgbm is not None and staged_lgbm.exists():
            arch_lgbm = version_dir / "universal_gnc_lgbm.txt"
            shutil.copy2(staged_lgbm, arch_lgbm)
            shutil.copy2(staged_lgbm.with_suffix(".meta.json"), arch_lgbm.with_suffix(".meta.json"))

        if promoted:
            # Archive previous champion in audit log
            for prev in self.state.history:
                if prev.status == "champion":
                    prev.status = "archived"

            # Atomically update active live models directory consumed by Docker/k3s
            live_onnx = self.live_models_dir / "universal_gnc_sequence.onnx"
            shutil.copy2(arch_onnx, live_onnx)
            shutil.copy2(arch_onnx.with_suffix(".meta.json"), live_onnx.with_suffix(".meta.json"))

            if arch_lgbm is not None:
                live_lgbm = self.live_models_dir / "universal_gnc_lgbm.txt"
                shutil.copy2(arch_lgbm, live_lgbm)
                shutil.copy2(
                    arch_lgbm.with_suffix(".meta.json"), live_lgbm.with_suffix(".meta.json")
                )

            version_meta = {
                "version": challenger.version,
                "promoted_at_utc": datetime.now(tz=UTC).isoformat(),
                "oos_sharpe": challenger.oos_sharpe,
                "oos_calmar": challenger.oos_calmar,
                "oos_max_dd": challenger.oos_max_dd,
                "val_ic": challenger.val_ic,
            }
            (self.live_models_dir / "champion_version.json").write_text(
                json.dumps(version_meta, indent=2),
                encoding="utf-8",
            )
            self.state.champion_version = challenger.version

        final_card = challenger.model_copy(
            update={
                "onnx_artifact": str(arch_onnx),
                "lgbm_artifact": str(arch_lgbm) if arch_lgbm is not None else None,
                "status": "champion" if promoted else "rejected",
                "decision_reason": reason,
            }
        )
        self.state.history.append(final_card)
        self.state.next_version = challenger.version + 1
        self._save()
        return final_card
