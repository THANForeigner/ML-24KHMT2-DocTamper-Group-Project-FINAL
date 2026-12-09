import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from doctamper.models.catnet import gates, trainer


def test_overfit_retries_with_reduced_lr_on_identical_subset(tmp_path, monkeypatch):
    calls = []

    def attempt(model_factory, small, variant, epochs, warmup_steps, history, diagnostics):
        calls.append((small.indices, variant["lr"], variant["amp"], epochs, warmup_steps))
        assert variant["jpeg_probability"] == 0
        history.append({"epoch": 0, "val_f1": 0.3, "val_loss": 0.6})
        diagnostics.append({"optimizer_step": 1})
        return len(calls) == 2

    monkeypatch.setattr(gates, "_overfit_attempt", attempt)
    config = {"seed": 42, "lr": 1e-4, "amp": True}
    selected = gates._overfit(None, list(range(50)), config, tmp_path)
    assert len(calls) == 2
    assert len(calls[0][0]) == 24
    assert calls[0][0] == calls[1][0]
    assert calls[0][1:] == (1e-4, False, 12, 0)
    assert calls[1][1:] == (1e-5, False, 12, 0)
    assert selected == {"lr": 1e-5, "amp": False, "overfit_attempt": "fp32-reduced-lr"}
    assert pd.read_csv(tmp_path / "overfit_attempts.csv")["status"].tolist() == ["failed", "passed"]
    assert len(pd.read_csv(tmp_path / "overfit_optimizer_steps.csv")) == 2


def test_optimizer_step_diagnostics_record_unclipped_gradient(monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2)
    inputs = torch.ones((1, 1))
    target = torch.tensor([[[0, 1], [0, 0]]])
    monkeypatch.setattr(trainer, "_batches", lambda *args: [(inputs, target)])

    def forward(model, batch, amp, objective):
        inputs, mask = batch
        score = model(inputs).reshape(1, 1, 1, 1).expand(1, 1, 2, 2)
        logits = torch.cat([torch.zeros_like(score), score], dim=1)
        return score.square().mean(), logits, mask

    monkeypatch.setattr(trainer, "_forward", forward)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    config = {"seed": 42, "amp": False, "freeze_bn_statistics": True, "effective_batch": 1,
              "jpeg_policy": "uniform", "jpeg_probability": 0, "physical_batch": 1,
              "loss": "ce_lovasz"}
    rows = []
    _, step, _ = trainer._epoch_train(model, None, [0], None, config, torch.device("cpu"),
                                      optimizer, scaler, scheduler, 0, 1, 1, step_diagnostics=rows.append)
    assert step == 1
    assert rows[0]["gradient_norm_before_clipping"] == pytest.approx(4)
    assert rows[0]["max_abs_logit"] == pytest.approx(2)
    assert rows[0]["predicted_tampered_pct"] == 100
    assert rows[0]["target_tampered_pct"] == 25
    assert model.weight.item() == pytest.approx(1.9)


def test_pilot_tests_amp_after_fp32_overfit_and_falls_back_on_instability(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "_overfit", lambda *args: {
        "lr": 1e-5, "amp": False, "overfit_attempt": "fp32-reduced-lr",
    })
    seen = []

    def fake_run(model_factory, train, val, candidates, output, trials):
        seen.append([(name, variant["lr"], variant["amp"]) for name, variant in candidates])
        if candidates[0][1]["amp"]:
            trials.append({"name": candidates[0][0], "amp": True, "status": "failed"})
            return []
        winner = {
            "name": "adamw-gate-lr", "learning_rate": 1e-5, "amp": False,
            "status": "completed", "history": [{"val_f1": 0.45, "val_precision": 0.54}],
        }
        trials.append(winner)
        return [winner]

    monkeypatch.setattr(gates, "_run_pilot_candidates", fake_run)
    config = {"seed": 42, "lr": 1e-4, "amp": True}
    selection = gates.run_gates(None, [], [], config, tmp_path)
    assert seen[0] == [("adamw-gate-lr-amp", 1e-5, True), ("adamw-half-gate-lr-amp", 5e-6, True)]
    assert seen[1] == [("adamw-gate-lr", 1e-5, False), ("adamw-half-gate-lr", 5e-6, False)]
    assert selection == {
        "lr": 1e-5, "amp": False, "overfit_attempt": "fp32-reduced-lr", "trial": "adamw-gate-lr",
    }


def test_pilot_selects_amp_when_amp_candidates_succeed(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "_overfit", lambda *args: {
        "lr": 1e-5, "amp": False, "overfit_attempt": "fp32-reduced-lr",
    })

    def fake_run(model_factory, train, val, candidates, output, trials):
        assert all(variant["amp"] is True for _, variant in candidates)
        winner = {
            "name": "adamw-gate-lr-amp", "learning_rate": 1e-5, "amp": True,
            "status": "completed", "history": [{"val_f1": 0.46, "val_precision": 0.55}],
        }
        trials.append(winner)
        return [winner]

    monkeypatch.setattr(gates, "_run_pilot_candidates", fake_run)
    selection = gates.run_gates(None, [], [], {"seed": 42, "lr": 1e-4, "amp": True}, tmp_path)
    assert selection == {
        "lr": 1e-5, "amp": True, "overfit_attempt": "fp32-reduced-lr", "trial": "adamw-gate-lr-amp",
    }
