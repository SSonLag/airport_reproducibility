"""Train-only fitting and Validation early stopping shared by new neural models."""
import random
import numpy as np
from .common import infer_neural, marks, source, wape, write_json


def forward(model, arrays, ids, device):
    import torch
    x = torch.as_tensor(arrays["X"][ids], device=device, dtype=torch.float32)
    if getattr(model, "forecasting_interface", "encoder_decoder") == "encoder_only":
        return model(x)
    xm = torch.as_tensor(marks(arrays["X_mark"][ids]), device=device)
    xd = torch.as_tensor(arrays["X_dec"][ids], device=device, dtype=torch.float32)
    xdm = torch.as_tensor(marks(arrays["X_dec_mark"][ids]), device=device)
    result = model(x, xm, xd, xdm)
    return result[0] if isinstance(result, tuple) else result


class NeuralForecaster:
    name = None

    def build(self, channels):
        raise NotImplementedError

    def predict_level(self, ctx, level, data, ids, split="test"):
        import torch
        results, audits = [], []
        for seed in ctx.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            folder = ctx.output / "models" / self.name / level / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint, config = folder / "best_model.pt", folder / "training.json"
            model = self.build(len(data["channels"])).to(ctx.device)
            if checkpoint.exists() and config.exists():
                model.load_state_dict(torch.load(checkpoint, map_location=ctx.device, weights_only=True))
            else:
                train, val = data["train"], data["validation"]
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                vi = np.arange(0, len(val["X"]), 7)
                best_score, best_state, wait, history = float("inf"), None, 0, []
                rng = np.random.default_rng(seed)
                for epoch in range(ctx.epochs):
                    model.train()
                    ti = rng.permutation(len(train["X"]))
                    loss_sum = 0.
                    for start in range(0, len(ti), ctx.batch_size):
                        selected = ti[start:start + ctx.batch_size]
                        optimizer.zero_grad(set_to_none=True)
                        pred = forward(model, train, selected, ctx.device)
                        target = torch.as_tensor(train["Y"][selected], device=ctx.device, dtype=torch.float32)
                        loss = torch.nn.functional.mse_loss(pred, target)
                        if not torch.isfinite(loss):
                            raise ValueError(f"Non-finite training loss: {self.name}/{level}/{seed}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        loss_sum += float(loss.detach()) * len(selected)
                    p = infer_neural(model, val, vi, ctx.device, ctx.batch_size)
                    score = wape(data["actual_validation"][vi], p * data["scale"] + data["mean"])
                    history.append({"epoch": epoch + 1, "train_mse_scaled": loss_sum / len(ti), "validation_wape_pct": score})
                    print(f"{self.name}/{level}/seed={seed} epoch={epoch + 1} validation_WAPE={score:.6f}", flush=True)
                    if score < best_score - 1e-6:
                        best_score = score
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= ctx.patience:
                            break
                if best_state is None:
                    raise RuntimeError("Training produced no valid checkpoint")
                temp = checkpoint.with_suffix(".tmp")
                torch.save(best_state, temp)
                temp.replace(checkpoint)
                write_json(config, {"model": self.name, "seed": seed, "history": history,
                                    "best_validation_wape_pct": best_score, "clip_nonnegative": False})
                model.load_state_dict(best_state)
            p = infer_neural(model, data[split], ids, ctx.device, ctx.batch_size)
            results.append(p * data["scale"] + data["mean"])
            audits.append({"seed": seed, "sources": [source(checkpoint), source(config)]})
            del model
        return np.mean(results, axis=0), {"action": "new_or_resumed_neural", "seeds": audits}
