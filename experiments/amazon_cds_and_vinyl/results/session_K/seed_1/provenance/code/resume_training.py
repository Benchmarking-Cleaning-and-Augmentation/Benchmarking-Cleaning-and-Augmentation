"""Restore a locally produced RecBole checkpoint without resetting epoch limits."""
from pathlib import Path
import shutil


def restore_training(trainer, checkpoint_path, train_data=None, valid_data=None):
    import torch

    source = Path(checkpoint_path)
    checkpoint = torch.load(source, map_location=trainer.device, weights_only=False)
    for key in ("model", "seed", "epochs", "eval_step", "stopping_step",
                "train_batch_size", "eval_batch_size", "valid_metric",
                "MAX_ITEM_LIST_LENGTH", "hidden_size", "inner_size", "n_layers",
                "n_heads", "learning_rate", "loss_type"):
        if checkpoint["config"][key] != trainer.config[key]:
            raise ValueError(f"Resume configuration differs for {key}")
    trainer.model.load_state_dict(checkpoint["state_dict"])
    trainer.model.load_other_parameter(checkpoint.get("other_parameter"))
    trainer.optimizer.load_state_dict(checkpoint["optimizer"])
    trainer.start_epoch = int(checkpoint["epoch"]) + 1
    trainer.cur_step = int(checkpoint["cur_step"])
    trainer.best_valid_score = float(checkpoint["best_valid_score"])
    trainer.best_valid_result = checkpoint.get("best_valid_result") or {
        trainer.config["valid_metric"].lower(): trainer.best_valid_score
    }
    # Keep a best model available even if no subsequent validation improves.
    target = Path(trainer.saved_model_file)
    best_source = Path(checkpoint.get("best_model_path", str(source)))
    if best_source.resolve() != target.resolve():
        shutil.copy2(best_source, target)
    rng_available = "rng_state" in checkpoint
    if rng_available:
        import random
        import numpy as np
        rng = checkpoint["rng_state"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        for name, loader in (("train", train_data), ("valid", valid_data)):
            for label, obj in ((name, loader), (name + "_sampler", getattr(loader, "sampler", None))):
                generator = getattr(obj, "generator", None)
                if label in checkpoint.get("loader_rng", {}) and generator is not None:
                    generator.set_state(checkpoint["loader_rng"][label])
    print(f"RESUME: next epoch index={trainer.start_epoch}; "
          f"total epochs cap={trainer.epochs}; cur_step={trainer.cur_step}; "
          f"best_valid_score={trainer.best_valid_score}; optimizer restored", flush=True)
    print("RESUME: RNG restored" if rng_available else
          "RESUME: prior checkpoint has no RNG state; seeded runtime RNG is used.", flush=True)
    return {"checkpoint": str(source), "checkpoint_epoch": int(checkpoint["epoch"]),
            "start_epoch": trainer.start_epoch, "optimizer_restored": True,
            "rng_state_available": rng_available}


def recovery_callback(trainer, train_data, valid_data, run_dir):
    """Persist current state after scheduled validation; never change its cadence."""
    import datetime
    import json
    import random
    import numpy as np
    import torch

    path = Path(run_dir) / "recovery/latest.pth"
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch, valid_score):
        loader_rng = {}
        for name, loader in (("train", train_data), ("valid", valid_data)):
            for label, obj in ((name, loader), (name + "_sampler", getattr(loader, "sampler", None))):
                generator = getattr(obj, "generator", None)
                if generator is not None:
                    loader_rng[label] = generator.get_state()
        state = {
            "config": trainer.config, "epoch": epoch, "cur_step": trainer.cur_step,
            "best_valid_score": trainer.best_valid_score,
            "best_valid_result": trainer.best_valid_result,
            "state_dict": trainer.model.state_dict(),
            "other_parameter": trainer.model.other_parameter(),
            "optimizer": trainer.optimizer.state_dict(),
            "best_model_path": str(trainer.saved_model_file),
            "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                          "torch": torch.get_rng_state()}, "loader_rng": loader_rng,
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp, pickle_protocol=4)
        tmp.replace(path)
        progress = {"epoch_zero_based": epoch, "epochs_completed": epoch + 1,
                    "valid_score": float(valid_score),
                    "best_valid_score": float(trainer.best_valid_score),
                    "cur_step": trainer.cur_step, "recovery_checkpoint": str(path),
                    "best_checkpoint": str(trainer.saved_model_file),
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        info = Path(run_dir) / "training-progress.json"
        tmp_info = info.with_suffix(".tmp")
        tmp_info.write_text(json.dumps(progress, indent=2) + "\n")
        tmp_info.replace(info)
        print(f"RECOVERY: saved validation epoch {epoch} -> {path}", flush=True)
    return save
