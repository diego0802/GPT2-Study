import os
import time
import math
import copy
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from functions import train_model, eval_loop
from utils import download_dataset, get_dataloaders, save_report, resolve_steps
from model import GPT2


# ============================================================
# Experiment definition for Part 1.A
# Each step is incremental: it starts from the previous step's
# configuration and applies the `changes` dict.
# `comment` is mandatory for the report (including failed steps).
# Set `failed=True` to keep the step in the report but NOT
# propagate its change to subsequent steps.
# ============================================================

BASE = {
    "lr": 0.001,
    "d_model": 20,
    "n_heads": 1,
    "num_layers": 1,
    "ff_dim": 20,
    "dropout": 0.0,
    "weight_tying": False,
}

STEPS = [
    # ---- Step 0: baseline (lr exploration) ----
    {
        "name": "0a_baseline_lr1e-3",
        "changes": {},
        "comment": "Baseline with lr=1e-3, minimal model. Reference point.",
    },
    {
        "name": "0b_baseline_lr5e-4",
        "changes": {"lr": 0.0005},
        "comment": "Baseline with lower lr. Check if 1e-3 is too high for AdamW.",
    },
    {
        "name": "0c_baseline_lr1e-4",
        "changes": {"lr": 0.0001},
        "comment": "Baseline with even lower lr. Identify the best lr before scaling.",
    },

    # ---- Step 1: d_model only ----
    {
        "name": "1_d_model_64",
        "changes": {"d_model": 64, "lr": 0.0005},
        "comment": "Increase d_model (20->64) keeping ff_dim=20. "
                   "Isolates the effect of the embedding dimension.",
    },

    # ---- Step 2: ff_dim only ----
    {
        "name": "2_ff_dim_64",
        "changes": {"ff_dim": 64},
        "comment": "Increase ff_dim (20->64) to match d_model. "
                   "Feed-forward expansion restored.",
    },

    # ---- Step 3: n_heads ----
    {
        "name": "3_n_heads_4",
        "changes": {"n_heads": 4},
        "comment": "Multiple attention heads (1->4). More parallel attention patterns.",
    },

    # ---- Step 4: num_layers ----
    {
        "name": "4_num_layers_2",
        "changes": {"num_layers": 2},
        "comment": "Add a second transformer block. More depth. "
                   "If PPL worsens, this step will be kept as a failed experiment "
                   "and reverted for subsequent steps.",
    },

    # ---- Step 5: dropout ----
    {
        "name": "5_dropout_0.1",
        "changes": {"dropout": 0.1},
        "comment": "Add dropout in 4 places (embeddings, attention weights, "
                   "out_proj, FF last linear). Regularization for overfitting.",
    },

    # ---- Step 6: weight tying ----
    {
        "name": "6_weight_tying",
        "changes": {"weight_tying": True},
        "comment": "Share token_embed and lm_head weights. "
                   "Fewer parameters, consistent representation space.",
    },
]


def experiment_1a():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    download_dataset()

    # Configure the tokenizer ONCE here.
    # get_dataloaders must NOT touch pad_token (single source of truth).
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print(f"Pad token ID: {tokenizer.pad_token_id}")

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # Uniform training budget for all steps.
    # Early stopping (patience) decides when to actually stop.
    N_EPOCHS = 50
    PATIENCE = 5
    MIN_DELTA = 1.0

    resolved_steps = resolve_steps(BASE, STEPS)
    results = []

    for step in resolved_steps:
        cfg = step["config"]

        print(f"\n{'='*70}")
        print(f"STEP:    {step['name']}")
        print(f"CHANGES: {step['changes']}")
        print(f"CONFIG:  {cfg}")
        print(f"COMMENT: {step['comment']}")
        if step.get("failed", False):
            print("NOTE:    marked as FAILED -> change will NOT propagate")
        print(f"{'='*70}")

        start_time = time.time()

        # DataLoaders: tokenizer is already configured above.
        train_loader, dev_loader, test_loader, tokenizer = get_dataloaders(
            tokenizer,
            "dataset/PennTreeBank/ptb.train.txt",
            "dataset/PennTreeBank/ptb.valid.txt",
            "dataset/PennTreeBank/ptb.test.txt",
            batch_size=32,
            device=device,
        )

        model = GPT2(
            vocab_size=len(tokenizer),
            pos_emb_size=1024,
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            num_layers=cfg["num_layers"],
            ff_dim=cfg["ff_dim"],
            dropout=cfg["dropout"],
            weight_tying=cfg["weight_tying"],
        )

        # Train (train_model calls init_weights with weight_tying awareness)
        best_model, best_ppl, losses_train, losses_dev = train_model(
            model,
            train_loader,
            dev_loader,
            criterion,
            tokenizer,
            lr=cfg["lr"],
            n_epochs=N_EPOCHS,
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            device=device,
        )

        # Evaluate on test set -> (ppl, loss)
        test_ppl, test_loss = eval_loop(
            test_loader, criterion, best_model, tokenizer
        )
        elapsed = time.time() - start_time

        status = "PASS" if test_ppl < 250 else "FAIL"

        results.append({
            "step": step["name"],
            "config": cfg,
            "changes": step["changes"],
            "comment": step["comment"],
            "failed_step": step.get("failed", False),
            "best_val_ppl": best_ppl,
            "test_ppl": test_ppl,
            "test_loss": test_loss,
            "status": status,
            "time": elapsed,
        })

        print(
            f"Val PPL: {best_ppl:.2f} | Test PPL: {test_ppl:.2f} "
            f"| Test Loss: {test_loss:.4f} "
            f"| Status: {status} | Time: {elapsed:.1f}s"
        )

        # Save per-step report (CSV + plot + TXT with comment)
        save_report(
            config=cfg,
            losses_train=losses_train,
            losses_dev=losses_dev,
            sampled_epochs=list(range(len(losses_train))),
            final_ppl=test_ppl,
            final_loss=test_loss,
            name=step["name"],
            comment=step["comment"],
        )

        # Save best model for this step
        model_path = f"best_{step['name']}.pt"
        torch.save(best_model.state_dict(), model_path)
        print(f"Model saved: {model_path}")

    # ---------------- Final summary table ----------------
    print("\n" + "=" * 110)
    print("FINAL RESULTS")
    print("=" * 110)
    print(
        f"{'Step':<25} {'Changes':<45} {'Val PPL':<10} "
        f"{'Test PPL':<10} {'Status':<6} {'Time(s)':<8}"
    )
    print("-" * 110)

    for r in results:
        changes_str = ", ".join(f"{k}={v}" for k, v in r["changes"].items()) or "(baseline)"
        if r["failed_step"]:
            changes_str += " [FAILED]"
        print(
            f"{r['step']:<25} {changes_str:<45} {r['best_val_ppl']:<10.2f} "
            f"{r['test_ppl']:<10.2f} "
            f"{r['status']:<6} {r['time']:<8.1f}"
        )
    print("=" * 110)

    # Save final CSV (flatten config into columns for readability)
    flat_rows = []
    for r in results:
        c = r["config"]
        flat_rows.append({
            "step": r["step"],
            "changes": ", ".join(f"{k}={v}" for k, v in r["changes"].items()),
            "failed_step": r["failed_step"],
            "lr": c["lr"],
            "d_model": c["d_model"],
            "n_heads": c["n_heads"],
            "num_layers": c["num_layers"],
            "ff_dim": c["ff_dim"],
            "dropout": c["dropout"],
            "weight_tying": c["weight_tying"],
            "best_val_ppl": r["best_val_ppl"],
            "test_ppl": r["test_ppl"],
            "test_loss": r["test_loss"],
            "status": r["status"],
            "time": r["time"],
            "comment": r["comment"],
        })

    df_final = pd.DataFrame(flat_rows)
    df_final.to_csv("final_results.csv", index=False)
    print("Final table saved: 'final_results.csv'")


if __name__ == "__main__":
    experiment_1a()