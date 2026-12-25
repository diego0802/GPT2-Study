import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import pandas as pd
import matplotlib.pyplot as plt
from utils import *
from model import GPT2
from functions import init_weights, train_loop, eval_loop
from utils import resolve_steps

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_EPOCHS = 150
PATIENCE = 15

def experiment_2a():

    # Download and load dataset ATIS
    download_atis()
    train_raw = load_data('dataset/ATIS/train.json')
    test_raw = load_data('dataset/ATIS/test.json')

    # Creation of dev set (10% of the train set)
    train_raw, dev_raw = create_dev_set(train_raw, portion=0.10)
    
    # Dataloaders
    train_loader, dev_loader, test_loader, lang = get_dataloaders(
        train_raw, dev_raw, test_raw, batch_size=32
    )
    
    # GPT2 Configurations
    # ============================================================
    # Experiment definition for Part 2.A
    # Each step is incremental: it starts from the previous step's
    # configuration and applies the `changes` dict.
    # `comment` is mandatory for the report (including failed steps).
    # Set `failed=True` to keep the step in the report but NOT
    # propagate its change to subsequent steps.
    # ============================================================

    BASE = {
        "lr": 0.001,
        "d_model": 64,
        "n_heads": 2,
        "num_layers": 2,
        "ff_dim": 128,
        "dropout": 0.1,
    }

    STEPS = [
        # ---- Step 0: baseline (lr exploration) ----
        {
            "name": "0a_baseline_lr1e-3",
            "changes": {},
            "comment": "Baseline: d_model=64, n_heads=2, num_layers=2, ff_dim=128, "
                    "dropout=0.1, lr=1e-3. Reference point.",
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
            "name": "1_d_model_128",
            "changes": {"d_model": 128, "lr": 0.0005},
            "comment": "Increase d_model (64->128) keeping other hyperparameters fixed. "
                    "Isolates the effect of the embedding dimension.",
        },

        # ---- Step 2: n_heads only ----
        {
            "name": "2_n_heads_4",
            "changes": {"n_heads": 4},
            "comment": "Increase n_heads (2->4). More parallel attention patterns.",
        },

        # ---- Step 3: num_layers only ----
        {
            "name": "3_num_layers_3",
            "changes": {"num_layers": 3},
            "comment": "Increase num_layers (2->3). Deeper transformer.",
        },

        # ---- Step 4: ff_dim only ----
        {
            "name": "4_ff_dim_256",
            "changes": {"ff_dim": 256},
            "comment": "Increase ff_dim (128->256). Larger feed-forward capacity.",
        },

        # ---- Step 5: dropout ----
        {
            "name": "5_dropout_0.15",
            "changes": {"dropout": 0.15},
            "comment": "Add/strengthen dropout (0.1->0.15) before final output layers. "
                    "Regularization for overfitting.",
        },
    ]
    
    results = []

    resolved_steps = resolve_steps(BASE, STEPS)

    for config in resolved_steps:
        cfg = config["config"]
        print(f"\n{'='*70}")
        print(f"STEP:    {config['name']}")
        print(f"CHANGES: {config['changes']}")
        print(f"CONFIG:  {cfg}")
        print(f"COMMENT: {config['comment']}")
        print(f"{'='*70}")

        start_time = time.time()
        # Model
        model = GPT2(
            vocab_size=len(lang.word2id),
            slots_size=len(lang.id2slot),
            n_intents=len(lang.intent2id),
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            num_layers=config["num_layers"],
            ff_dim=config["ff_dim"],
            dropout=config["dropout"]
        ).to(DEVICE)

        # Initialize model
        model.apply(init_weights)
        
        # Count Parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Setup optimizer and loss functions
        optimizer = optim.AdamW(model.parameters(), lr=config["lr"])
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN) # Slot Loss
        criterion_intents = nn.CrossEntropyLoss() # Intent Loss

        # Early stopping setup
        best_f1 = 0
        best_model = model.state_dict()
        losses_train, losses_dev, sampled_epochs = [], [], []
        epoch_times = []
        best_epoch = 0
        patience = config["patience"]
        
        for epoch in range(N_EPOCHS):
            epoch_start = time.time()
            
            # Training phase
            loss = train_loop(train_loader, optimizer, criterion_slots, criterion_intents, model)
            avg_train_loss = np.mean(loss)
            losses_train.append(avg_train_loss)
            sampled_epochs.append(epoch)
            
            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)
            
            # Validation phase: evaluate on dev set
            results_dev, intent_res, loss_dev, intent_acc, intent_f1, slot_f1, slot_p, slot_r, avg_dev_loss = eval_loop(
                dev_loader, criterion_slots, criterion_intents, model, lang
            )
            losses_dev.append(avg_dev_loss)

            # Print metrics for current epoch
            print(f"Epoch {epoch}: "
                  f"Slot F1={slot_f1:.3f} | Slot P={slot_p:.3f} | Slot R={slot_r:.3f} | "
                  f"Intent Acc={intent_acc:.3f} | Intent F1={intent_f1:.3f} | "
                  f"Train Loss={avg_train_loss:.3f} | Dev Loss={avg_dev_loss:.3f} | "
                  f"Time={epoch_time:.1f}s")
            
            # Early stopping: save best model if Slot F1 improves
            if slot_f1 > best_f1:
                best_f1 = slot_f1
                best_model = np.copy.deepcopy(model).to('cpu')
                best_epoch = epoch
                patience_counter = PATIENCE  # Reset patience
            else:
                patience_counter -= 1
                if patience <= 0:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        # Test phase: evaluate best model
        model.load_state_dict(best_model)
        
        results_test, intent_test, _, intent_acc, intent_f1, slot_f1, slot_p, slot_r, _ = eval_loop(
            test_loader, criterion_slots, criterion_intents, model, lang
        )
        
        elapsed = time.time() - start_time
        avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
        
        # Store results
        results.append({
            "config": config,
            "d_model": config["d_model"],
            "layers": config["num_layers"],
            "dropout": config["dropout"],
            "params_total": total_params,
            "params_trainable": trainable_params,
            "slot_f1": slot_f1,
            "slot_p": slot_p,
            "slot_r": slot_r,
            "intent_acc": intent_acc,
            "intent_f1": intent_f1,
            "best_epoch": best_epoch,
            "total_epochs": len(sampled_epochs),
            "time_total": elapsed,
            "time_avg_epoch": avg_epoch_time,
            "best_train_loss": min(losses_train) if losses_train else 0,
            "best_dev_loss": min(losses_dev) if losses_dev else 0
        })
        
        print(f"\nTest Results: Slot F1={slot_f1:.3f} | Intent Acc={intent_acc:.3f} | Time: {elapsed:.1f}s")
        
        # Save report (CSV + plot)
        save_report_2a(
            config=cfg,
            losses_train=losses_train,
            losses_dev=losses_dev,
            sampled_epochs=sampled_epochs,
            final_slot_f1=slot_f1,
            final_slot_p=slot_p,
            final_slot_r=slot_r,
            final_intent_acc=intent_acc,
            final_intent_f1=intent_f1,
            name=config["name"],
            comment=config["comment"],
            best_epoch=best_epoch,
            params_total=total_params,
            time_total=elapsed,
        )
                
        # Save best model
        model_path = (
            f"best_model_2A_d{cfg['d_model']}_h{cfg['n_heads']}"
            f"_l{cfg['num_layers']}_ff{cfg['ff_dim']}_dr{cfg['dropout']}.pt"
        )
        torch.save(best_model.state_dict(), model_path)
    
    print("\n" + "=" * 140)
    print("FINAL RESULTS")
    print("=" * 140)
    print(f"{'Step':<25} {'Changes':<40} {'Slot F1':<10} {'Intent Acc':<10} "
        f"{'Best Ep':<8} {'Params (M)':<12} {'Time (s)':<10}")
    print("-" * 140)

    for r in results:
        changes_str = ", ".join(f"{k}={v}" for k, v in r["changes"].items()) or "(baseline)"
        if r["failed_step"]:
            changes_str += " [FAILED]"
        params_m = r["params_total"] / 1_000_000
        print(f"{r['step']:<25} {changes_str:<40} {r['slot_f1']:<10.3f} "
            f"{r['intent_acc']:<10.3f} {r['best_epoch']:<8} "
            f"{params_m:<12.2f} {r['time_total']:<10.1f}")
    print("=" * 140)

    # Best models
    best_slot = max(results, key=lambda x: x["slot_f1"])
    best_intent = max(results, key=lambda x: x["intent_acc"])
    print(f"\nBest Slot F1: {best_slot['step']} -> F1={best_slot['slot_f1']:.3f}")
    print(f"Best Intent Acc: {best_intent['step']} -> Acc={best_intent['intent_acc']:.3f}")

    # Save final CSV
    df_csv = pd.DataFrame(results)
    df_csv.to_csv("final_results_2A_complete.csv", index=False)
    print("Final table saved in 'final_results_2A_complete.csv'")

if __name__ == "__main__":
    experiment_2a()