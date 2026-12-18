import os
import urllib.request
import time
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from functions import *
from utils import download_dataset, get_dataloaders, save_report
from model import GPT2

def experiment_1a():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    download_dataset()
    
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print(f"Pad token ID: {tokenizer.pad_token_id}")

    # Configurations to test
    configs = [
        # BASELINE: Small model with basic hyperparameters
        # - lr=0.001: Initial learning rate to find a suitable starting point
        # - d_model=20: Minimal embedding dimension (too small, but serves as baseline)
        # - n_heads=1: Single attention head (simplest attention mechanism)
        # - num_layers=1: Single transformer block (minimal depth)
        # - ff_dim=20: Same as d_model (no expansion in feed-forward)
        # - dropout=0.0: No regularization (to observe overfitting)
        # - weight_tying=False: No weight sharing (standard setup)
        {"lr": 0.001, "d_model": 20, "n_heads": 1, "num_layers": 1, "ff_dim": 20, "dropout": 0.0, "weight_tying": False},

        # HYPERPARAMETER OPTIMIZATION: Increase d_model from 20 to 64
        # - lr=0.0005: Reduced learning rate for larger model
        # - d_model=64: 3.2x larger embedding dimension (more capacity)
        # - n_heads=1: Still single head (isolating d_model effect)
        # - num_layers=1: Same depth (isolating d_model effect)
        # - ff_dim=64: Expanded feed-forward to match d_model
        # - dropout=0.0: No dropout yet (testing pure capacity increase)
        # - weight_tying=False: No weight tying yet
        {"lr": 0.0005, "d_model": 64, "n_heads": 1, "num_layers": 1, "ff_dim": 64, "dropout": 0.0, "weight_tying": False},

        # HYPERPARAMETER OPTIMIZATION: Add multiple attention heads
        # - lr=0.0005: Same learning rate as config 2
        # - d_model=64: Same dimension as config 2
        # - n_heads=4: 4 attention heads (was 1) - more parallel attention patterns
        # - num_layers=1: Same depth
        # - ff_dim=64: Same feed-forward dimension
        # - dropout=0.0: Still no dropout
        # - weight_tying=False: Still no weight tying
        {"lr": 0.0005, "d_model": 64, "n_heads": 4, "num_layers": 1, "ff_dim": 64, "dropout": 0.0, "weight_tying": False},

        # DROPOUT LAYERS: Add dropout for regularization
        # - lr=0.0005: Same learning rate
        # - d_model=64: Same dimension
        # - n_heads=4: Same heads as config 3
        # - num_layers=1: Same depth
        # - ff_dim=64: Same feed-forward
        # - dropout=0.1: NEW: Dropout added after:
        #   * embeddings (token + positional sum)
        #   * attention weights (after softmax)
        #   * output projection in MultiHeadAttention
        #   * last linear layer in FeedForward
        # - weight_tying=False: Still no weight tying
        {"lr": 0.0005, "d_model": 64, "n_heads": 4, "num_layers": 1, "ff_dim": 64, "dropout": 0.1, "weight_tying": False},

        # WEIGHT TYING: Share weights between input embeddings and output layer
        # - lr=0.0005: Same learning rate
        # - d_model=64: Same dimension
        # - n_heads=4: Same heads
        # - num_layers=1: Same depth
        # - ff_dim=64: Same feed-forward
        # - dropout=0.1: Same dropout as config 4
        # - weight_tying=True: NEW: Input embedding (token_embed) and output layer (lm_head)
        #   share the exact same weights. This reduces parameters and can improve
        #   generalization by creating a consistent representation space.
        {"lr": 0.0005, "d_model": 64, "n_heads": 4, "num_layers": 1, "ff_dim": 64, "dropout": 0.1, "weight_tying": True},
    ]

    #Loss function: CrossEntropyLoss with padding token ignored
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    results = []
    
    for config in configs:
        print(f"\n{'='*60}\nTesting config: {config}\n{'='*60}")
        start_time = time.time()

        # Create DataLoaders for training, validation, and test sets
        # - train_loader: Used for model training
        # - dev_loader: Used for validation during training 
        # - test_loader: Used for final evaluation after training 
        train_loader, dev_loader, test_loader, tokenizer = get_dataloaders(
            tokenizer,
            "dataset/PennTreeBank/ptb.train.txt",
            "dataset/PennTreeBank/ptb.valid.txt", 
            "dataset/PennTreeBank/ptb.test.txt",
            batch_size=32,
            device=device
        )

        #Model adopted
        model = GPT2(
            vocab_size=len(tokenizer),
            pos_emb_size=1024,
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            num_layers=config["num_layers"],
            ff_dim=config["ff_dim"],
            dropout=config["dropout"],
            weight_tying=config["weight_tying"]
        )

        # Dynamic handling of epochs based on model size:
        # - Larger models (d_model >= 64) get more epochs to fully converge
        # - Smaller models (d_model < 64) get fewer epochs (they learn faster)
        if config["d_model"] >= 64:
            n_epochs = 30
        else:
            n_epochs = 25

        #Train
        best_model, best_ppl, losses_train, losses_dev = train_model(
            model, 
            train_loader, 
            dev_loader, 
            criterion,
            tokenizer,
            lr=config["lr"],
            n_epochs=n_epochs,
            patience=3,
            device=device
        )
        
        # Test
        test_ppl, test_loss, test_acc = eval_loop(test_loader, criterion, best_model, tokenizer)
        elapsed = time.time() - start_time

        #Adding results to a list of results
        results.append({
            "config": config,
            "best_val_ppl": best_ppl,
            "test_ppl": test_ppl,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "time": elapsed
        })
        
        print(f"Val PPL: {best_ppl:.2f} | Test PPL: {test_ppl:.2f} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Time: {elapsed:.1f}s")

        #Save report for that specific model
        save_report(
            config=config,
            losses_train=losses_train,
            losses_dev=losses_dev,
            sampled_epochs=list(range(len(losses_train))),
            final_ppl=test_ppl,
            final_loss=test_loss,
            final_acc=test_acc
        )

        #Saving the best model configuration
        torch.save(best_model.state_dict(), f"best_model_d{config['d_model']}_l{config['num_layers']}.pt")
        print(f"Model Saved: best_model_d{config['d_model']}_l{config['num_layers']}.pt")
    
    # Final Table
    print("\n" + "="*80)
    print("Final Results Table")
    print("="*80)
    print(f"{'d_model':<8} {'layers':<6} {'dropout':<8} {'tying':<6} {'Val PPL':<10} {'Test PPL':<10} {'Test Acc':<10} {'Time (s)':<10}")
    print("-"*80)
    for r in results:
        c = r["config"]
        print(f"{c['d_model']:<8} {c['num_layers']:<6} {c['dropout']:<8} {str(c['weight_tying']):<6} "
              f"{r['best_val_ppl']:<10.2f} {r['test_ppl']:<10.2f} {r['test_acc']:<10.4f} {r['time']:<10.1f}")
    print("="*80)

    df_final = pd.DataFrame(results)
    df_final.to_csv("final_results.csv", index=False)
    print("Final Table Saved: 'final_results.csv'")

if __name__ == "__main__":
    experiment_1a()