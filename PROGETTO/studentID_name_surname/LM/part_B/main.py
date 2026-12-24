import math

import torch
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
import time
import pandas as pd
from transformers import AutoTokenizer, GPT2LMHeadModel
from model import GPT2_LoRA
from utils import download_dataset, get_dataloaders, save_report
from functions import eval_loop_1b, train_model_1b

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N_EPOCHS = 50
MIN_DELTA = 1
PATIENCE = 5

def sanity_check(tokenizer, device):
    """One-shot sanity check: verify LoRA model gives realistic PPL (~30-60),
    not ~1.3 (which would mean the causal mask is broken)."""

    print("\n" + "=" * 60)
    print("SANITY CHECK: LoRA model forward pass")
    print("=" * 60)

    # Build a tiny batch from the tokenizer
    sample_texts = [
        "The cat sat on the mat.",
        "I go to Miami every summer.",
        "Language models predict the next token.",
    ]
    tokenized = tokenizer(sample_texts, padding=True, return_tensors="pt")
    input_ids = tokenized.input_ids.to(device)
    labels = input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100

    # Load LoRA model
    model = GPT2_LoRA.from_pretrained(
        "openai-community/gpt2", rank=4, alpha=8
    ).to(device)
    model.eval()

    with torch.no_grad():
        out = model(input_ids, labels=labels)
        loss = out.loss.item()
        ppl = math.exp(loss)

    print(f"loss: {loss:.4f}")
    print(f"ppl:  {ppl:.2f}")

    if ppl < 5.0:
        print("⚠️  WARNING: PPL < 5 is suspiciously low. "
              "The causal mask may be broken (model seeing the future).")
    elif ppl > 200.0:
        print("⚠️  WARNING: PPL > 200 is suspiciously high. "
              "Check tokenizer / label shifting.")
    else:
        print("✅ Sanity check passed: PPL in realistic range (~30-60 expected).")

    # Free memory before training
    del model
    torch.cuda.empty_cache()

    print("=" * 60 + "\n")

def experiment_1b():
    print(f"Using device: {DEVICE}")
    download_dataset()
    
    # Setup tokenizer (use EOS as padding)
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    print("SANITY CHECK: LoRA model forward pass")
    sanity_check(tokenizer, DEVICE)
    
    # Load data into DataLoaders (train, dev, test)
    train_loader, dev_loader, test_loader, tokenizer = get_dataloaders(
        tokenizer,
        "dataset/PennTreeBank/ptb.train.txt",
        "dataset/PennTreeBank/ptb.valid.txt",
        "dataset/PennTreeBank/ptb.test.txt",
        batch_size=32,
        device=DEVICE
    )
    
    # LoRA hyperparameter configurations to test
    configs = [

        # CONFIG 1: Smallest rank (minimal adaptation)
        # - rank=1: Minimal LoRA dimension (most parameter-efficient)
        # - alpha=1: Standard scaling factor
        # - lr=1e-4: Higher learning rate for small adaptation (converges faster)
        {"rank": 1, "alpha": 1, "lr": 1e-4},

        # CONFIG 2: Slightly larger rank
        # - rank=2: 2x larger LoRA dimension (more capacity)
        # - alpha=1: Same scaling factor
        # - lr=1e-4: Same learning rate (small models can handle higher LR)
        {"rank": 2, "alpha": 2, "lr": 1e-4},

        # CONFIG 3: Medium rank with reduced learning rate
        # - rank=4: 4x larger LoRA dimension (balanced capacity)
        # - alpha=1: Same scaling factor
        # - lr=5e-5: Reduced LR for larger adaptation (prevents instability)
        {"rank": 4, "alpha": 4, "lr": 1e-4},

        # CONFIG 4: Higher rank with alpha scaling
        # - rank=8: 8x larger LoRA dimension (more expressive)
        # - alpha=2: Higher scaling factor (amplifies LoRA contribution)
        # - lr=5e-5: Same LR (larger models need stable training)
        {"rank": 8, "alpha": 8, "lr": 1e-4},

        # CONFIG 5: Largest rank with stronger regularization
        # - rank=16: 16x larger LoRA dimension (maximum capacity tested)
        # - alpha=2: Same scaling factor
        # - lr=2e-5: Lowest LR (largest adaptation needs most stable training
        {"rank": 16, "alpha": 16, "lr": 1e-4},
    ]
    
    results = []
    
    for config in configs:
        print(f"\n{'='*60}\nTesting LoRA: rank={config['rank']}, alpha={config['alpha']}, lr={config['lr']}")
        start_time = time.time()
        
        model = GPT2_LoRA.from_pretrained(
            "openai-community/gpt2",
            rank=config["rank"],
            alpha=config["alpha"],
        )
        model.to(DEVICE)
        
        # Print trainable parameters for verification
        trainable = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"Trainable: {name}")
                trainable += param.numel()
        print(f"Total trainable params: {trainable:,}")

        # Train model with early stopping
        best_model, best_ppl, losses_train, losses_dev = train_model_1b(
            model, train_loader, dev_loader, tokenizer,
            lr=config["lr"],
            n_epochs=N_EPOCHS,      
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            device=DEVICE
        )
        
        # Evaluate on test set
        test_ppl, test_loss = eval_loop_1b(test_loader, best_model, tokenizer, DEVICE)
        elapsed = time.time() - start_time
        
        # Store results
        results.append({
            "config": config,
            "best_val_ppl": best_ppl,
            "test_ppl": test_ppl,
            "test_loss": test_loss,
            "time": elapsed
        })
        
        print(f"Val PPL: {best_ppl:.2f} | Test PPL: {test_ppl:.2f} | Test Loss: {test_loss:.4f} | Time: {elapsed:.1f}s")

        # Save report (CSV + plot) and model        
        save_report(
                    config=config,
                    losses_train=losses_train,
                    losses_dev=losses_dev,
                    sampled_epochs=list(range(len(losses_train))),
                    final_ppl=test_ppl,
                    final_loss=test_loss,
                )
                
        torch.save(best_model.state_dict(), f"best_model_rank{config['rank']}_alpha{config['alpha']}.pt")
        print(f"Model Saved: best_model_rank{config['rank']}_alpha{config['alpha']}.pt")

        # Print summary table
        print("\n" + "="*80)
        print("Final Table")
        print("="*80)
        print(f"{'rank':<6} {'alpha':<6} {'lr':<12} {'Val PPL':<10} {'Test PPL':<10} {'Test Acc':<10} {'Time (s)':<10}")
        print("-"*80)
        for r in results:
            c = r["config"]
            print(f"{c['rank']:<6} {c['alpha']:<6} {c['lr']:<12} "
                f"{r['best_val_ppl']:<10.2f} {r['test_ppl']:<10.2f} {r['time']:<10.1f}")
        print("="*80)

        # Save final results to CSV
        df_final = pd.DataFrame(results)
        df_final.to_csv("final_results_1B.csv", index=False)
        print("Final table saved in: 'final_results_1B.csv'")

if __name__ == "__main__":
    experiment_1b()