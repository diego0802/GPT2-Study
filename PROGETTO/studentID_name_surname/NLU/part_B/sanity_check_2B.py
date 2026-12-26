import os
import torch
import numpy as np
from transformers import AutoTokenizer
from utils import download_atis, load_data, create_dev_set, Lang, ATISDataset, collate_fn_hf
from model import GPT2ForIntentSlots, BertForIntentSlots

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "/mnt/hf_cache"   # directory con spazio libero


def sanity_check_2b(save_dir=SAVE_DIR):
    """
    Quick sanity check for 2B:
    - loads a few ATIS examples
    - builds a small GPT-2 model
    - runs a forward pass + loss
    - saves a .pt file to save_dir (to verify write permission and space)
    """
    print("\n" + "=" * 60)
    print("SANITY CHECK 2.B")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Save dir: {save_dir}")

    # --- 0. Write permission + space ---
    os.makedirs(save_dir, exist_ok=True)
    test_file = os.path.join(save_dir, "_test.txt")
    try:
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
        print(f"✅ Write permission OK: {save_dir}")
    except Exception as e:
        print(f"❌ Cannot write to {save_dir}: {e}")
        return

    # --- 1. Dataset ---
    download_atis()
    train_raw = load_data("dataset/ATIS/train.json")
    test_raw = load_data("dataset/ATIS/test.json")
    train_raw, dev_raw = create_dev_set(train_raw, portion=0.10)

    words = sum([x["utterance"].split() for x in train_raw], [])
    corpus = train_raw + dev_raw + test_raw
    slots = set(sum([line["slots"].split() for line in corpus], []))
    intents = set([line["intent"] for line in corpus])
    lang = Lang(words, intents, slots, cutoff=0)

    print(f"✅ Dataset: train={len(train_raw)}, dev={len(dev_raw)}, test={len(test_raw)}")
    print(f"   Vocab={len(lang.word2id)}, Slots={len(lang.slot2id)}, Intents={len(lang.intent2id)}")

    # --- 2. Tokenizer + Dataset ---
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", add_prefix_space=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    pad_token_id = tokenizer.eos_token_id

    dataset = ATISDataset(train_raw[:8], tokenizer, lang.slot2id, lang.intent2id, model_type="gpt2")
    batch = collate_fn_hf([dataset[i] for i in range(8)], pad_token_id=pad_token_id, model_type="gpt2")

    print(f"✅ Batch: input_ids={batch['input_ids'].shape}, slot_ids={batch['slot_ids'].shape}, "
          f"intents={batch['intents'].shape}")

    # --- 3. Model ---
    model = GPT2ForIntentSlots(
        model_name="openai-community/gpt2",
        n_intents=len(lang.intent2id),
        n_slots=len(lang.slot2id),
        dropout=0.1,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model: {total_params / 1e6:.2f}M params")

    # --- 4. Forward + loss ---
    model.eval()
    with torch.no_grad():
        slot_logits, intent_logits = model(batch["input_ids"], batch["attention_mask"])

    criterion_slots = torch.nn.CrossEntropyLoss(ignore_index=-100)
    criterion_intents = torch.nn.CrossEntropyLoss()
    loss_slot = criterion_slots(slot_logits.transpose(1, 2), batch["slot_ids"])
    loss_intent = criterion_intents(intent_logits, batch["intents"])

    print(f"✅ slot_logits={tuple(slot_logits.shape)}, intent_logits={tuple(intent_logits.shape)}")
    print(f"✅ loss_slot={loss_slot.item():.4f}, loss_intent={loss_intent.item():.4f}")

    assert not torch.isnan(loss_slot), "loss_slot is NaN"
    assert not torch.isnan(loss_intent), "loss_intent is NaN"

    # --- 5. Save .pt to save_dir ---
    save_path = os.path.join(save_dir, "sanity_check_2b.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "model_type": "gpt2",
            "hf_name": "openai-community/gpt2",
            "n_intents": len(lang.intent2id),
            "n_slots": len(lang.slot2id),
        },
    }, save_path)
    size_mb = os.path.getsize(save_path) / (1024 ** 2)
    print(f"✅ Saved checkpoint: {save_path} ({size_mb:.1f} MB)")

    # --- 6. Clean up ---
    del model
    torch.cuda.empty_cache()

    print("=" * 60)
    print("✅ SANITY CHECK PASSED")
    print("=" * 60)


if __name__ == "__main__":
    sanity_check_2b()