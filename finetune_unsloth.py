from unsloth import FastVisionModel
from datasets import Dataset
import torch, json

def load_jsonl(path):
    with open(path, 'r') as f:
        return [json.loads(line) for line in f]

def convert_to_unsloth_format(data):
    formatted = []
    for ex in data:
        images, text, response = [], "", ""
        for msg in ex["messages"]:
            if msg["role"] == "user":
                for item in msg["content"]:
                    if item["type"] == "image":
                        images.append(item["image"])
                    elif item["type"] == "text":
                        text = item["text"]
            elif msg["role"] == "assistant":
                response = msg["content"]
        
        formatted.append({
            "images": images[:1],
            "conversations": [
                {"role": "user", "content": f"<image>\n{text}"},
                {"role": "assistant", "content": response}
            ]
        })
    return formatted

print("Loading Qwen2-VL with Unsloth...")
model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/Qwen2-VL-2B-Instruct",
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth"
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    random_state=42,
)

print("Loading datasets...")
train_data = convert_to_unsloth_format(load_jsonl("/home/ubuntu/environment/injury_dataset_train.jsonl"))
eval_data = convert_to_unsloth_format(load_jsonl("/home/ubuntu/environment/injury_dataset_eval.jsonl"))

train_dataset = Dataset.from_list(train_data)
eval_dataset = Dataset.from_list(eval_data)
print(f"✓ {len(train_dataset)} train, {len(eval_dataset)} eval")

from transformers import TrainingArguments
from unsloth import is_bfloat16_supported, UnslothVisionDataCollator
from trl import SFTTrainer

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer),
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=TrainingArguments(
        output_dir="/home/ubuntu/environment/ml/injury_model",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=500,
        learning_rate=5e-5,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        save_strategy="steps",
        save_steps=500,
        eval_strategy="steps",
        eval_steps=500,
    ),
)

print("\nTraining with Unsloth (GPU optimized)...\n")
trainer.train()

print("\nSaving model...")
model.save_pretrained("/home/ubuntu/environment/ml/injury_model/merged_model")
tokenizer.save_pretrained("/home/ubuntu/environment/ml/injury_model/merged_model")
print("✓ Complete!")
