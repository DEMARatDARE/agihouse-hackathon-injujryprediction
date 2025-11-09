from dataclasses import dataclass, field
from peft import LoraConfig, get_peft_model
from transformers import LlavaForConditionalGeneration, AutoProcessor, set_seed, Trainer, TrainingArguments, HfArgumentParser
import json, os, torch, random
from PIL import Image

def load_jsonl(path):
    with open(path, 'r') as f:
        return [json.loads(line) for line in f]

def preprocess_llava_batch(examples, processor):
    texts, images = [], []
    
    for ex in examples:
        user_text, assistant_text, img = "", "", None
        for msg in ex["messages"]:
            if msg["role"] == "user":
                for item in msg["content"]:
                    if item["type"] == "image" and img is None:
                        img = Image.open(item["image"]).convert("RGB")
                    elif item["type"] == "text":
                        user_text = item["text"]
            elif msg["role"] == "assistant":
                assistant_text = msg["content"]
        
        if img:
            images.append(img)
            texts.append(f"USER: <image>\n{user_text}\nASSISTANT: {assistant_text}")
    
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"] = labels
    return inputs

def training_function(script_args):
    print("Loading datasets...")
    train_data = load_jsonl(script_args.train_path)
    eval_data = load_jsonl(script_args.eval_path)
    print(f"✓ {len(train_data)} train, {len(eval_data)} eval")
    
    random.seed(23)
    random.shuffle(train_data)
    
    print("Loading LLaVA...")
    processor = AutoProcessor.from_pretrained(script_args.model_id)
    model = LlavaForConditionalGeneration.from_pretrained(script_args.model_id, torch_dtype=torch.bfloat16, device_map="cpu")
    
    print("Configuring LoRA...")
    config = LoraConfig(r=script_args.lora_r, lora_alpha=script_args.lora_alpha, lora_dropout=script_args.lora_dropout, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=script_args.learning_rate,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
        eval_strategy="steps",
        eval_steps=500,
        max_steps=script_args.max_steps,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        use_cpu=True
    )
    
    trainer = Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=eval_data, data_collator=lambda data: preprocess_llava_batch(data, processor))
    
    print("\nTraining LLaVA on CPU...\n")
    trainer.train()
    
    final_model_path = os.path.join(script_args.output_dir, "merged_model")
    model.save_pretrained(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"✓ Saved to {final_model_path}")

@dataclass
class ScriptArguments:
    model_id: str = field(default="llava-hf/llava-1.5-7b-hf")
    train_path: str = field(default="/home/ubuntu/environment/injury_dataset_train.jsonl")
    eval_path: str = field(default="/home/ubuntu/environment/injury_dataset_eval.jsonl")
    output_dir: str = field(default="/home/ubuntu/environment/ml/injury_model")
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    learning_rate: float = field(default=5e-5)
    max_steps: int = field(default=2)

if __name__ == "__main__":
    parser = HfArgumentParser([ScriptArguments])
    script_args = parser.parse_args_into_dataclasses()[0]
    set_seed(42)
    training_function(script_args)
