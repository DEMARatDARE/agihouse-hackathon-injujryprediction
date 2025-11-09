from dataclasses import dataclass, field
from peft import LoraConfig, get_peft_model
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, set_seed, Trainer, TrainingArguments
from qwen_vl_utils import process_vision_info
import json, os, torch, random
from copy import deepcopy

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def normalize_image_count(messages, fixed_count=5):
    messages = deepcopy(messages)
    for msg in messages:
        if msg["role"] == "user" and isinstance(msg["content"], list):
            images = [item for item in msg["content"] if item["type"] == "image"]
            if len(images) != fixed_count:
                new_content = []
                for item in msg["content"]:
                    if item["type"] == "image":
                        new_content.append(item)
                
                if len(new_content) > fixed_count:
                    new_content = new_content[:fixed_count]
                elif len(new_content) < fixed_count:
                    while len(new_content) < fixed_count:
                        new_content.append(new_content[-1])
                
                for item in msg["content"]:
                    if item["type"] == "text":
                        new_content.append(item)
                        break
                
                msg["content"] = new_content
    return messages

def preprocess_vlm_batch(examples, processor, fixed_image_count=5):
    texts, images_list = [], []
    
    for example in examples:
        messages = normalize_image_count(example["messages"], fixed_image_count)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, _ = process_vision_info(messages)
        texts.append(text)
        images_list.append(image_inputs)
    
    inputs = processor(text=texts, images=images_list, return_tensors="pt", padding=True)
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
    
    print("Loading Qwen2-VL...")
    processor = AutoProcessor.from_pretrained(script_args.model_id)
    
    # Load with CPU device map to avoid Neuron compilation
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        script_args.model_id, 
        torch_dtype=torch.bfloat16,
        device_map="cpu"
    )
    
    print("Configuring LoRA...")
    config = LoraConfig(r=script_args.lora_r, lora_alpha=script_args.lora_alpha, lora_dropout=script_args.lora_dropout, target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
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
    
    trainer = Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=eval_data, data_collator=lambda data: preprocess_vlm_batch(data, processor, script_args.fixed_image_count))
    
    print("\nTraining on CPU (Neuron incompatible with Qwen2-VL)...\n")
    trainer.train()
    
    final_model_path = os.path.join(script_args.output_dir, "merged_model")
    model.save_pretrained(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"✓ Saved to {final_model_path}")

@dataclass
class ScriptArguments:
    model_id: str = field(default="Qwen/Qwen2-VL-2B-Instruct")
    train_path: str = field(default="/home/ubuntu/environment/injury_dataset_train.jsonl")
    eval_path: str = field(default="/home/ubuntu/environment/injury_dataset_eval.jsonl")
    output_dir: str = field(default="/home/ubuntu/environment/ml/injury_model")
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    learning_rate: float = field(default=5e-5)
    max_steps: int = field(default=500)
    fixed_image_count: int = field(default=5)

if __name__ == "__main__":
    from transformers import HfArgumentParser
    parser = HfArgumentParser([ScriptArguments])
    script_args = parser.parse_args_into_dataclasses()[0]
    set_seed(42)
    training_function(script_args)
