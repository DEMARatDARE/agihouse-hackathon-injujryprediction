from dataclasses import dataclass, field
from peft import LoraConfig, get_peft_model
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, set_seed, Trainer, TrainingArguments
from qwen_vl_utils import process_vision_info
import json, os, torch, random
from PIL import Image
from torch.utils.data import Dataset as TorchDataset

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

class VLMDataset(TorchDataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def preprocess_vlm_batch(examples, processor):
    texts = []
    images_list = []
    
    for example in examples:
        messages = example["messages"]
        for msg in messages:
            if msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    msg_images = []
                    msg_text = ""
                    for item in content:
                        if item["type"] == "image":
                            try:
                                img = Image.open(item["image"]).convert("RGB")
                                msg_images.append(img)
                            except Exception as e:
                                print(f"Warning: {e}")
                        elif item["type"] == "text":
                            msg_text = item["text"]
                    images_list.append(msg_images)
                    texts.append(msg_text)
    
    inputs = processor(text=texts, images=images_list, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    return inputs

def training_function(script_args):
    print("Loading datasets...")
    train_data = load_jsonl(script_args.train_path)
    eval_data = load_jsonl(script_args.eval_path)
    
    print(f"✓ Loaded {len(train_data)} train examples")
    print(f"✓ Loaded {len(eval_data)} eval examples")
    
    random.seed(23)
    random.shuffle(train_data)
    
    train_dataset = VLMDataset(train_data)
    eval_dataset = VLMDataset(eval_data)
    
    print("\nLoading Qwen2-VL processor and model...")
    processor = AutoProcessor.from_pretrained(script_args.model_id)
    model = Qwen2VLForConditionalGeneration.from_pretrained(script_args.model_id, torch_dtype=torch.bfloat16, device_map="auto")
    
    print("Configuring LoRA...")
    config = LoraConfig(r=script_args.lora_r, lora_alpha=script_args.lora_alpha, lora_dropout=script_args.lora_dropout, target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(output_dir=script_args.output_dir, num_train_epochs=1, per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4, learning_rate=script_args.learning_rate, bf16=True, logging_steps=10, save_strategy="steps", save_steps=500, evaluation_strategy="steps", eval_steps=500, save_total_limit=3, max_steps=script_args.max_steps, remove_unused_columns=False, dataloader_num_workers=0)
    
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=lambda data: preprocess_vlm_batch(data, processor))
    
    print("\nStarting training...\n")
    trainer.train()
    
    print("\nEvaluating...")
    eval_results = trainer.evaluate()
    print(f"✓ Final eval loss: {eval_results.get('eval_loss', 'N/A'):.4f}")
    
    final_model_path = os.path.join(script_args.output_dir, "merged_model")
    model.save_pretrained(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"✓ Model saved to {final_model_path}")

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
    max_steps: int = field(default=1500)

if __name__ == "__main__":
    from optimum.neuron import NeuronHfArgumentParser as HfArgumentParser
    parser = HfArgumentParser([ScriptArguments])
    script_args = parser.parse_args_into_dataclasses()[0]
    set_seed(42)
    training_function(script_args)
