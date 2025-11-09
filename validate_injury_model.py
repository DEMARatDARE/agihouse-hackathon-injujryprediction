from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
import os

def create_test_images():
    """Create test images for both modes."""
    from generate_injury_dataset_production import create_court_video_frame, create_xray_image
    
    test_dir = "/home/ubuntu/environment/injury_images"
    os.makedirs(test_dir, exist_ok=True)
    
    # Movement analysis tests
    acl_bio = {'knee_valgus': 22.0, 'knee_flexion': 18.0, 'grf': 3.2}
    acl_path = os.path.join(test_dir, "test_movement_acl.png")
    create_court_video_frame(acl_bio, "cutting_acl", "ATH_042", "23", acl_path)
    
    safe_bio = {'knee_valgus': 5.0, 'knee_flexion': 50.0}
    safe_path = os.path.join(test_dir, "test_movement_safe.png")
    create_court_video_frame(safe_bio, "safe_cutting", "ATH_015", "7", safe_path)
    
    ankle_bio = {'ankle_inversion': 38.0, 'knee_flexion': 15.0}
    ankle_path = os.path.join(test_dir, "test_movement_ankle.png")
    create_court_video_frame(ankle_bio, "ankle_inversion", "ATH_089", "12", ankle_path)
    
    # Medical image tests
    xray_acl_path = os.path.join(test_dir, "test_xray_acl.png")
    create_xray_image(["ACL_tear", "MCL_sprain"], "knee", "ATH_042", xray_acl_path)
    
    xray_ankle_path = os.path.join(test_dir, "test_xray_ankle.png")
    create_xray_image(["ankle_sprain"], "ankle", "ATH_089", xray_ankle_path)
    
    return acl_path, safe_path, ankle_path, xray_acl_path, xray_ankle_path

def test_model():
    print("Creating test images...")
    acl_img, safe_img, ankle_img, xray_acl, xray_ankle = create_test_images()
    print("✓ Test images created")
    
    print("\nLoading Qwen2-VL model...")
    model_path = "/home/ubuntu/environment/ml/injury_model/merged_model"
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    print("✓ Model loaded")
    
    test_cases = [
        {
            "name": "Movement Analysis - High-Risk ACL",
            "image": acl_img,
            "text": "Athlete: ATH_042, Jersey #23, Age 24\nMinutes played: 28\nGrabbed: knee\nTask: Analyze movement and assess injury risk.",
            "expected": "Should identify ACL_tear risk from visual knee valgus and limited flexion"
        },
        {
            "name": "Movement Analysis - Safe Movement",
            "image": safe_img,
            "text": "Athlete: ATH_015, Jersey #7, Age 22\nMinutes played: 12\nGrabbed: none_visible\nTask: Analyze movement and assess injury risk.",
            "expected": "Should report LOW risk from proper joint alignment"
        },
        {
            "name": "Movement Analysis - Ankle Sprain Risk",
            "image": ankle_img,
            "text": "Athlete: ATH_089, Jersey #12, Age 26\nMinutes played: 35\nGrabbed: ankle\nTask: Analyze movement and assess injury risk.",
            "expected": "Should identify ankle_sprain risk from visual ankle inversion"
        },
        {
            "name": "Medical Image - ACL Tear Identification",
            "image": xray_acl,
            "text": "Patient: ATH_042, Age 24\nInjury occurred during: cutting movement\nGrabbed: knee\nTask: Analyze medical image and identify injury.",
            "expected": "Should identify ACL_tear from X-ray image"
        },
        {
            "name": "Medical Image - Ankle Sprain Identification",
            "image": xray_ankle,
            "text": "Patient: ATH_089, Age 26\nInjury occurred during: landing\nGrabbed: ankle\nTask: Analyze medical image and identify injury.",
            "expected": "Should identify ankle_sprain from X-ray image"
        }
    ]
    
    print("\n" + "="*80)
    print("DUAL-MODE SVLM VALIDATION TESTS")
    print("="*80)
    
    for i, test in enumerate(test_cases, 1):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": test["image"]},
                    {"type": "text", "text": test["text"]}
                ]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7)
        
        result = processor.batch_decode(outputs, skip_special_tokens=True)[0]
        
        print(f"\n{'='*80}")
        print(f"TEST {i}: {test['name']}")
        print(f"{'='*80}")
        print(f"Image: {test['image']}")
        print(f"Expected: {test['expected']}")
        print(f"\nModel Output:\n{result}")
    
    print("\n" + "="*80)
    print("✓ DUAL-MODE SVLM VALIDATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    test_model()
