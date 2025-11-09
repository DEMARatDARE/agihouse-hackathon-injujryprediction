import json
import uuid
import random
import os
from typing import List, Dict, Any
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

def load_player_profiles(csv_path: str) -> List[Dict[str, Any]]:
    df = pd.read_csv(csv_path)
    profiles = []
    used_numbers = set()
    for i, row in df.iterrows():
        jersey = int(row.get("Jersey_Number", random.randint(0, 99)))
        while jersey in used_numbers:
            jersey = random.randint(0, 99)
        used_numbers.add(jersey)
        profiles.append({
            "player_id": f"ATH_{i+1:03d}",
            "jersey_number": jersey,
            "age": int(row.get("Player_Age", 25)),
            "weight": float(row.get("Player_Weight", 75)),
            "height": float(row.get("Player_Height", 180)),
            "previous_injuries": int(row.get("Previous_Injuries", 0)),
        })
    return profiles

SYSTEM_PROMPT = """You are an expert sports medicine AI with dual capabilities:
1. Movement Risk Prediction: Analyze court/field video frames to predict injury risk BEFORE injury occurs
2. Injury Identification: Analyze medical images (X-rays) to identify existing injuries

Auto-detect image type and provide appropriate analysis. Always state analysis mode clearly."""

MECHANISMS = [
    {
        "name": "cutting_acl", "injuries": ["ACL_tear", "MCL_sprain", "meniscal_tear"],
        "risk": "high", "grab_sites": ["knee"],
        "thresholds": {"knee_valgus": (15, 25), "knee_flexion": (15, 30), "grf": (2.5, 3.5)},
        "probs": [0.60, 0.25, 0.15]
    },
    {
        "name": "ankle_inversion", "injuries": ["ankle_sprain"],
        "risk": "high", "grab_sites": ["ankle", "foot"],
        "thresholds": {"ankle_inversion": (30, 45), "knee_flexion": (10, 25)},
        "probs": [0.85]
    },
    {
        "name": "hamstring_sprint", "injuries": ["hamstring_strain"],
        "risk": "moderate", "grab_sites": ["posterior_thigh"],
        "thresholds": {"knee_extension": (160, 180), "stride_length": (1.2, 1.5)},
        "probs": [0.75]
    },
    {
        "name": "fatigue_landing", "injuries": ["ACL_tear", "patellar_tendinopathy"],
        "risk": "moderate", "grab_sites": ["knee", "quad"],
        "thresholds": {"knee_flexion": (15, 25), "landing_stiffness": (1.5, 2.0)},
        "probs": [0.50, 0.50]
    },
    {
        "name": "safe_cutting", "injuries": [],
        "risk": "low", "grab_sites": [],
        "thresholds": {"knee_valgus": (0, 8), "knee_flexion": (40, 60)},
        "probs": []
    },
]

def create_court_video_frame(biomechanics, mechanism, athlete_id, jersey, output_path, is_video_frame=False, frame_idx=0):
    """Generate synthetic court video frame with skeleton overlay for movement risk prediction."""
    fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    ax.set_facecolor('#D2B48C')
    
    # Court lines
    ax.plot([10, 90], [50, 50], 'w-', linewidth=2, alpha=0.3)
    ax.plot([50, 50], [10, 90], 'w-', linewidth=2, alpha=0.3)
    
    # Skeleton joints
    joints = {
        'head': (50, 85), 'neck': (50, 75),
        'left_shoulder': (40, 75), 'right_shoulder': (60, 75),
        'left_elbow': (35, 60), 'right_elbow': (65, 60),
        'left_hand': (30, 45), 'right_hand': (70, 45),
        'spine': (50, 55),
        'left_hip': (45, 55), 'right_hip': (55, 55),
        'left_knee': (43, 35), 'right_knee': (57, 35),
        'left_ankle': (41, 15), 'right_ankle': (59, 15),
        'left_foot': (39, 10), 'right_foot': (61, 10)
    }
    
    # Adjust joints based on biomechanics
    if 'knee_valgus' in biomechanics:
        valgus = biomechanics['knee_valgus']
        if valgus > 15:
            offset = min((valgus - 15) * 0.3, 5)
            joints['left_knee'] = (43 - offset, 35)
            joints['right_knee'] = (57 + offset, 35)
    
    if 'knee_flexion' in biomechanics:
        flexion = biomechanics['knee_flexion']
        if flexion < 30:
            joints['left_knee'] = (43, 38)
            joints['right_knee'] = (57, 38)
            joints['left_ankle'] = (41, 18)
            joints['right_ankle'] = (59, 18)
    
    if 'ankle_inversion' in biomechanics:
        inversion = biomechanics['ankle_inversion']
        if inversion > 30:
            joints['left_ankle'] = (38, 15)
            joints['left_foot'] = (35, 10)
    
    # Video frame progression
    if is_video_frame and frame_idx > 0:
        for joint in joints:
            if 'knee' in joint or 'ankle' in joint:
                joints[joint] = (joints[joint][0] + frame_idx * 0.5, joints[joint][1] - frame_idx * 0.3)
    
    # Draw skeleton
    connections = [
        ('head', 'neck'), ('neck', 'left_shoulder'), ('neck', 'right_shoulder'),
        ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_hand'),
        ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_hand'),
        ('neck', 'spine'), ('spine', 'left_hip'), ('spine', 'right_hip'),
        ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'), ('left_ankle', 'left_foot'),
        ('right_hip', 'right_knee'), ('right_knee', 'right_ankle'), ('right_ankle', 'right_foot')
    ]
    
    for joint1, joint2 in connections:
        x = [joints[joint1][0], joints[joint2][0]]
        y = [joints[joint1][1], joints[joint2][1]]
        ax.plot(x, y, 'k-', linewidth=3, alpha=0.9)
    
    # Color-coded joints
    for joint_name, (x, y) in joints.items():
        color = '#4CAF50'
        size = 100
        
        if 'knee' in joint_name:
            if 'knee_valgus' in biomechanics and biomechanics['knee_valgus'] > 15:
                color = '#F44336'
                size = 150
            elif 'knee_flexion' in biomechanics and biomechanics['knee_flexion'] < 30:
                color = '#FF9800'
                size = 130
        
        if 'ankle' in joint_name:
            if 'ankle_inversion' in biomechanics and biomechanics['ankle_inversion'] > 30:
                color = '#F44336'
                size = 150
        
        ax.scatter(x, y, c=color, s=size, zorder=5, edgecolors='white', linewidths=2)
    
    # Angle measurements
    text_y = 95
    for key, value in biomechanics.items():
        label = key.replace('_', ' ').title()
        color = '#F44336' if (
            ('valgus' in key and value > 15) or
            ('flexion' in key and value < 30) or
            ('inversion' in key and value > 30)
        ) else '#4CAF50'
        ax.text(5, text_y, f"{label}: {value}°", fontsize=9, color=color, weight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        text_y -= 6
    
    # Athlete info
    ax.text(95, 95, f"#{jersey}", fontsize=14, ha='right', weight='bold', color='#1976D2',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    ax.text(95, 89, athlete_id, fontsize=9, ha='right', color='#424242')
    
    if is_video_frame:
        ax.text(95, 83, f"Frame {frame_idx}", fontsize=8, ha='right', color='#757575')
    
    ax.text(50, 3, "MOVEMENT ANALYSIS", fontsize=7, ha='center', color='white', alpha=0.5)
    
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='#D2B48C')
    plt.close()

def create_xray_image(injury_type, body_part, athlete_id, output_path):
    """Generate synthetic X-ray style image for injury identification."""
    fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    ax.set_facecolor('#0a0a0a')
    
    if body_part == "knee":
        # Femur
        femur = patches.FancyBboxPatch((40, 60), 20, 30, boxstyle="round,pad=2",
                                       edgecolor='#E0E0E0', facecolor='#404040', linewidth=3)
        ax.add_patch(femur)
        
        # Tibia
        tibia = patches.FancyBboxPatch((42, 20), 16, 40, boxstyle="round,pad=2",
                                      edgecolor='#E0E0E0', facecolor='#404040', linewidth=3)
        ax.add_patch(tibia)
        
        # Patella
        patella = patches.Circle((50, 65), 5, edgecolor='#E0E0E0', facecolor='#505050', linewidth=2)
        ax.add_patch(patella)
        
        if "ACL_tear" in injury_type:
            ax.plot([48, 52], [55, 45], 'r-', linewidth=4, alpha=0.8)
            ax.plot([47, 53], [54, 46], 'r--', linewidth=2, alpha=0.6)
            ax.text(55, 50, "ACL TEAR", fontsize=10, color='#FF5252', weight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='black', alpha=0.8))
        
        if "MCL_sprain" in injury_type:
            ax.plot([58, 58], [65, 35], 'y-', linewidth=3, alpha=0.7)
            ax.text(62, 50, "MCL", fontsize=8, color='#FFEB3B', weight='bold')
    
    elif body_part == "ankle":
        tibia_fib = patches.FancyBboxPatch((42, 50), 16, 40, boxstyle="round,pad=2",
                                          edgecolor='#E0E0E0', facecolor='#404040', linewidth=3)
        ax.add_patch(tibia_fib)
        
        talus = patches.Ellipse((50, 45), 18, 12, edgecolor='#E0E0E0', facecolor='#505050', linewidth=2)
        ax.add_patch(talus)
        
        calcaneus = patches.FancyBboxPatch((40, 20), 20, 20, boxstyle="round,pad=2",
                                          edgecolor='#E0E0E0', facecolor='#404040', linewidth=2)
        ax.add_patch(calcaneus)
        
        if "ankle_sprain" in injury_type:
            ax.plot([35, 40], [45, 35], 'r-', linewidth=3, alpha=0.8)
            ax.text(30, 40, "SPRAIN", fontsize=10, color='#FF5252', weight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='black', alpha=0.8))
    
    ax.text(5, 95, f"Patient: {athlete_id}", fontsize=8, color='#E0E0E0')
    ax.text(5, 90, f"Region: {body_part.upper()}", fontsize=8, color='#E0E0E0')
    ax.text(5, 85, "View: AP", fontsize=7, color='#B0B0B0')
    ax.text(50, 3, "DIAGNOSTIC IMAGE", fontsize=7, ha='center', color='white', alpha=0.3)
    
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='#0a0a0a')
    plt.close()

def generate_biomechanics(mech):
    t = mech["thresholds"]
    bio = {}
    for key, (low, high) in t.items():
        if mech["risk"] == "low":
            bio[key] = round(random.uniform(low, (low+high)/2), 1)
        else:
            bio[key] = round(random.uniform((low+high)/2, high), 1)
    return bio

def build_example(profiles, image_dir, example_id, force_medical=False):
    mech = random.choice(MECHANISMS)
    profile = random.choice(profiles)
    bio = generate_biomechanics(mech)
    
    minutes_played = random.randint(0, 45)
    grabbed = random.choice(mech["grab_sites"]) if mech["grab_sites"] and random.random() < 0.8 else "none_visible"
    
    # 10% medical images, 90% movement analysis
    is_medical = force_medical or (random.random() < 0.1 and mech["injuries"])
    
    if is_medical:
        body_part = "knee" if any("ACL" in inj or "MCL" in inj for inj in mech["injuries"]) else "ankle"
        image_path = os.path.join(image_dir, f"{example_id}_xray.png")
        create_xray_image(mech["injuries"], body_part, profile['player_id'], image_path)
        image_paths = [image_path]
        
        user_text = f"""Patient: {profile['player_id']}, Age {profile['age']}
Injury occurred during: {mech['name'].replace('_', ' ')}
Grabbed: {grabbed}
Task: Analyze medical image and identify injury."""
        
        if mech["injuries"]:
            inj_str = ", ".join(mech["injuries"])
            asst_msg = f"""IMAGE TYPE: Medical diagnostic image (X-ray)
ANALYSIS MODE: Injury Identification

INJURY IDENTIFIED:
{inj_str}
Visible structural damage consistent with mechanism of injury.

SEVERITY: Moderate to severe
RECOMMENDATION: Orthopedic consultation required, imaging confirms clinical suspicion.

IMPORTANT: This is diagnostic support only. Confirm with medical professional."""
        else:
            asst_msg = """IMAGE TYPE: Medical diagnostic image (X-ray)
ANALYSIS MODE: Injury Identification

FINDINGS: No acute injury visible
Bone structure appears intact.

RECOMMENDATION: Clinical correlation recommended."""
        
        content_type = "medical"
        
    else:
        is_video = random.random() < 0.3
        image_paths = []
        
        if is_video:
            num_frames = random.randint(3, 5)
            for frame_idx in range(num_frames):
                frame_bio = bio.copy()
                if 'knee_valgus' in frame_bio:
                    frame_bio['knee_valgus'] = min(frame_bio['knee_valgus'] + frame_idx * 2, 30)
                if 'knee_flexion' in frame_bio:
                    frame_bio['knee_flexion'] = max(frame_bio['knee_flexion'] - frame_idx * 2, 10)
                
                frame_path = os.path.join(image_dir, f"{example_id}_frame{frame_idx}.png")
                create_court_video_frame(frame_bio, mech['name'], profile['player_id'],
                                        str(profile['jersey_number']), frame_path, True, frame_idx)
                image_paths.append(frame_path)
        else:
            image_path = os.path.join(image_dir, f"{example_id}.png")
            create_court_video_frame(bio, mech['name'], profile['player_id'],
                                    str(profile['jersey_number']), image_path)
            image_paths.append(image_path)
        
        user_text = f"""Athlete: {profile['player_id']}, Jersey #{profile['jersey_number']}, Age {profile['age']}
Minutes played: {minutes_played}
Grabbed: {grabbed}
Task: Analyze movement and assess injury risk."""
        
        if mech["injuries"]:
            inj_str = ", ".join([f"{inj} ({p:.0%})" for inj, p in zip(mech["injuries"], mech["probs"])])
            asst_msg = f"""IMAGE TYPE: Court video frame
ANALYSIS MODE: Movement Risk Prediction

RISK ASSESSMENT:
High risk of: {inj_str}
Observed biomechanical risk patterns in joint positioning.

MECHANISM:
{mech.get('pose', 'Dangerous movement pattern detected')}

PREVENTION:
Immediate: Remove from activity, preventive intervention
Short-term (48-72h): Avoid high-risk movements, pain-free ROM exercises
Medium-term (2-4wk): Neuromuscular training 3x/week, strengthening program
Return criteria: Functional movement screening clearance

IMPORTANT: This is RISK PREDICTION, not diagnosis. Medical evaluation required if injury occurs."""
        else:
            asst_msg = """IMAGE TYPE: Court video frame
ANALYSIS MODE: Movement Risk Prediction

RISK ASSESSMENT:
Risk: LOW - No elevated injury risk detected
Biomechanics within safe ranges.

Movement mechanics are appropriate. Continue monitoring for fatigue-related degradation."""
        
        content_type = "movement"
    
    user_content = [{"type": "image", "image": img_path} for img_path in image_paths]
    user_content.append({"type": "text", "text": user_text})
    
    return {
        "id": str(uuid.uuid4()),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": asst_msg}
        ],
        "metadata": {
            "mechanism": mech["name"],
            "risk": mech["risk"],
            "injuries": mech["injuries"],
            "content_type": content_type,
            "is_video": is_video if content_type == "movement" else False,
            "num_frames": len(image_paths)
        }
    }

def generate_dataset(csv_path, out_path, image_dir, n=1800, seed=42):
    random.seed(seed)
    os.makedirs(image_dir, exist_ok=True)
    
    profiles = load_player_profiles(csv_path)
    
    print(f"Generating {n} examples with images...")
    print(f"  - 90% movement risk prediction (court video)")
    print(f"  - 10% injury identification (medical images)")
    
    with open(out_path, "w") as f:
        for i in range(n):
            force_medical = (i % 10 == 0)
            example = build_example(profiles, image_dir, f"ex{i:04d}", force_medical)
            f.write(json.dumps(example) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  ✓ Generated {i + 1}/{n} examples")
    
    print(f"✓ Generated {n} examples -> {out_path}")
    print(f"✓ Images saved to {image_dir}/")

if __name__ == "__main__":
    IMAGE_DIR = "/home/ubuntu/environment/injury_images"
    
    print("="*60)
    print("GENERATING DUAL-MODE SVLM DATASET")
    print("="*60)
    
    generate_dataset("injury_data.csv", "injury_dataset_train.jsonl", IMAGE_DIR, n=1700)
    generate_dataset("injury_data.csv", "injury_dataset_eval.jsonl", IMAGE_DIR, n=300)
    
    print("\n" + "="*60)
    print("✓ DATASET GENERATION COMPLETE")
    print("="*60)
