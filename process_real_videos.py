import cv2
import os
import json
from pathlib import Path

def extract_frames_from_video(video_path, output_dir, fps=2, max_frames=50):
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / fps))
    frames_extracted = []
    frame_count = 0
    saved_count = 0
    video_name = Path(video_path).stem
    
    while cap.isOpened() and saved_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_resized = cv2.resize(frame, (512, 512))
            frame_filename = f"{video_name}_frame{saved_count:03d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame_resized)
            frames_extracted.append(frame_path)
            saved_count += 1
        frame_count += 1
    cap.release()
    return frames_extracted

def process_all_videos(video_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    video_files = sorted(Path(video_dir).glob("*.mp4"))
    print(f"Found {len(video_files)} videos")
    all_frames = {}
    for video_file in video_files:
        print(f"Processing: {video_file.name}")
        frames = extract_frames_from_video(str(video_file), output_dir, fps=2, max_frames=50)
        all_frames[video_file.name] = frames
        print(f"  ✓ {len(frames)} frames")
    print(f"✓ Total: {sum(len(f) for f in all_frames.values())} frames")
    return all_frames

def create_training_examples(frames_dict, train_output, eval_output):
    SYSTEM_PROMPT = "You are an expert sports medicine AI analyzing real game footage for injury risk prediction."
    all_examples = []
    for video_name, frame_paths in frames_dict.items():
        quarter = video_name.split('-')[-3] if 'q' in video_name else 'q1'
        for i in range(0, len(frame_paths), 5):
            sequence = frame_paths[i:i+5]
            if len(sequence) < 3:
                continue
            user_content = [{"type": "image", "image": fp} for fp in sequence]
            user_content.append({"type": "text", "text": f"Real game: Celtics vs Knicks {quarter.upper()}\nTask: Analyze movements and assess injury risk."})
            all_examples.append({
                "id": f"{video_name.replace('.mp4', '')}_seq{i}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": "IMAGE TYPE: Real game video\nANALYSIS MODE: Movement Risk Prediction\n\nAnalyzing player movements from game footage.\nMonitoring for high-risk movement patterns."}
                ],
                "metadata": {"source": "real_video", "game": "celtics_knicks", "quarter": quarter, "num_frames": len(sequence)}
            })
    
    import random
    random.shuffle(all_examples)
    split_idx = int(len(all_examples) * 0.85)
    train_examples = all_examples[:split_idx]
    eval_examples = all_examples[split_idx:]
    
    with open(train_output, 'w') as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + '\n')
    with open(eval_output, 'w') as f:
        for ex in eval_examples:
            f.write(json.dumps(ex) + '\n')
    
    print(f"✓ Train: {len(train_examples)} examples")
    print(f"✓ Eval: {len(eval_examples)} examples")

if __name__ == "__main__":
    VIDEO_DIR = "/home/ubuntu/environment/boston-celtics-new-york-knicks-game-1"
    OUTPUT_DIR = "/home/ubuntu/environment/real_game_frames"
    frames_dict = process_all_videos(VIDEO_DIR, OUTPUT_DIR)
    create_training_examples(frames_dict, "injury_dataset_train.jsonl", "injury_dataset_eval.jsonl")
