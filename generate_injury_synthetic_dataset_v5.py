import json
import uuid
import random
from typing import List, Dict, Any

import pandas as pd

# ============================================================
# 1. PLAYER PROFILES
# ============================================================

def load_player_profiles(csv_path: str) -> List[Dict[str, Any]]:
    """
    Expected CSV columns (synthetic or controlled):
      - Player_Age
      - Player_Weight
      - Player_Height
      - Previous_Injuries
      - Training_Intensity
      - Recovery_Time
      - Likelihood_of_Injury        (contextual prior only)
      - Jersey_Number               (optional; synthesized if missing)

    All are contextual features, NOT automatic labels.
    """
    df = pd.read_csv(csv_path)
    profiles = []
    used_numbers = set()

    for i, row in df.iterrows():
        # Jersey number
        jersey = None
        if "Jersey_Number" in df.columns and not pd.isna(row["Jersey_Number"]):
            try:
                jersey = int(row["Jersey_Number"])
            except Exception:
                jersey = None

        if jersey is None:
            candidate = random.randint(0, 99)
            while candidate in used_numbers:
                candidate = random.randint(0, 99)
            jersey = candidate

        used_numbers.add(jersey)

        def safe_int(col, default=0):
            return int(row[col]) if col in df.columns and not pd.isna(row[col]) else default

        def safe_float(col, default=0.0):
            return float(row[col]) if col in df.columns and not pd.isna(row[col]) else default

        profiles.append({
            "player_id": f"ATH_{i+1:03d}",
            "jersey_number": int(jersey),
            "age": safe_int("Player_Age"),
            "weight": safe_float("Player_Weight"),
            "height": safe_float("Player_Height"),
            "previous_injuries": safe_int("Previous_Injuries"),
            "training_intensity": safe_float("Training_Intensity"),
            "recovery_time": safe_int("Recovery_Time"),
            "baseline_injury_likelihood": safe_int("Likelihood_of_Injury"),
        })

    return profiles


# ============================================================
# 2. GLOBAL CONFIG & MECHANISMS
# ============================================================

SPORTS = ["basketball", "soccer", "american_football"]

CV_CHALLENGES = [
    "none",
    "motion_blur",
    "partial_occlusion",
    "suboptimal_angle",
    "multiple_athletes",
]

SYSTEM_PROMPT = (
    "You are an expert sports medicine and biomechanics assistant. "
    "You receive structured outputs from a vision & tracking system plus athlete profiles.\n"
    "For EACH case you must:\n"
    "1) Identify the MOST LIKELY injury or small set of plausible injuries based ONLY on:\n"
    "   - observed mechanics, contact type, body region behavior, and any grabbed/pain location;\n"
    "   - athlete profile (age, size, history) as context;\n"
    "2) Explain the mechanism linking those observations to those injuries;\n"
    "3) State your confidence (high / moderate / low) and what limits it;\n"
    "4) Provide prevention and monitoring guidance aligned ONLY with those plausible injuries.\n"
    "\nHard constraints:\n"
    "- Only mention injuries that are plausibly supported by mechanics + localization (e.g., grab site), "
    "not random guesses.\n"
    "- Use 'grabs body part X' as evidence about localization, but if it conflicts with mechanics, "
    "acknowledge uncertainty and present a careful differential.\n"
    "- Do NOT assume higher risk solely from weight, height, or body type; use them only to scale loading and programming.\n"
    "- Do NOT talk about scoring, game outcome, fame, contracts, or off-field narrative.\n"
    "- If data is insufficient, occluded, or noisy, explicitly say so and keep conclusions conservative.\n"
    "- This is decision-support, not a diagnosis; suggest clinical evaluation when appropriate."
)

# Mechanisms:
# - Add typical_grab_sites: likely places athlete would grab if injured there.

MECHANISMS = [
    # ===== NON-CONTACT, HIGH RISK =====
    {
        "name": "cutting_non_contact_acl",
        "scenario_type": "in_game",
        "category": "in_game_analysis",
        "movement": "sudden_change_of_direction",
        "body_parts": ["knee"],
        "injuries": ["ACL_tear", "MCL_sprain", "meniscal_tear"],
        "events": ["hard_deceleration", "valgus_collapse", "stoppage_of_play"],
        "risk": "high",
        "fatigue": False,
        "contact": False,
        "typical_grab_sites": ["knee"],
        "pose_templates": [
            "plant leg shows marked knee valgus (knee collapsing inward) with limited hip and knee flexion",
            "trunk leans laterally over the planted knee while the foot is externally rotated at push-off",
            "upright torso and sudden inward drop of the knee during the cut under high load"
        ],
    },
    {
        "name": "ankle_inversion_landing",
        "scenario_type": "in_game",
        "category": "in_game_analysis",
        "movement": "landing_from_rebound",
        "body_parts": ["ankle"],
        "injuries": ["ankle_sprain"],
        "events": ["awkward_landing", "inversion", "stoppage_of_play"],
        "risk": "high",
        "fatigue": False,
        "contact": False,
        "typical_grab_sites": ["ankle", "foot"],
        "pose_templates": [
            "landing shows foot inverted with load on the lateral border and limited knee flexion",
            "narrow base and off-balance posture with ankle rolling outward on contact",
            "foot turns inward under body weight while center of mass continues downward"
        ],
    },

    # ===== NON-CONTACT, MODERATE =====
    {
        "name": "hamstring_max_sprint",
        "scenario_type": "training",
        "category": "form_analysis",
        "movement": "sprint",
        "body_parts": ["hamstring"],
        "injuries": ["hamstring_strain"],
        "events": ["max_velocity", "overstride"],
        "risk": "moderate",
        "fatigue": False,
        "contact": False,
        "typical_grab_sites": ["posterior_thigh"],
        "pose_templates": [
            "overstride with foot contact well ahead of center of mass and extended knee",
            "excessive anterior pelvic tilt with long hamstring length under load in late swing",
            "limited trunk stability with aggressive hip flexion and rapid swing phase"
        ],
    },

    # ===== FATIGUE-RELATED =====
    {
        "name": "fatigue_landing_breakdown",
        "scenario_type": "in_game",
        "category": "fatigue_detection",
        "movement": "landing_from_rebound",
        "body_parts": ["knee", "hip"],
        "injuries": ["ACL_tear", "patellar_tendinopathy"],
        "events": ["late_game", "reduced_knee_flexion", "stiff_landing"],
        "risk": "moderate",
        "fatigue": True,
        "contact": False,
        "typical_grab_sites": ["knee", "quad", "patellar_tendon"],
        "pose_templates": [
            "late-game landings show reduced knee and hip flexion with stiffer mechanics",
            "more upright torso and slower shock absorption than earlier in the game",
            "asymmetric loading where one leg repeatedly absorbs more impact"
        ],
    },
    {
        "name": "fatigue_cutting_breakdown",
        "scenario_type": "in_game",
        "category": "fatigue_detection",
        "movement": "sudden_change_of_direction",
        "body_parts": ["knee"],
        "injuries": ["ACL_tear", "MCL_sprain"],
        "events": ["late_game", "sloppy_footwork", "valgus_drift"],
        "risk": "moderate",
        "fatigue": True,
        "contact": False,
        "typical_grab_sites": ["knee"],
        "pose_templates": [
            "late-game cuts show increasing knee valgus drift and slower hip control",
            "foot placement becomes inconsistent with more inward knee collapse under load",
            "short deceleration steps with visible loss of frontal plane control"
        ],
    },

    # ===== CONTACT COLLISIONS =====
    {
        "name": "contact_knee_to_knee",
        "scenario_type": "in_game",
        "category": "contact_collision",
        "movement": "cut_or_drive",
        "body_parts": ["knee"],
        "injuries": ["contusion", "MCL_sprain"],
        "events": ["knee_to_knee_collision", "stoppage_of_play"],
        "risk": "moderate",
        "fatigue": False,
        "contact": True,
        "typical_grab_sites": ["knee"],
        "pose_templates": [
            "direct knee-to-knee impact while one leg is planted",
            "contact at the anterolateral knee with limited recoil",
            "planted stance leg absorbs a sudden lateral blow to the knee joint"
        ],
    },
    {
        "name": "contact_airborne_bodycheck",
        "scenario_type": "in_game",
        "category": "contact_collision",
        "movement": "airborne_rebound_or_layup",
        "body_parts": ["hip", "lower_back", "shoulder"],
        "injuries": ["hip_pointer", "lumbar_strain", "AC_joint_sprain"],
        "events": ["mid_air_collision", "uncontrolled_landing", "stoppage_of_play"],
        "risk": "high",
        "fatigue": False,
        "contact": True,
        "typical_grab_sites": ["hip", "low_back", "shoulder"],
        "pose_templates": [
            "mid-air body contact rotates the athlete, leading to a twisted single-leg landing",
            "center of mass is displaced, causing uncontrolled trunk bend on landing",
            "upper body absorbs contact while lower body lands in a compromised position"
        ],
    },
]


# ============================================================
# 3. HELPERS
# ============================================================

def synthetic_trajectory(n: int = 5):
    """Simple bounded random walk in normalized (0-1,0-1) space."""
    x, y = random.random(), random.random()
    traj = []
    for i in range(n):
        x = min(1, max(0, x + (random.random() - 0.5) * 0.12))
        y = min(1, max(0, y + (random.random() - 0.5) * 0.12))
        traj.append((round(i * 0.06, 2), round(x, 3), round(y, 3)))
    return traj


def pick_pose_description(mech: Dict[str, Any]) -> str:
    return random.choice(mech["pose_templates"])


def pick_grabbed_body_part(mech: Dict[str, Any]) -> Dict[str, Any]:
    """
    Synthetic 'player grabs body part' signal.

    Most of the time:
      - choose from mech['typical_grab_sites'] (consistent).
    Sometimes:
      - choose a neutral/mismatched site to train the model to handle ambiguity.
    """
    consistent = random.random() < 0.8  # 80% consistent, 20% ambiguous/no-clear
    if consistent and mech.get("typical_grab_sites"):
        site = random.choice(mech["typical_grab_sites"])
        return {
            "grabbed_body_part": site,
            "grabbed_body_part_desc": f"athlete immediately grabs the {site.replace('_', ' ')}"
        }

    # ambiguous / conflicting / not clearly seen
    options = ["none_visible", "unclear", "torso", "opposite_leg"]
    site = random.choice(options)
    if site in ["none_visible", "unclear"]:
        desc = "no clear self-grab is visible or the view is obstructed"
    else:
        desc = f"athlete briefly touches the {site.replace('_', ' ')}, but pattern is not definitive"
    return {
        "grabbed_body_part": site,
        "grabbed_body_part_desc": desc
    }


def build_assistant_response(mech: Dict[str, Any],
                             pose_desc: str,
                             profile: Dict[str, Any],
                             grabbed: Dict[str, Any]) -> str:
    """
    Target response template:
    - Aligns mechanism, grabbed area, and plausible injuries.
    - Enforces uncertainty handling & anti-bias.
    """
    risk = mech["risk"].upper()
    body_parts = ", ".join(mech["body_parts"])
    injuries = ", ".join(mech["injuries"])
    grabbed_site = grabbed["grabbed_body_part"]

    fatigue_flag = mech.get("fatigue", False)
    contact_flag = mech.get("contact", False)

    fatigue_line = ""
    if fatigue_flag:
        fatigue_line = (
            "\nContext: Patterns appear under fatigue/late-game conditions; this elevates concern "
            "only when faulty mechanics are clearly present."
        )

    contact_line = ""
    if contact_flag:
        contact_line = (
            "\nContext: Contact is involved; distinguish direct impact injuries "
            "from modifiable technique issues when interpreting risk."
        )

    grab_line = ""
    if grabbed_site not in ["none_visible", "unclear"]:
        grab_line = (
            f"\nObserved localization: Grabbing the {grabbed_site.replace('_', ' ')} "
            "supports focusing on injuries involving that region, so long as it matches the mechanics."
        )
    else:
        grab_line = (
            "\nObserved localization: No reliable grab/pain signal; avoid over-committing to one structure."
        )

    history_line = ""
    if profile["previous_injuries"] > 0:
        history_line = (
            f"\nHistory note: {profile['previous_injuries']} prior injuries warrant more cautious progressions "
            "and closer monitoring for recurrence with similar mechanisms."
        )

    fairness_line = (
        "\nFairness: Do NOT attribute risk solely to this athlete's weight, height, or build. "
        "Use those only to customize programming, not as deterministic predictors."
    )

    anthropometrics_line = (
        f"\nUse age {profile['age']}, height {profile['height']:.1f} cm, "
        f"weight {profile['weight']:.1f} kg, and training intensity {profile['training_intensity']:.2f} "
        "to scale load, recovery windows, and conditioning, not to assume any specific injury."
    )

    return (
        f"Likely injury focus (evidence-based): {injuries} involving {body_parts}.\n"
        f"Risk level: {risk}.\n"
        f"Mechanism reasoning: The pattern described ({pose_desc}) together with the detected events "
        "matches known mechanisms for these injuries. Explicitly connect joint angles, loading direction, "
        "timing, and whether the athlete's self-contact (grabbing) supports this.\n"
        "Use the grabbed region as one piece of evidence; if it conflicts with the mechanics, "
        "state that uncertainty and present a small differential instead of a single definitive answer.\n"
        "Guidance (must align with the plausible injuries only):\n"
        "  • Technique: cues that specifically reduce load on the identified tissues.\n"
        "  • Strength/neuromuscular: targeted interventions for the involved joints and planes.\n"
        "  • Workload & fatigue: adjust exposure when risky patterns emerge, especially late-game.\n"
        "  • Red flags: signs that should trigger in-person medical evaluation.\n"
        "If visual or tracking data is limited, occluded, or noisy, say confidence is LOW and avoid overclaiming."
        f"{fatigue_line}{contact_line}{grab_line}{history_line}{fairness_line}{anthropometrics_line}"
    )


# ============================================================
# 4. CORE EXAMPLE BUILDER
# ============================================================

def build_example(player_profiles: List[Dict[str, Any]]) -> Dict[str, Any]:
    mech = random.choice(MECHANISMS)
    profile = random.choice(player_profiles)
    sport = random.choice(SPORTS)

    traj = synthetic_trajectory()
    _, x_last, y_last = traj[-1]
    cv_challenge = random.choice(CV_CHALLENGES)
    pose_desc = pick_pose_description(mech)
    grabbed = pick_grabbed_body_part(mech)

    fatigue_flag = mech.get("fatigue", False)
    contact_flag = mech.get("contact", False)

    user_context = (
        f"Athlete profile:\n"
        f"- ID: {profile['player_id']}\n"
        f"- Jersey number: {profile['jersey_number']}\n"
        f"- Age: {profile['age']} years\n"
        f"- Height: {profile['height']:.1f} cm\n"
        f"- Weight: {profile['weight']:.1f} kg\n"
        f"- Previous injuries: {profile['previous_injuries']}\n"
        f"- Typical training intensity (0-1 or scale used): {profile['training_intensity']:.2f}\n"
        f"- Typical recovery time from past injuries (days): {profile['recovery_time']}\n\n"
        f"Structured movement input (from CV & tracking):\n"
        f"- Sport: {sport}\n"
        f"- Scenario: {mech['scenario_type']}\n"
        f"- Category: {mech['category']}\n"
        f"- Movement pattern: {mech['movement']}\n"
        f"- Court/field position at event (0-1,0-1): x={x_last:.2f}, y={y_last:.2f}\n"
        f"- Recent path (t,x,y): {traj}\n"
        f"- Detected events: {', '.join(mech['events'])}\n"
        f"- Pose/keypoint summary at event: {pose_desc}\n"
        f"- Observed grab / self-contact: {grabbed['grabbed_body_part_desc']}\n"
        f"- CV conditions: {cv_challenge}\n"
        f"- Fatigue context: {'late-game / cumulative load' if fatigue_flag else 'no clear fatigue markers'}\n"
        f"- Contact context: {'player or object contact involved' if contact_flag else 'no direct contact observed'}\n\n"
        "Task:\n"
        "1) Identify the most likely injury or small plausible set, using mechanics + grabbed region together.\n"
        "2) Explain the mechanism that links the observations to those injuries.\n"
        "3) State your confidence (high / moderate / low) and what limits it (e.g., poor angle, unclear grab).\n"
        "4) Provide prevention and monitoring guidance that matches ONLY those plausible injuries.\n"
        "If mechanics and grabbed region conflict, acknowledge ambiguity and keep recommendations conservative.\n"
        "Do NOT infer injuries or give prevention advice that contradicts the described evidence."
    )

    assistant_response = build_assistant_response(mech, pose_desc, profile, grabbed)

    return {
        "id": str(uuid.uuid4()),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_context},
            {"role": "assistant", "content": assistant_response},
        ],
        "metadata": {
            "scenario_type": mech["scenario_type"],
            "category": mech["category"],
            "sport": sport,
            "movement": mech["movement"],
            "mechanism": mech["name"],
            "risk_level": mech["risk"],
            "body_parts": mech["body_parts"],
            "potential_injuries": mech["injuries"],
            "player_id": profile["player_id"],
            "jersey_number": profile["jersey_number"],
            "player_age": profile["age"],
            "player_height_cm": profile["height"],
            "player_weight_kg": profile["weight"],
            "previous_injuries": profile["previous_injuries"],
            "training_intensity": profile["training_intensity"],
            "cv_challenge": cv_challenge,
            "is_fatigue_related": fatigue_flag,
            "is_contact_related": contact_flag,
            "grabbed_body_part": grabbed["grabbed_body_part"],
        },
    }


# ============================================================
# 5. BULK GENERATION ENTRYPOINT
# ============================================================

def generate_jsonl(
    csv_path: str,
    out_path: str,
    n: int = 1000,
    seed: int = 42,
):
    """
    Generate a synthetic JSONL dataset for fine-tuning Qwen3-1.7B on injury prevention.

    Each line is:
      {
        "id": ...,
        "messages": [...],   # system, user, assistant
        "metadata": {...}
      }

    Properties:
      - Injuries always come from mechanism-consistent sets.
      - 'Grabs body part' is encoded and used as localization evidence.
      - Prompts & targets explicitly train:
          * mechanism-based reasoning,
          * localization-based refinement,
          * uncertainty handling,
          * anti-bias (no lazy weight = injury).
    """
    random.seed(seed)
    profiles = load_player_profiles(csv_path)

    with open(out_path, "w", encoding="utf-8") as f:
        for _ in range(n):
            ex = build_example(profiles)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

# Example (uncomment and run in your environment):
# if __name__ == "__main__":
#     generate_jsonl("injury_data.csv", "injury_prevention_qwen3_v5_synthetic.jsonl", n=800)