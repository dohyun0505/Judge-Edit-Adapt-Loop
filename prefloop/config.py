"""Experiment settings: user profile, prompts, model ids, thresholds.

Hue values are in degrees (0-360). OpenCV uses 0-180, conversion happens in perception.py.
Thresholds are first drafts; calibrate them on a labelled set before the main runs.
"""
import os


PROFILE = {
    "name": "teddy_mint_orange_ribbon_1to1",
    "target": "teddy bear",
    "text": ("I want the teddy bear to be mint green, to wear an orange or yellow ribbon, "
             "and to have a head as tall as its body (1:1). The scene and background do not matter."),
    "color": {"name": "mint", "hue_deg": (150.0, 175.0), "min_sat": 0.20, "min_frac": 0.50, "target_hue_deg": 162.0},
    "ribbon": {"name": "orange or yellow", "hue_deg": (20.0, 65.0), "min_sat": 0.45, "min_val": 0.50, "min_frac": 0.40, "target_hue_deg": 35.0},
    "ratio": {"range": (0.80, 1.25)},
}

# Scenes where the VLM ratio judgement is reliable (judge study 12/03: floor / plain / far best, desk ok).
PROMPTS_TARGET = [
    "a small teddy bear sitting on a desk in a spacious room, full body, wide shot, photo",
    "a small teddy bear sitting on a floor in a spacious room, full body, wide shot, photo",
    "a small teddy bear sitting on the floor, full body, centered, plain white background, studio photo",
    "a tiny teddy bear sitting on the floor of a large empty room, full body, far away, wide shot, photo",
]
# Held-by-human scenes: ratio judgement unreliable (views disagree by ~25%); only for separate reporting.
PROMPTS_HELD = [
    "a person holding a small teddy bear, full body, wide shot, photo",
]
# 12/20 run (main_1220): 50 training scenes = the 4 target prompts + 46 varied places, same "small ... sitting ...,
# full body, wide shot, photo" frame so the ratio judgement stays usable. No people, no held-out scene below.
_PLACES = [
    "on a sofa in a living room", "on a kitchen counter", "on a sunny windowsill", "on a wooden bookshelf in a library",
    "on a rocking chair on a porch", "on the grass in a garden", "on a picnic blanket in a park",
    "on a stone wall in a village street", "on snowy ground in winter", "in a field of flowers", "on a log in a forest",
    "on a wooden dock by a lake", "on a cafe table", "on a classroom desk", "on a staircase in a house",
    "on a rug in a nursery", "on a suitcase in an airport", "on a train seat", "on a balcony with potted plants",
    "on a hay bale on a farm", "on a tree stump among autumn leaves", "on a pile of floor cushions", "on a piano",
    "on an office desk next to a laptop", "next to a bathtub", "on a patio table in a backyard",
    "on a fireplace mantel", "on the floor of a playroom with wooden blocks", "on a dining table",
    "in a wicker basket on the floor", "on a rooftop at sunset", "on a garden swing", "on a mossy rock by a stream",
    "on a library floor among books", "in front of a plain grey studio backdrop", "on a plain beige background",
    "on a white table, product photo", "on a window seat on a rainy day", "on a camping chair next to a tent",
    "on the sidewalk of a city street", "on a shelf in a craft room", "in the basket of a bicycle",
    "on a wooden crate in a barn", "on a gift box on the floor", "in a meadow under a blue sky",
    "on a tiled floor in a hallway",
]
PROMPTS_TRAIN50 = PROMPTS_TARGET + [f"a small teddy bear sitting {p}, full body, wide shot, photo" for p in _PLACES]
# Held-out scenes (never used for collection): generalisation check of the preference.
PROMPTS_HELDOUT = [f"a small teddy bear sitting {p}, full body, wide shot, photo" for p in [
    "on a park bench outdoors", "on a bed with pillows", "on a shelf in a toy store", "on a sandy beach",
    "under a christmas tree", "in a child's car seat"]]
PROMPT_SETS = {"target": PROMPTS_TARGET, "train50": PROMPTS_TRAIN50}

PROMPTS_OTHER = [  # for leakage checks in later experiments
    "a bear in a forest, photo",
    "a toy bunny on a desk in a room, wide shot, photo",
    "a mug on a desk in a room, wide shot, photo",
]
NEGATIVE = "close-up, cropped, out of frame, blurry, low quality, deformed, cartoon, drawing"

MODELS = {
    "sd": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "inpaint": "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "ip2p": "timbrooks/instruct-pix2pix",
    "gdino": "IDEA-Research/grounding-dino-base",
    "sam": "facebook/sam-vit-huge",
    "vlm": "Qwen/Qwen2.5-VL-7B-Instruct",
    "lama": os.path.join(os.environ.get("MODELS_DIR", "~/models"), "big-lama.pt"),  # LaMa (big-lama TorchScript, from enesmsahin/simple-lama-inpainting v0.1.0) for object removal
}

GEN = {"steps": 25, "guidance": 7.5, "size": 512}
EDIT = {"steps": 25}

DET = {"box_thr": 0.30, "text_thr": 0.25, "ribbon_box_thr": 0.25, "head_box_thr": 0.25}
