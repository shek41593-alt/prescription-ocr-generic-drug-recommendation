import os

base_dir = r"E:\Trocr\phase43b_five_model_pipeline"
dirs = [
    "models",
    "inference",
    "fusion",
    "preprocessing",
    "handwriting",
    "schemas",
    "validation",
    "tests",
    "configs",
    "reports",
    "examples"
]

for d in dirs:
    os.makedirs(os.path.join(base_dir, d), exist_ok=True)

print("Phase43B directory structure created successfully.")
