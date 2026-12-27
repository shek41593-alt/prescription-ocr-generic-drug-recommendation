import os
import glob
with open("find102.txt", "w", encoding="utf-8") as f:
    for root, dirs, files in os.walk("e:/Trocr"):
        if 100 <= len(files) <= 104:
            f.write(f"{root}: {len(files)}\n")
        
        # also let's just search for any directory having "102"
        if "102" in root:
            f.write(f"Has 102: {root}\n")
