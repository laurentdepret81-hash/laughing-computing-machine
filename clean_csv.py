import os

file_path = "training_stats.csv"

if os.path.exists(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()
    
    clean_lines = []
    for line in lines:
        # Keep header
        if line.startswith("Timestamp"):
            clean_lines.append(line)
        # Keep valid data lines (starting with year 20xx)
        elif line.startswith("20"):
            clean_lines.append(line)
        else:
            print(f"Removing corrupted line: {line.strip()[:50]}...")
            
    with open(file_path, "w") as f:
        f.writelines(clean_lines)
    
    print(f"Cleaned {file_path}. Kept {len(clean_lines)} lines.")
else:
    print("File not found.")
