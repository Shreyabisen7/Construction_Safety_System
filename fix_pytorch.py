import os

# The file causing the error
file_to_fix = os.path.join("yolov9", "models", "experimental.py")

# Check if file exists
if not os.path.exists(file_to_fix):
    print(f"❌ Error: Could not find {file_to_fix}")
    print("Make sure you are running this from the 'Construction_Safety_System' folder.")
    exit()

# Read the file
with open(file_to_fix, "r") as f:
    content = f.read()

# The specific line causing the error
old_code = "ckpt = torch.load(attempt_download(w), map_location=device)"
new_code = "ckpt = torch.load(attempt_download(w), map_location=device, weights_only=False)"

# Sometimes the code looks slightly different depending on the update, let's try a broader replacement
if old_code in content:
    content = content.replace(old_code, new_code)
    print("✅ Fixed Type 1 in experimental.py")
else:
    # Try the exact line from your error log
    old_code_2 = "ckpt = torch.load(attempt_download(w), map_location='cpu')"
    new_code_2 = "ckpt = torch.load(attempt_download(w), map_location='cpu', weights_only=False)"
    
    if old_code_2 in content:
        content = content.replace(old_code_2, new_code_2)
        print("✅ Fixed Type 2 in experimental.py")
    else:
        # Fallback: Just replace any torch.load in that file
        print("⚠️ Exact match not found, trying generic fix...")
        content = content.replace(
            "torch.load(attempt_download(w), map_location=device)", 
            "torch.load(attempt_download(w), map_location=device, weights_only=False)"
        )
        content = content.replace(
            "torch.load(attempt_download(w), map_location='cpu')", 
            "torch.load(attempt_download(w), map_location='cpu', weights_only=False)"
        )

# Write the fix back
with open(file_to_fix, "w") as f:
    f.write(content)

print("🎉 File patched! Try running main.py again.")