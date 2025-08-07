import torch
import clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

image = preprocess(Image.open("demo.jpg")).unsqueeze(0).to(device)
texts = clip.tokenize(["a cat", "a dog", "a person", "a car"]).to(device)

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(texts)

similarity = (image_features @ text_features.T).softmax(dim=-1)
print("Matching probabilities:", similarity)

max_prob, idx = similarity.max(dim=1)
labels = ["a cat", "a dog", "a person", "a car"]
print(f"Highest probability: {max_prob.item():.4f} for label: '{labels[idx.item()]}'")
