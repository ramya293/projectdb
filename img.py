from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

image = Image.open("demo.jpg").convert('RGB')

inputs = processor(image, return_tensors="pt")
out = model.generate(**inputs)
 
caption = processor.decode(out[0], skip_special_tokens=True)2

print("Generate caption:", caption)