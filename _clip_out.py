import torch
from transformers import CLIPModel, CLIPProcessor
m=CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").eval()
p=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
inp=p(text=["a photo of a bird."], return_tensors="pt", padding=True)
with torch.inference_mode():
    out=m.get_text_features(**inp)
print(type(out))
print(out.keys() if hasattr(out,'keys') else 'no keys')
for k,v in (out.items() if hasattr(out,'items') else []):
    print(k, type(v), tuple(v.shape) if hasattr(v,'shape') else v)
