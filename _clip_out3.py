import torch
from PIL import Image
import numpy as np
from transformers import CLIPModel, CLIPProcessor
m=CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").eval()
p=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
inp=p(text=["a photo of a bird."], return_tensors="pt", padding=True)
with torch.inference_mode():
    out=m.get_text_features(**inp)
    txt=m.text_model(input_ids=inp['input_ids'], attention_mask=inp['attention_mask'])
    manual=m.text_projection(txt.pooler_output)
print("text pooler vs manual max diff", (out.pooler_output-manual).abs().max().item())
img=Image.fromarray(np.random.randint(0,255,(256,256,3),dtype=np.uint8))
ii=p(images=[img], return_tensors="pt")
with torch.inference_mode():
    iout=m.get_image_features(**ii)
print("image out", type(iout))
if hasattr(iout,'keys'):
    print({k:tuple(v.shape) for k,v in iout.items()})
    with torch.inference_mode():
        vis=m.vision_model(pixel_values=ii['pixel_values'])
        man=m.visual_projection(vis.pooler_output)
    print("img pooler vs manual", (iout.pooler_output-man).abs().max().item())
else:
    print(tuple(iout.shape))
print("text_projection", m.text_projection)
print("visual_projection", m.visual_projection)
