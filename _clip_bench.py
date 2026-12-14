import time, torch, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
name="openai/clip-vit-base-patch32"
t0=time.time()
model=CLIPModel.from_pretrained(name).eval()
proc=CLIPProcessor.from_pretrained(name)
print("load", round(time.time()-t0,1))
x=torch.load(r"C:\Users\21624\Downloads\projetmultimodal\archive (2)\imgs_test_256x256.pth", map_location="cpu", weights_only=True)
print("tensor", x.shape, x.dtype)
imgs=[Image.fromarray(x[i].permute(1,2,0).numpy()) for i in range(64)]
for bs in (16,32):
    t0=time.time()
    with torch.inference_mode():
        for s in range(0,64,bs):
            inp=proc(images=imgs[s:s+bs], return_tensors="pt")
            out=model.get_image_features(**inp)
    dt=time.time()-t0
    print("bs",bs,"time",round(dt,2),"s for 64 =>",round(dt/64,3),"s/img => 2933 imgs:",round(dt/64*2933/60,1),"min")
