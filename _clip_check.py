import time, json, os
import torch
from transformers import CLIPModel, CLIPProcessor
t0=time.time()
name="openai/clip-vit-base-patch32"
model=CLIPModel.from_pretrained(name)
proc=CLIPProcessor.from_pretrained(name)
model.eval()
print("LOAD_OK", round(time.time()-t0,1), "s")
print("model_type", model.config.model_type)
print("vision_hidden", model.config.vision_config.hidden_size, "patch", model.config.vision_config.patch_size, "image_size", model.config.vision_config.image_size)
print("text_hidden", model.config.text_config.hidden_size, "proj", model.config.projection_dim)
print("processor", type(proc).__name__)
print("image_mean", proc.image_processor.image_mean, "image_std", proc.image_processor.image_std, "size", proc.image_processor.size, "crop", proc.image_processor.crop_size)
print("logit_scale", float(model.logit_scale.exp()))
print("torch", torch.__version__)
import transformers; print("transformers", transformers.__version__)
from huggingface_hub import model_info
info=model_info(name)
print("revision", info.sha)
print("siblings", [s.rfilename for s in info.siblings if s.rfilename.endswith(('.bin','.safetensors','.json'))][:20])
