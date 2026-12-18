import os, subprocess, sys, time
import torch
from images import decode,encode

name=os.getenv("MODEL","qwen2511-q4")
profiles={
 "qwen2511-q4":("2511","unsloth/Qwen-Image-Edit-2511-GGUF","qwen-image-edit-2511-Q4_K_M.gguf"),
 "qwen2509-q4":("2509","QuantStack/Qwen-Image-Edit-2509-GGUF","Qwen-Image-Edit-2509-Q4_K_M.gguf")
}

def load():
    if name=="fashn15":
        from fashn_vton import TryOnPipeline
        weights=os.getenv("FASHN_WEIGHTS","/app/weights")
        subprocess.run([sys.executable,"scripts/download_weights.py","--weights-dir",weights],
                       cwd="/opt/fashn",check=True)
        return TryOnPipeline(weights_dir=weights)
    if name not in profiles:
        raise ValueError("Unknown MODEL "+name)
    from diffusers import QwenImageEditPlusPipeline,QwenImageTransformer2DModel,GGUFQuantizationConfig
    from huggingface_hub import hf_hub_download
    version,repo,file=profiles[name]
    base="Qwen/Qwen-Image-Edit-"+version
    dtype=torch.bfloat16
    transformer=QwenImageTransformer2DModel.from_single_file(
        hf_hub_download(repo,file),config=base,subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),torch_dtype=dtype)
    pipe=QwenImageEditPlusPipeline.from_pretrained(base,transformer=transformer,torch_dtype=dtype)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    return pipe

@torch.inference_mode()
def edit(pipe,data):
    if data.get("model",name)!=name:
        raise ValueError("Wrong endpoint for requested model")
    person,shirt=decode(data["person"]),decode(data["shirt"])
    seed=int(data.get("seed",42))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    if name=="fashn15":
        output=pipe(person_image=person,garment_image=shirt,category="tops",
            garment_photo_type=data.get("photo_type","flat-lay"),seed=seed).images[0]
    else:
        w,h=person.size
        scale=768/max(w,h)
        width,height=[max(64,round(x*scale/16)*16) for x in (w,h)]
        output=pipe(image=[person,shirt],prompt=data["prompt"],negative_prompt=" ",
            width=width,height=height,generator=torch.Generator(device="cpu").manual_seed(seed),
            true_cfg_scale=4.0,guidance_scale=1.0,num_inference_steps=40).images[0]
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    return dict(jpeg=encode(output),gpu=torch.cuda.get_device_name(0),model=name,seed=seed,
        inference_seconds=round(elapsed,2),peak_torch_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))

if __name__=="__main__":
    import runpod
    print("Loading",name,torch.cuda.get_device_name(0))
    pipeline=load()
    runpod.serverless.start({"handler":lambda job: edit(pipeline,job["input"])})
