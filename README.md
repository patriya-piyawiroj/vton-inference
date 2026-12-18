# VTON on RunPod
On your Mac, install Pillow in a Python virtual environment. Use a consenting person's JPEG and a front-facing shirt photo. Photos go to RunPod. Only use personal images with a trusted deployment. Keep credentials and test photos outside Git. The client prompts for a RunPod key.

## Existing Hub endpoint
Deploy https://console.runpod.io/hub/listing/wlsdml1114/qwen_image_edit as a queue endpoint. Choose only 4090 PRO, active workers 0, maximum 1. With that endpoint ID run

    python3 tryon.py ENDPOINT_ID person.jpg shirt.jpg --model hub

The community workflow uses FP8 mixed weights and four-step Lightning. The Hub worker does not provide our custom VRAM reporting.

## Custom queue endpoints
Push only the supplied files to GitHub. Create a RunPod Serverless endpoint from GitHub, root Dockerfile and context. Choose 4090 PRO, active 0, maximum 1, idle 30 seconds, 100 GB container disk, 1200 seconds execution timeout. Allow for downloads at worker startup. Set MODEL on the endpoint to one of the following. Use one endpoint per profile or edit MODEL and redeploy. Keep Cached Models unset for this first test. Downloads use Hugging Face defaults, not RunPod's cached-model path. To reuse downloads across workers with a mounted volume set HF_HOME=/runpod-volume/hf and FASHN_WEIGHTS=/runpod-volume/fashn. Persistent storage costs extra.

    python3 tryon.py ENDPOINT_ID person.jpg shirt.jpg --model qwen2511-q4
    python3 tryon.py ENDPOINT_ID person.jpg shirt.jpg --model qwen2509-q4
    python3 tryon.py ENDPOINT_ID person.jpg shirt.jpg --model fashn15 --photo-type flat-lay

The client flag checks the chosen endpoint, it does not reload a model. Qwen accepts --prompt "..." and --seed 42. Both Qwen profiles use prequantized Q4_K_M diffusion transformer weights, BF16 compute, CPU offloading, tiled VAE, 40 steps and a 768-pixel output long edge for normal aspect ratios. Host RAM and download time matter. FASHN uses its own weights and tops category, no prompt. Use --photo-type model for a garment worn by a model. For another architecture implement its loader and inference call in worker.py and add the CLI choice. Compare the same inputs, inspect prints, identity and pose. Timings exclude initial loading in the custom worker. No live deployment or GPU validation yet.


python3 tryon.py ybxbvth2ut6j2z \
  person.png \
  shirt.png \
  --model hub \
  --prompt "Make the person in image 1 wear the exact shirt from image 2. Preserve their face, body proportions, pose, hairstyle and background. Reproduce the exact garment color, texture, design and fit."
