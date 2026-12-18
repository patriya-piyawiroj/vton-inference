import runpod
from worker import edit, load, name

pipeline = None

def handler(job):
    return edit(pipeline, job["input"])

if __name__ == "__main__":
    print("Loading", name, flush=True)
    pipeline = load()
    runpod.serverless.start({"handler": handler})
