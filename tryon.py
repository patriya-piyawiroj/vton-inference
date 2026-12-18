import argparse, base64, os, time, json, getpass, urllib.request, re
from io import BytesIO
from pathlib import Path
from PIL import Image
from images import read, encode
parser=argparse.ArgumentParser()
parser.add_argument("endpoint")
parser.add_argument("person")
parser.add_argument("shirt")
parser.add_argument("--prompt",default="Edit image 1. Replace only the person's top with the shirt shown in image 2. Match its color, print, neckline, sleeves and fabric. Drape it naturally on the same body. Preserve the face, hair, hands, pose, body proportions, pants, background, lighting and framing of image 1. Return one photograph of that person.")
parser.add_argument("--seed",type=int,default=42)
parser.add_argument("--model",choices=["hub","qwen2511-q4","qwen2509-q4","fashn15"],default="hub")
parser.add_argument("--photo-type",choices=["flat-lay","model"],default="flat-lay")
args=parser.parse_args()
if not re.fullmatch("[a-zA-Z0-9_-]+",args.endpoint):
    parser.error("Use the endpoint ID only")
data=dict(person=encode(read(args.person)),shirt=encode(read(args.shirt)),prompt=args.prompt,seed=args.seed)
if args.model=="hub":
    data=dict(image_base64=data["person"],image_base64_2=data["shirt"],prompt=args.prompt,seed=args.seed)
else:
    data.update(model=args.model,photo_type=args.photo_type)
    if args.model=="fashn15":
        print("FASHN uses category tops and ignores text prompts.")
        data.pop("prompt")
key=os.getenv("RUNPOD_API_KEY") or getpass.getpass("RunPod API key (hidden): ")
def call(route,payload=None):
    req=urllib.request.Request("https://api.runpod.ai/v2/"+args.endpoint+"/"+route,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response:
        return json.load(response)
def seconds(value):
    return f"{value:.1f}s"
started=time.monotonic()
r=call("run",{"input":data})
job=r["id"]
print("Job",job,flush=True)
deadline=started+1800
status=r["status"]
status_started=time.monotonic()
spent={}
while status in ("IN_QUEUE","IN_PROGRESS"):
    now=time.monotonic()
    if now>deadline:
        raise SystemExit("Polling timeout. Check or cancel the job in RunPod.")
    print(status,"step",seconds(now-status_started),"total",seconds(now-started),flush=True)
    time.sleep(5)
    r=call("status/"+job)
    now=time.monotonic()
    if r["status"]!=status:
        spent[status]=spent.get(status,0.0)+(now-status_started)
        status=r["status"]
        status_started=now
request_s=time.monotonic()-started
if r["status"]!="COMPLETED":
    raise SystemExit(str(r.get("error",r["status"])))
out=r["output"]
field="image" if args.model=="hub" else "jpeg"
if field not in out:
    raise SystemExit(str(out.get("error","Missing image")))
raw=base64.b64decode(out.pop(field).split(",")[-1])
path=Path(__file__).resolve().parent/("tryon-"+args.model+"-"+job+".png")
with Image.open(BytesIO(raw)) as im:
    im.save(path)
for name in ("IN_QUEUE","IN_PROGRESS"):
    if name in spent:
        print(name,seconds(spent[name]))
for name,value in spent.items():
    if name not in ("IN_QUEUE","IN_PROGRESS"):
        print(name,seconds(value))
print("request",seconds(request_s))
print(path,out,"worker milliseconds",r.get("executionTime"),"queue milliseconds",r.get("delayTime"))
