# Indian Railways delay tracker (data: RailRadar)
# Install: pip install fastapi uvicorn httpx
# Run:     uvicorn rail_delay:app --reload     then open http://127.0.0.1:8000
import os, re, time
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

KEY = os.environ.get("RAIL_API_KEY", "")
app = FastAPI()
cache = {}  # train number -> (time, data); saves your request quota

PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Train delay tracker</title>
<style>
body{font-family:system-ui,sans-serif;max-width:640px;margin:auto;padding:16px}
input,button{font:inherit;padding:10px}
.sign{background:#ffcc00;color:#111;border:3px solid #111;padding:12px;margin:14px 0}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:6px;border-bottom:1px solid #ccc}
.late{color:#b3261e;font-weight:700}.ok{color:#176b34}
</style>
<h1>Train delay tracker</h1>
<form id="f"><input id="n" placeholder="Train number, e.g. 12727" required> <input id="dt" type="date" aria-label="Journey start date"> <button>Check delay</button></form>
<div id="out" aria-live="polite"></div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??"-").replace(/[&<>"]/g,c=>"&#"+c.charCodeAt(0)+";");
const hm=t=>t?new Date(t).toLocaleTimeString("en-IN",{hour:"2-digit",minute:"2-digit",hour12:false,timeZone:"Asia/Kolkata"}):"-";
const delay=m=>m==null?"-":m>0?`<span class="late">${m} min late</span>`:`<span class="ok">${m<0?-m+" min early":"On time"}</span>`;
$("f").onsubmit=async e=>{
  e.preventDefault(); $("out").textContent="Loading...";
  try{
    const r=await fetch("/api/train/"+encodeURIComponent($("n").value.trim())+($("dt").value?"?date="+$("dt").value:""));
    const d=await r.json();
    if(!r.ok) throw new Error(d.detail);
    const rows=(d.route||[]).map(s=>`<tr><td>${esc(s.stationName)}</td>
      <td>${hm(s.scheduledArrival||s.scheduledDeparture)}</td>
      <td>${delay(s.delayArrival??s.delayDeparture)}</td></tr>`).join("");
    $("out").innerHTML=`<div class="sign"><h2>${esc(d.trainNumber)} ${esc(d.trainName)}</h2>
      <p>${delay(d.delayMinutes)}</p>
      <p>Now: ${esc(d.currentLocation?.stationName)}<br>Next stop: ${esc(d.nextHalt?.stationName)}</p>
      <small>Journey date ${esc(d.startDate)}. ${d.isLive?"Live":"Not live"}. Updated ${hm(d.lastUpdatedAt)} IST</small></div>
      <table><tr><th>Station</th><th>Scheduled</th><th>Delay</th></tr>${rows}</table>`;
  }catch(err){ $("out").textContent=err.message; }
};
</script>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE

@app.get("/api/train/{number}")
async def train(number: str, date: str = ""):
    if not re.fullmatch(r"[0-9A-Za-z]{1,20}", number):
        raise HTTPException(400, "Enter a valid train number")
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise HTTPException(400, "Date must be YYYY-MM-DD")
    if not KEY:
        raise HTTPException(500, "Set RAIL_API_KEY and restart the app")
    hit = cache.get((number, date))
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                f"https://ir.railcore.tech/v1",
                params={"haltsOnly": "true", **({"date": date} if date else {})},
                headers={"Authorization": f"Bearer {KEY}"},
            )
        body = r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(502, "Could not reach RailRadar. Try again.")
    if r.status_code != 200 or not body.get("success"):
        msg = (body.get("error") or {}).get("message", "No data for this train")
        raise HTTPException(r.status_code if r.status_code >= 400 else 502, msg)
    cache[(number, date)] = (time.time(), body["data"])
    return body["data"]