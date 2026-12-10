const fieldInfo=[
 ["Temperature","Temperature","°C"],["Humidity","Humidity","%"],["PM2.5","PM2.5","µg/m³"],
 ["PM10","PM10","µg/m³"],["NO2","NO2","µg/m³"],["SO2","SO2","µg/m³"],["CO","CO","mg/m³"],
 ["Proximity_to_Industrial_Areas","Proximity to industrial areas","km"],["Population_Density","Population density","people/km²"]
];
let metrics=null;
const form=document.querySelector("#prediction-form");
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
async function init(){
 const r=await fetch("/api/metrics"); if(!r.ok) throw new Error("Could not load model metrics");
 metrics=await r.json();
 document.querySelector("#rows").textContent=metrics.dataset_rows.toLocaleString();
 document.querySelector("#accuracy").textContent=(metrics.test_accuracy*100).toFixed(1)+"%";
 document.querySelector("#f1").textContent=metrics.test_f1_macro.toFixed(3);
 document.querySelector("#model").textContent=metrics.selected_model;
 document.querySelector("#fields").innerHTML=fieldInfo.map(([key,label,unit])=>{
  const s=metrics.feature_summary[key], step=(Math.abs(s.max-s.min)<1?0.01:0.1);
  return `<div class="field"><label for="${esc(key)}">${esc(label)}</label><input id="${esc(key)}" name="${esc(key)}" type="number" step="any" value="${s.median}" required><small>Dataset median: ${s.median.toFixed(2)} ${unit}</small></div>`;
 }).join("");
}
document.querySelector("#sample").addEventListener("click",()=>{
 const sample={"Temperature":29.8,"Humidity":59.1,"PM2.5":5.2,"PM10":17.9,"NO2":18.9,"SO2":9.2,"CO":1.72,"Proximity_to_Industrial_Areas":6.3,"Population_Density":319};
 for(const [k,v] of Object.entries(sample)) document.getElementById(k).value=v;
});
form.addEventListener("submit",async e=>{
 e.preventDefault(); const button=document.querySelector("#submit"); button.disabled=true;button.textContent="Predicting…";
 const payload={}; for(const [key] of fieldInfo){const val=Number(document.getElementById(key).value);if(!Number.isFinite(val)){alert("Please enter valid numeric values.");button.disabled=false;button.innerHTML='Predict air quality <span>→</span>';return;}payload[key]=val;}
 // API uses PM2.5 with a dot in the JSON field name
 payload["PM2.5"]=payload["PM2.5"]; delete payload["PM2_5"];
 try{
  const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await r.json();if(!r.ok)throw new Error(data.detail||"Prediction failed");
  document.querySelector("#class-name").textContent=data.prediction;
  document.querySelector("#result-note").textContent=`Selected model: ${data.model}. ${data.note}`;
  const probs=Object.entries(data.probabilities).sort((a,b)=>b[1]-a[1]);
  document.querySelector("#probabilities").innerHTML=probs.map(([label,p])=>`<div class="prob-row"><span>${esc(label)}</span><div class="bar"><i style="width:${Math.max(0,Math.min(100,p*100))}%"></i></div><b>${(p*100).toFixed(1)}%</b></div>`).join("");
  document.querySelector("#result").classList.remove("hidden");
  document.querySelector("#result").scrollIntoView({behavior:"smooth",block:"nearest"});
 }catch(err){alert(err.message);}finally{button.disabled=false;button.innerHTML='Predict air quality <span>→</span>';}
});
init().catch(e=>{alert(e.message);});
