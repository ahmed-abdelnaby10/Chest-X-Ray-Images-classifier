
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const predictBtn = document.getElementById('predictBtn');
const spinner = document.getElementById('spinner');
const results = document.getElementById('results');
const topClass = document.getElementById('topClass');
const bars = document.getElementById('bars');
const darkToggle = document.getElementById('darkToggle');

let file = null;
const API = (localStorage.getItem('apiBase') || 'http://localhost:8000');

function setPreview(f){
  const url = URL.createObjectURL(f);
  preview.innerHTML = `<img src="${url}" alt="preview"/>`;
}

dropzone.addEventListener('click', ()=> fileInput.click());
dropzone.addEventListener('dragover', (e)=>{ e.preventDefault(); dropzone.style.opacity=0.7; });
dropzone.addEventListener('dragleave', (e)=>{ dropzone.style.opacity=1; });
dropzone.addEventListener('drop', (e)=>{
  e.preventDefault(); dropzone.style.opacity=1;
  if(e.dataTransfer.files && e.dataTransfer.files[0]){
    file = e.dataTransfer.files[0];
    setPreview(file);
  }
});
fileInput.addEventListener('change', (e)=>{
  file = e.target.files[0];
  if(file) setPreview(file);
});

predictBtn.addEventListener('click', async ()=>{
  if(!file) return alert('Please choose an image first');
  spinner.classList.remove('hidden');
  predictBtn.disabled = true;

  const fd = new FormData();
  fd.append('file', file);

  try{
    const res = await fetch(`${API}/predict`, { method:'POST', body:fd });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail || 'Prediction failed');
    renderResult(data);
  }catch(err){
    alert(err.message);
  }finally{
    spinner.classList.add('hidden');
    predictBtn.disabled = false;
  }
});

function renderResult(data){
  results.classList.remove('hidden');
  topClass.innerHTML = `<h3>Top class: ${data.klass} (conf: ${(data.confidence*100).toFixed(1)}%)</h3>`;
  bars.innerHTML = '';
  const entries = Object.entries(data.predictions);
  entries.sort((a,b)=> b[1]-a[1]);
  entries.slice(0,3).forEach(([k,v])=>{
    const pct = Math.round(v*100);
    const row = document.createElement('div');
    row.innerHTML = `<div class="label"><span>${k}</span><span>${pct}%</span></div>
      <div class="bar" style="width:${pct}%"></div>`;
    bars.appendChild(row);
  });
}

darkToggle.addEventListener('change', ()=>{
  document.body.classList.toggle('dark', darkToggle.checked);
});
