const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('startCam');
const stopBtn = document.getElementById('stopCam');

let stream = null;
let timer = null;
let sending = false;
const work = document.createElement('canvas');

async function sendFrame() {
  if (!video.videoWidth || sending) return;
  sending = true;
  work.width = video.videoWidth;
  work.height = video.videoHeight;
  work.getContext('2d').drawImage(video, 0, 0, work.width, work.height);

  work.toBlob(async (b) => {
    try {
      const data = new FormData();
      data.append('file', b, 'frame.jpg');
      const res = await fetch('/api/recognize', { method: 'POST', body: data });
      const json = await res.json();
      if (res.ok) {
        draw(json.faces);
        statusEl.textContent = json.faces.length
          ? json.faces.length + ' rostro(s) detectado(s)'
          : 'Buscando rostros...';
      }
    } catch (e) {
      /* ignorar frames fallidos */
    }
    sending = false;
  }, 'image/jpeg', 0.8);
}

function draw(faces) {
  overlay.width = video.clientWidth;
  overlay.height = video.clientHeight;
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const sx = overlay.width / (video.videoWidth || 1);
  const sy = overlay.height / (video.videoHeight || 1);
  ctx.lineWidth = 3;
  ctx.font = '15px Segoe UI, sans-serif';

  for (const f of faces) {
    const [x1, y1, x2, y2] = f.bbox;
    const x = x1 * sx;
    const y = y1 * sy;
    const w = (x2 - x1) * sx;
    const h = (y2 - y1) * sy;

    ctx.strokeStyle = f.color;
    ctx.fillStyle = f.color;
    ctx.strokeRect(x, y, w, h);

    const label = f.name ? f.name + ' (' + f.confidence + '%)' : 'No registrado';
    const tw = ctx.measureText(label).width + 12;
    ctx.fillRect(x, Math.max(0, y - 24), tw, 24);
    ctx.fillStyle = '#04120a';
    ctx.fillText(label, x + 6, Math.max(16, y - 7));
  }
}

startBtn.onclick = async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
    });
    video.srcObject = stream;
    statusEl.textContent = 'Analizando...';
    startBtn.disabled = true;
    stopBtn.disabled = false;
    timer = setInterval(sendFrame, 1200);
  } catch (e) {
    statusEl.textContent = 'Error de cámara: ' + e.message;
  }
};

stopBtn.onclick = () => {
  if (timer) clearInterval(timer);
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  statusEl.textContent = 'Cámara apagada';
  startBtn.disabled = false;
  stopBtn.disabled = true;
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
};
