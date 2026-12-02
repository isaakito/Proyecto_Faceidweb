const video = document.getElementById('video');
const preview = document.getElementById('preview');
const canvas = document.getElementById('canvas');
const saveBtn = document.getElementById('saveBtn');
const msg = document.getElementById('msg');

let blob = null;

function showMsg(text, ok) {
  msg.textContent = text;
  msg.className = 'alert ' + (ok ? 'ok' : 'error');
}

document.getElementById('startCam').onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
    });
    video.srcObject = stream;
    video.classList.remove('hidden');
    preview.classList.add('hidden');
  } catch (e) {
    showMsg('No se pudo abrir la cámara: ' + e.message, false);
  }
};

document.getElementById('snap').onclick = () => {
  if (!video.srcObject) {
    showMsg('Enciende la cámara primero.', false);
    return;
  }
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((b) => {
    blob = b;
    preview.src = URL.createObjectURL(b);
    preview.classList.remove('hidden');
    video.classList.add('hidden');
    saveBtn.disabled = false;
  }, 'image/jpeg', 0.92);
};

document.getElementById('fileInput').onchange = (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  blob = file;
  preview.src = URL.createObjectURL(file);
  preview.classList.remove('hidden');
  video.classList.add('hidden');
  saveBtn.disabled = false;
};

document.getElementById('registerForm').onsubmit = async (ev) => {
  ev.preventDefault();
  if (!blob) {
    showMsg('Captura o sube una foto primero.', false);
    return;
  }
  const form = ev.target;
  const data = new FormData();
  data.append('full_name', form.full_name.value);
  data.append('id_number', form.id_number.value);
  data.append('access_level', form.access_level.value);
  data.append('file', blob, 'capture.jpg');

  saveBtn.disabled = true;
  saveBtn.textContent = 'Guardando...';
  try {
    const res = await fetch('/api/users/register', { method: 'POST', body: data });
    const json = await res.json();
    if (!res.ok) throw new Error(json.detail || 'Error al registrar');
    showMsg('Usuario registrado: ' + json.user.full_name, true);
    form.reset();
    blob = null;
    saveBtn.disabled = true;
    preview.classList.add('hidden');
  } catch (e) {
    showMsg(e.message, false);
  }
  saveBtn.textContent = 'Guardar registro';
};
