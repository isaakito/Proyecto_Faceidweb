const form = document.getElementById('scheduleForm');
const msg = document.getElementById('msg');

form.onsubmit = async (ev) => {
  ev.preventDefault();
  const data = new FormData(form);
  const res = await fetch('/api/schedules', { method: 'POST', body: data });
  if (res.ok) {
    location.reload();
  } else {
    msg.textContent = 'No se pudo crear el horario.';
    msg.className = 'alert error';
  }
};

async function deleteSchedule(id) {
  if (!confirm('¿Quitar este horario?')) return;
  const res = await fetch('/api/schedules/' + id + '/delete', { method: 'POST' });
  if (res.ok) location.reload();
}
