async function deleteUser(id, name) {
  if (!confirm('¿Eliminar a ' + name + '? Esta acción no se puede deshacer.')) return;
  const res = await fetch('/api/users/' + id + '/delete', { method: 'POST' });
  if (res.ok) {
    location.reload();
  } else {
    alert('No se pudo eliminar el usuario.');
  }
}
