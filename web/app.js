// Демо-страница поверх API. Будет заменена React-приложением; логика здесь намеренно простая.
const $ = selector => document.querySelector(selector);
const scanForm = $('#scan-form');
const reviewForm = $('#review-form');
const reviewFields = $('#review-fields');
const preview = $('#scan-preview');
const canvas = $('#route');
const routeSelect = $('#route-select');

let documentType;
let draft;            // ответ recognize: поля, scan_sha256, confidence_score
let previewUrls = [];
let currentVin;       // VIN открытого ТС
let routes = [];      // маршруты из /api/vehicles/{vin}/routes
let trail = [];       // точки, полученные от /status
let statusRun = 0;
let statusTimer;

async function request(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = body.error?.message ?? (typeof body.detail === 'string' ? body.detail : 'Не удалось выполнить запрос.');
    throw new Error(message);
  }
  return body;
}

function showStatus(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle('error', error);
}

// ---------------------------------------------------------------- поиск
$('#search-form').addEventListener('submit', async event => {
  event.preventDefault();
  const q = new FormData(event.target).get('q').trim();
  const list = $('#search-results');
  list.replaceChildren();
  showStatus($('#search-status'), 'Ищем…');
  try {
    const data = await request(`/api/vehicles/search?q=${encodeURIComponent(q)}`);
    const semantic = data.semantic.status === 'no_embeddings'
      ? ' Семантический поиск недоступен: документы без эмбеддингов.' : '';
    showStatus($('#search-status'), `Найдено ТС: ${data.count}.${semantic}`);
    for (const item of data.vehicles) {
      const li = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `${item.name ?? 'Без названия'} · ${item.vin ?? 'без VIN'} · ${item.plate_number ?? ''}`;
      button.addEventListener('click', () => loadVehicle(item.vin));
      li.append(button);
      list.append(li);
    }
  } catch (error) {
    showStatus($('#search-status'), error.message, true);
  }
});

// ---------------------------------------------------------------- скан
function resetReview() {
  $('#review').hidden = true;
  showStatus($('#scan-status'), '');
  previewUrls.forEach(url => URL.revokeObjectURL(url));
  previewUrls = [];
  preview.replaceChildren();
}

function renderFields(fields, schema) {
  reviewFields.replaceChildren();
  for (const [name, property] of Object.entries(schema)) {
    const type = property.anyOf?.find(option => option.type !== 'null')?.type ?? property.type;
    const label = document.createElement('label');
    label.textContent = property.description;
    const input = document.createElement(type === 'array' ? 'textarea' : 'input');
    input.name = name;
    input.dataset.valueType = type;
    if (type === 'array') {
      input.rows = 3;
      input.placeholder = 'Один собственник на строку';
      input.value = fields[name]?.join('\n') ?? '';
    } else {
      if (type === 'number' || type === 'integer') {
        input.type = 'number';
        input.step = type === 'integer' ? '1' : 'any';
      }
      input.value = fields[name] ?? '';
    }
    label.append(input);
    reviewFields.append(label);
  }
}

function readFields() {
  const fields = {};
  for (const input of reviewFields.querySelectorAll('input, textarea')) {
    const value = input.value.trim();
    if (input.dataset.valueType === 'array') {
      fields[input.name] = value ? value.split('\n').map(line => line.trim()).filter(Boolean) : null;
    } else if (input.type === 'number') {
      fields[input.name] = value ? input.valueAsNumber : null;
    } else {
      fields[input.name] = value || null;
    }
  }
  return fields;
}

scanForm.addEventListener('change', resetReview);
scanForm.addEventListener('submit', async event => {
  event.preventDefault();
  const formData = new FormData(scanForm);
  const controls = [...scanForm.elements];
  resetReview();
  controls.forEach(control => { control.disabled = true; });
  showStatus($('#scan-status'), 'Распознаём скан… это может занять несколько минут.');
  try {
    draft = await request('/api/documents/recognize', {method: 'POST', body: formData});
    documentType = draft.document_type;
    renderFields(draft.fields, draft.field_schema);
    for (const file of formData.getAll('scans')) {
      const url = URL.createObjectURL(file);
      previewUrls.push(url);
      const image = document.createElement('img');
      image.src = url;
      image.alt = `Скан документа: ${file.name}`;
      preview.append(image);
    }
    showStatus($('#scan-status'), draft.warnings.join(' '));
    $('#review').hidden = false;
    $('#review-heading').focus();
  } catch (error) {
    showStatus($('#scan-status'), error.message, true);
  } finally {
    controls.forEach(control => { control.disabled = false; });
  }
});

reviewForm.addEventListener('submit', async event => {
  event.preventDefault();
  const controls = [...reviewForm.elements];
  controls.forEach(control => { control.disabled = true; });
  showStatus($('#review-status'), 'Сохраняем…');
  try {
    const saved = await request('/api/documents/confirm', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        document_type: documentType,
        fields: readFields(),
        scan_sha256: draft.scan_sha256,
        confidence_score: draft.confidence_score,
      }),
    });
    showStatus($('#review-status'), `Документ сохранён (${saved.document.id}).`);
    await loadVehicle(saved.document.vin, saved.document);
  } catch (error) {
    showStatus($('#review-status'), error.message, true);
  } finally {
    controls.forEach(control => { control.disabled = false; });
  }
});

// ---------------------------------------------------------------- ТС
async function loadVehicle(vin, savedDocument = null) {
  statusRun += 1;
  clearTimeout(statusTimer);
  trail = [];
  $('#vehicle').hidden = false;
  $('#download-json').hidden = !savedDocument;
  $('#download-json').onclick = () => downloadJson(savedDocument);
  $('#dispatch-status').textContent = '';

  try {
    const [summary, docs, routeData] = await Promise.all([
      request(`/api/vehicles/${encodeURIComponent(vin)}`),
      request(`/api/vehicles/${encodeURIComponent(vin)}/documents`),
      request(`/api/vehicles/${encodeURIComponent(vin)}/routes`),
    ]);
    $('#vehicle-summary').textContent =
      `${summary.name ?? 'Без названия'} · VIN ${summary.vin} · госномер ${summary.plate_number ?? '—'} · владелец ${summary.owner_name ?? '—'}`;
    currentVin = vin;
    renderDocuments(docs);
    renderRoutes(routeData);
    $('#vehicle').scrollIntoView({behavior: 'smooth'});
    $('#vehicle-heading').focus();
    await refreshStatus();
  } catch (error) {
    showStatus($('#dispatch-status'), error.message, true);
  }
}

function renderDocuments(docs) {
  const list = $('#vehicle-documents');
  list.replaceChildren();
  for (const doc of docs) {
    const li = document.createElement('li');
    li.textContent = `${doc.document_type}: ${doc.fields.plate_number ?? doc.fields.series_number ?? doc.id}`;
    list.append(li);
  }
}

function downloadJson(savedDocument) {
  const file = new Blob([JSON.stringify(savedDocument, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'document.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderRoutes(data) {
  routes = data.routes;
  const eligibility = data.eligibility;
  const parts = [];
  parts.push(eligibility.allowed ? 'ТС допущено к отправке.' : `Отправка запрещена: ${eligibility.reasons.join(' ')}`);
  if (eligibility.warnings.length) parts.push(`Предупреждение: ${eligibility.warnings.join(' ')}`);
  $('#eligibility').textContent = parts.join(' ');

  routeSelect.replaceChildren();
  for (const route of routes) {
    const option = document.createElement('option');
    option.value = route.id;
    option.textContent = route.already_sent ? `${route.name} (уже отправлено)` : route.name;
    option.disabled = route.already_sent;
    routeSelect.append(option);
  }
  $('#send-route').disabled = !eligibility.allowed || routes.length === 0;
  drawRoute(selectedRoute(), []);
}

function selectedRoute() {
  return routes.find(route => route.id === routeSelect.value) ?? routes[0];
}

routeSelect.addEventListener('change', () => drawRoute(selectedRoute(), trail));

$('#send-route').addEventListener('click', async () => {
  const route = selectedRoute();
  if (!route || !currentVin) return;
  const button = $('#send-route');
  button.disabled = true;
  showStatus($('#dispatch-status'), 'Отправляем…');
  try {
    const result = await request(`/api/vehicles/${encodeURIComponent(currentVin)}/dispatches`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({route_id: route.id}),
    });
    showStatus($('#dispatch-status'), `Отправлено на маршрут «${route.name}». Номер во внешней системе: ${result.external_dispatch_id}.`);
    trail = [];
    await loadVehicle(currentVin);
  } catch (error) {
    showStatus($('#dispatch-status'), error.message, true);
    button.disabled = false;
  }
});

$('#refresh-status').addEventListener('click', () => refreshStatus());

async function refreshStatus() {
  if (!currentVin) return;
  const run = ++statusRun;
  const vin = currentVin;
  clearTimeout(statusTimer);
  try {
    const data = await request(`/api/vehicles/${encodeURIComponent(vin)}/status`);
    if (run !== statusRun) return;
    let text = data.status_label;
    if (data.location) {
      trail.push(data.location);
      text += `. Местоположение: ${data.location.latitude.toFixed(4)}, ${data.location.longitude.toFixed(4)}`;
      text += `. В пути ${data.elapsed_minutes} мин (по моку).`;
      drawRoute(routes.find(route => route.id === data.route_id) ?? selectedRoute(), trail);
    }
    showStatus($('#tracking-status'), text);
    if (data.status === 'on_time' || data.status === 'delayed') {
      statusTimer = setTimeout(() => refreshStatus(), 3000);
    }
  } catch (error) {
    if (run === statusRun) showStatus($('#tracking-status'), error.message, true);
  }
}

function drawRoute(route, points) {
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!route) return;
  const padding = 38;
  const bounds = [route.start, route.destination, ...route.points, ...points];
  const minLat = Math.min(...bounds.map(p => p.latitude));
  const maxLat = Math.max(...bounds.map(p => p.latitude));
  const minLon = Math.min(...bounds.map(p => p.longitude));
  const maxLon = Math.max(...bounds.map(p => p.longitude));
  const lonScale = Math.cos((minLat + maxLat) * Math.PI / 360);
  const scale = Math.min(
    (canvas.width - 2 * padding) / Math.max((maxLon - minLon) * lonScale, 0.001),
    (canvas.height - 2 * padding) / Math.max(maxLat - minLat, 0.001),
  );
  const project = p => [
    canvas.width / 2 + (p.longitude - (maxLon + minLon) / 2) * lonScale * scale,
    canvas.height / 2 - (p.latitude - (maxLat + minLat) / 2) * scale,
  ];
  const line = (list, color) => {
    if (!list.length) return;
    context.beginPath();
    context.moveTo(...project(list[0]));
    for (const p of list.slice(1)) context.lineTo(...project(p));
    context.strokeStyle = color;
    context.lineWidth = 4;
    context.lineCap = 'round';
    context.stroke();
  };
  line(route.points, '#b9c9d1');   // весь маршрут
  line(points, '#186d61');         // пройденный путь
  for (const p of [route.start, route.destination]) {
    context.beginPath();
    context.arc(...project(p), 6, 0, 2 * Math.PI);
    context.fillStyle = '#29435b';
    context.fill();
  }
  if (points.length) {
    context.beginPath();
    context.arc(...project(points[points.length - 1]), 9, 0, 2 * Math.PI);
    context.fillStyle = '#186d61';
    context.fill();
  }
  context.fillStyle = '#29435b';
  context.font = '16px system-ui';
  context.textAlign = 'center';
  for (const p of [route.start, route.destination]) {
    const [x, y] = project(p);
    context.fillText(p.name, x, y - 15);
  }
}
