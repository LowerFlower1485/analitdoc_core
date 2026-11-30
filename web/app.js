const scanForm = document.querySelector('#scan-form');
const reviewForm = document.querySelector('#review-form');
const scanStatus = document.querySelector('#scan-status');
const reviewStatus = document.querySelector('#review-status');
const trackingStatus = document.querySelector('#tracking-status');
const review = document.querySelector('#review');
const result = document.querySelector('#result');
const waybillSection = document.querySelector('#waybill');
const fieldsContainer = document.querySelector('#review-fields');
const preview = document.querySelector('#scan-preview');
const trackButton = document.querySelector('#track');
const canvas = document.querySelector('#route');

let documentType;
let confirmedDocument;
let waybill;
let previewUrl;
let trackingRun = 0;
let trackingTimer;

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Не удалось обработать запрос.');
  }
  return response.json();
}

function showStatus(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle('error', error);
}

function resetResult() {
  trackingRun += 1;
  clearTimeout(trackingTimer);
  result.hidden = true;
  waybillSection.hidden = true;
  confirmedDocument = null;
  waybill = null;
}

function resetReview() {
  review.hidden = true;
  resetResult();
  showStatus(scanStatus, '');
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  preview.removeAttribute('src');
}

function renderFields(fields, schema) {
  fieldsContainer.replaceChildren();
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
    fieldsContainer.append(label);
  }
}

function readFields() {
  const fields = {};
  for (const input of fieldsContainer.querySelectorAll('input, textarea')) {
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
  showStatus(scanStatus, 'Распознаём скан…');
  try {
    const data = await request('/api/documents/recognize', {method: 'POST', body: formData});
    documentType = data.document_type;
    renderFields(data.fields, data.field_schema);
    previewUrl = URL.createObjectURL(formData.get('scan'));
    preview.src = previewUrl;
    showStatus(scanStatus, '');
    showStatus(reviewStatus, '');
    review.hidden = false;
    document.querySelector('#review-heading').focus();
  } catch (error) {
    showStatus(scanStatus, error.message, true);
  } finally {
    controls.forEach(control => { control.disabled = false; });
  }
});

reviewForm.addEventListener('input', () => {
  resetResult();
  showStatus(reviewStatus, '');
});

reviewForm.addEventListener('submit', async event => {
  event.preventDefault();
  const reviewData = {document_type: documentType, fields: readFields()};
  const controls = [...reviewForm.elements, ...scanForm.elements];
  controls.forEach(control => { control.disabled = true; });
  resetResult();
  showStatus(reviewStatus, 'Проверяем допуск…');
  try {
    const data = await request('/api/documents/confirm', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(reviewData),
    });
    confirmedDocument = data.document;
    waybill = data.waybill;
    document.querySelector('#admission').textContent = data.admission.allowed
      ? 'ТС допущено к тестовому рейсу.'
      : `Допуск не выдан. ${data.admission.reason}`;
    if (waybill) {
      document.querySelector('#waybill-number').textContent = `Путевой лист № ${waybill.number}`;
      document.querySelector('#route-endpoints').textContent = `${waybill.start.name} → ${waybill.destination.name}`;
      trackButton.disabled = false;
      trackButton.textContent = 'Начать отслеживание';
      showStatus(trackingStatus, '');
      drawRoute([]);
      waybillSection.hidden = false;
    }
    showStatus(reviewStatus, '');
    result.hidden = false;
    document.querySelector('#result-heading').focus();
  } catch (error) {
    showStatus(reviewStatus, error.message, true);
  } finally {
    controls.forEach(control => { control.disabled = false; });
  }
});

document.querySelector('#download-json').addEventListener('click', () => {
  const file = new Blob([JSON.stringify(confirmedDocument, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'document.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function drawRoute(points) {
  const context = canvas.getContext('2d');
  const padding = 38;
  const {start, destination} = waybill;
  const bounds = [start, destination, ...points];
  const minLat = Math.min(...bounds.map(point => point.latitude));
  const maxLat = Math.max(...bounds.map(point => point.latitude));
  const minLon = Math.min(...bounds.map(point => point.longitude));
  const maxLon = Math.max(...bounds.map(point => point.longitude));
  const meanLatitude = (minLat + maxLat) * Math.PI / 360;
  const lonScale = Math.cos(meanLatitude);
  const scale = Math.min(
    (canvas.width - 2 * padding) / Math.max((maxLon - minLon) * lonScale, 0.001),
    (canvas.height - 2 * padding) / Math.max(maxLat - minLat, 0.001),
  );
  const project = point => [
    canvas.width / 2 + (point.longitude - (maxLon + minLon) / 2) * lonScale * scale,
    canvas.height / 2 - (point.latitude - (maxLat + minLat) / 2) * scale,
  ];

  context.clearRect(0, 0, canvas.width, canvas.height);
  context.lineWidth = 4;
  context.lineCap = 'round';
  if (points.length) {
    context.beginPath();
    context.moveTo(...project(points[0]));
    for (const point of points.slice(1)) context.lineTo(...project(point));
    context.strokeStyle = '#186d61';
    context.stroke();
  }
  for (const [point, color, radius] of [[start, '#29435b', 6], [destination, '#29435b', 6]]) {
    context.beginPath();
    context.arc(...project(point), radius, 0, 2 * Math.PI);
    context.fillStyle = color;
    context.fill();
  }
  if (points.length) {
    context.beginPath();
    context.arc(...project(points[points.length - 1]), 9, 0, 2 * Math.PI);
    context.fillStyle = '#186d61';
    context.fill();
    context.strokeStyle = '#fff';
    context.stroke();
  }
  context.fillStyle = '#29435b';
  context.font = '16px system-ui';
  context.textAlign = 'center';
  for (const point of [start, destination]) {
    const [x, y] = project(point);
    context.fillText(point.name, x, y - 15);
  }
}

trackButton.addEventListener('click', () => {
  const run = ++trackingRun;
  const tripId = waybill.trip_id;
  const points = [];
  trackButton.disabled = true;
  drawRoute(points);
  showStatus(trackingStatus, 'Ожидаем координаты ТС…');

  async function updatePosition(offset) {
    try {
      const data = await request(`/api/trips/${encodeURIComponent(tripId)}/positions?offset=${offset}`);
      if (run !== trackingRun) return;
      if (data.position) {
        const {latitude, longitude, elapsed_minutes: minutes} = data.position;
        points.push(data.position);
        drawRoute(points);
        const coordinates = `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`;
        showStatus(trackingStatus, data.complete
          ? `Рейс завершён за ${minutes} мин. ТС прибыло в пункт назначения.`
          : `Местоположение ТС: ${coordinates}. В пути ${minutes} мин.`);
      }
      if (!data.complete) {
        trackingTimer = setTimeout(() => updatePosition(data.next_offset), 1200);
        return;
      }
      trackButton.textContent = 'Повторить отслеживание';
    } catch (error) {
      if (run !== trackingRun) return;
      showStatus(trackingStatus, error.message, true);
      trackButton.textContent = 'Запустить заново';
    }
    trackButton.disabled = false;
  }

  updatePosition(0);
});
