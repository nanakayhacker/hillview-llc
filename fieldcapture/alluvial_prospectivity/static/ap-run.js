// Run page: poll the status endpoint, update the progress bar, stage list and log; reload when the run ends.
(function () {
  var box = document.getElementById('ap-run'); if (!box) return;
  var url = box.dataset.statusUrl, bar = document.getElementById('ap-bar'), logEl = document.getElementById('ap-log');
  var stEl = document.getElementById('ap-status'), stageEl = document.getElementById('ap-stage'), detEl = document.getElementById('ap-detail');
  var items = Array.prototype.slice.call(document.querySelectorAll('#ap-stages li'));
  var wasActive = null;
  function tick() {
    fetch(url + '?lines=200').then(function (r) { return r.json(); }).then(function (s) {
      bar.style.width = (100 * (s.progress || 0)).toFixed(1) + '%';
      stEl.textContent = s.status; stEl.className = 'badge ' + ({ done: 'badge-complete', failed: 'badge-down', running: 'badge-open', queued: 'badge-open' }[s.status] || 'badge-locked');
      stageEl.textContent = (s.stage || '') + (s.status === 'running' ? ' (' + Math.round(100 * (s.progress || 0)) + '%)' : '');
      detEl.textContent = s.detail || '';
      var now = -1;
      items.forEach(function (li, i) { if (li.textContent === s.stage) now = i; });
      items.forEach(function (li, i) { li.className = s.status === 'done' || (now >= 0 && i < now) ? 'done' : (i === now ? 'now' : ''); });
      var atBottom = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 20;
      logEl.textContent = (s.log || []).join('\n'); if (atBottom) logEl.scrollTop = logEl.scrollHeight;
      if (s.error) { var e = document.getElementById('ap-error'); e.style.display = 'block'; e.textContent = s.error; }
      var active = s.status === 'running' || s.status === 'queued';
      if (wasActive === true && !active) { location.reload(); return; }
      wasActive = active;
      if (active) setTimeout(tick, 2000);
    }).catch(function () { setTimeout(tick, 5000); });
  }
  tick();
})();
