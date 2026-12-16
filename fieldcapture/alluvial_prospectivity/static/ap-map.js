// Results map: result, uncertainty, input and validation layers from the run's web/layers.json, click query, targets table.
(function () {
  var el = document.getElementById('ap-map'); if (!el || !window.L) return;
  var WEB = el.dataset.web, QUERY = el.dataset.query;
  var map = L.map(el, { preferCanvas: true, zoomSnap: 0.25 });
  var osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; OpenStreetMap' });
  L.control.scale({ imperial: false }).addTo(map);
  var CLASS = { 'Low': '#4575b4', 'Moderate': '#fee090', 'High': '#f46d43', 'Very High': '#a50026' };
  var FOLD = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'];
  var KIND = { positive: '#a50026', negative: '#000000', pseudo: '#9e9e9e' };
  var list = document.getElementById('ap-layerlist'), legend = document.getElementById('ap-legend');
  var layers = {}, meta = {}, order = [], ST = false;
  // shown when the map opens: prospectivity classes and targets, or (Source-Pathway-Trap) source likelihood, zones and next samples
  var ON = ['agg_class', 'agg_zones', 'agg_haloes', 'hybrid_class', 'hybrid_blocks', 'prospect_class', 'priority_targets', 'training_cells', 'source_likelihood', 'source_zones', 'followup_sites', 'source_to_trap_paths'];
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function fmt(v, n) { return (v == null || isNaN(v)) ? '-' : (+v).toFixed(n == null ? 3 : n); }

  function row(key, title, on, opacity) {
    var d = document.createElement('div'); d.className = 'ap-lyr';
    d.innerHTML = '<input type="checkbox" ' + (on ? 'checked' : '') + '><span>' + esc(title) + '</span>' +
      (opacity != null ? '<input type="range" min="0" max="1" step="0.05" value="' + opacity + '" title="Opacity">' : '<span></span>');
    var cb = d.querySelector('input[type=checkbox]'), rg = d.querySelector('input[type=range]');
    cb.addEventListener('change', function () { if (cb.checked) { layers[key].addTo(map); } else { map.removeLayer(layers[key]); } drawLegend(); });
    if (rg) rg.addEventListener('input', function () { layers[key].setOpacity(+rg.value); });
    return d;
  }
  function group(name) { var g = document.createElement('div'); g.className = 'ap-lyrgroup'; g.textContent = name; list.appendChild(g); }

  function drawLegend() {
    var top = null;
    order.forEach(function (k) { if (meta[k].type === 'raster' && map.hasLayer(layers[k])) top = k; });
    var h = '';
    if (top) {
      var m = meta[top];
      if (Array.isArray(m.legend)) h += '<b class="ap-small">' + esc(m.title) + '</b><br>' + m.legend.map(function (c) { return '<div class="ap-small"><span class="ap-sw" style="background:' + c.color + '"></span>' + esc(c.label) + '</div>'; }).join('');
      else h += '<b class="ap-small">' + esc(m.title) + '</b><div class="ap-legendbar" style="background:linear-gradient(90deg,' + m.legend.stops.join(',') + ')"></div>' +
        '<div class="ap-legendrow"><span>' + fmt(m.vmin) + '</span><span>' + esc(m.unit) + '</span><span>' + fmt(m.vmax) + '</span></div>';
    }
    if (layers.training_cells && map.hasLayer(layers.training_cells))
      h += '<div class="ap-small" style="margin-top:6px">' + Object.keys(KIND).map(function (k) { return '<span class="ap-sw" style="background:' + KIND[k] + ';border-radius:50%"></span>' + k; }).join(' ') + '</div>';
    if (layers.priority_targets && map.hasLayer(layers.priority_targets)) h += '<div class="ap-small"><span class="ap-sw" style="border:2px solid #000;background:none"></span>priority target</div>';
    legend.innerHTML = h || '<span class="muted ap-small">No raster layer shown.</span>';
  }

  fetch(WEB + 'layers.json').then(function (r) { return r.json(); }).then(function (man) {
    var groups = {};
    man.rasters.forEach(function (r) { (groups[r.group] = groups[r.group] || []).push(['raster', r]); });
    man.vectors.forEach(function (v) { (groups[v.group] = groups[v.group] || []).push(['vector', v]); });
    ST = man.mode === 'sourcetrap';
    var bounds = null, gnames = ST ? ['Aggregator', 'Hybrid', 'Result', 'Follow-up', 'Samples', 'Pathway and trap', 'Unmixing', 'Uncertainty', 'Plausibility', 'Geomorphology']
                                   : ['Result', 'Uncertainty', 'Knowledge-driven', 'Validation', 'Inputs', 'Input layers'];
    Object.keys(groups).forEach(function (g) { if (gnames.indexOf(g) < 0) gnames.push(g); });
    var vecLoads = [];
    gnames.forEach(function (g) {
      if (!groups[g]) return; group(g);
      groups[g].forEach(function (it) {
        var t = it[0], m = it[1], on = ON.indexOf(m.key) >= 0 || /^samples_/.test(m.key);
        if (m.key === 'source_likelihood' && groups.Hybrid) on = false;   // the hybrid map is shown first when it exists
        if ((m.key === 'hybrid_class' || m.key === 'hybrid_blocks') && groups.Aggregator) on = false;  // then the aggregate
        if (t === 'raster') {
          layers[m.key] = L.imageOverlay(WEB + m.url, m.bounds, { opacity: 0.8, interactive: false });
          meta[m.key] = Object.assign({ type: 'raster' }, m); order.push(m.key);
          if (!bounds) bounds = L.latLngBounds(m.bounds);
          if (on) layers[m.key].addTo(map);
          list.appendChild(row(m.key, m.title, on, 0.8));
        } else {
          var holder = L.layerGroup(); layers[m.key] = holder; meta[m.key] = Object.assign({ type: 'vector' }, m);
          if (on) holder.addTo(map);
          list.appendChild(row(m.key, m.title, on, null));
          vecLoads.push(fetch(WEB + m.url).then(function (r) { return r.json(); }).then(function (gj) {
            var st = m.style || {};
            var lay = L.geoJSON(gj, {
              style: function (f) {
                var p = f.properties || {};
                // point markers keep the colours set in pointToLayer (Leaflet would otherwise restyle them as lines)
                if (f.geometry && /Point$/.test(f.geometry.type)) return {};
                if (st.byClass) return { color: '#333', weight: st.weight, fillColor: CLASS[p.CLASSNM] || '#ccc', fillOpacity: st.fillOpacity };
                if (st.byFold) return { color: FOLD[(p.FOLD - 1) % 10], weight: st.weight, fillColor: FOLD[(p.FOLD - 1) % 10], fillOpacity: st.fillOpacity };
                return { color: st.color || '#000', weight: st.weight || 1.5, fillOpacity: st.fillOpacity || 0 };
              },
              pointToLayer: function (f, ll) {
                var k = (f.properties || {}).KIND;
                if (st.radius) return L.circleMarker(ll, { radius: st.radius, color: '#fff', weight: 1, fillColor: k === 'structure-contact' ? '#ff7f00' : (st.color || '#333'), fillOpacity: 0.95 });
                return L.circleMarker(ll, { radius: k === 'pseudo' ? 3 : 5, color: '#fff', weight: 1, fillColor: KIND[k] || '#333', fillOpacity: 0.95 });
              },
              onEachFeature: function (f, l2) {
                var p = f.properties || {}, keys = m.popup && m.popup.length ? m.popup : Object.keys(p).slice(0, 10);
                l2.on('click', function (ev) { runQuery(ev.latlng); });
                l2.bindPopup('<b>' + esc(m.title) + '</b><table class="ap-qtable">' + keys.map(function (k) { return '<tr><td>' + k + '</td><td>' + esc(p[k]) + '</td></tr>'; }).join('') + '</table>');
              }
            });
            holder.addLayer(lay);
            if (m.key === 'priority_targets') targetsTable(gj, lay);
            if (m.key === 'source_zones') zonesTable(gj, lay);
          }));
        }
      });
    });
    if (bounds) map.fitBounds(bounds.pad(0.03)); else map.setView([5, -59], 8);
    localAreas();
    var b = document.createElement('div'); b.className = 'ap-lyrgroup'; b.textContent = 'Base map'; list.appendChild(b);
    var d = document.createElement('div'); d.className = 'ap-lyr'; d.innerHTML = '<input type="checkbox"><span>OpenStreetMap (needs internet)</span><span></span>';
    d.querySelector('input').addEventListener('change', function (e) { if (e.target.checked) { osm.addTo(map); osm.bringToBack(); } else map.removeLayer(osm); });
    list.appendChild(d);
    drawLegend();
  });

  // local areas of interest (localisations of this run): outlines on top, the requested one zoomed to
  function localAreas() {
    var L0 = []; try { L0 = JSON.parse(el.dataset.locals || '[]'); } catch (e) { L0 = []; }
    if (!L0.length) return;
    group('Local areas');
    var box = document.createElement('div'); list.appendChild(box);
    L0.forEach(function (a) {
      var focus = el.dataset.focus === a.id;
      fetch(a.url).then(function (r) { return r.json(); }).then(function (gj) {
        var key = 'local_' + a.id;
        layers[key] = L.geoJSON(gj, { style: { color: '#000', weight: 3, fillOpacity: 0, dashArray: focus ? null : '6 4' }, interactive: true })
          .bindPopup('<b>' + esc(a.name) + '</b><br><a href="' + esc(a.page) + '">Local interpretation</a>');
        meta[key] = { type: 'vector', title: 'Local area: ' + a.name };
        layers[key].addTo(map); layers[key].bringToFront && layers[key].bringToFront();
        var d = row(key, 'Local area: ' + a.name, true, null);
        var lk = document.createElement('a'); lk.href = a.page; lk.textContent = ' (interpretation)'; lk.className = 'ap-small';
        d.querySelector('span').appendChild(lk);
        box.appendChild(d);
        if (focus) map.fitBounds(layers[key].getBounds().pad(0.15));
      }).catch(function () {});
    });
  }

  function targetsTable(gj, lay) {
    var tb = document.querySelector('#ap-targets tbody'); if (!tb) return;
    var feats = gj.features.slice().sort(function (a, b) { return a.properties.RANK - b.properties.RANK; });
    var byId = {}; lay.eachLayer(function (l) { byId[l.feature.properties.TGT_ID] = l; });
    tb.innerHTML = feats.slice(0, 60).map(function (f) {
      var p = f.properties;
      return '<tr data-id="' + esc(p.TGT_ID) + '"><td><b>' + esc(p.TGT_ID) + '</b></td><td>' + p.RANK + '</td><td>' + fmt(p.AREA_HA, 2) + '</td><td>' + fmt(p.MEAN_P) + '</td><td>' + fmt(p.MAX_P) +
        '</td><td>' + fmt(p.VH_PCT, 0) + '</td><td>' + fmt(p.UNC) + '</td><td>' + fmt(p.NOVELTY, 2) + '</td><td>' + esc(p.TESTED) + '</td><td>' + fmt(p.DIST_SAMP, 0) +
        '</td><td>' + fmt(p.CENT_X, 0) + '</td><td>' + fmt(p.CENT_Y, 0) + '</td></tr>';
    }).join('');
    tb.querySelectorAll('tr').forEach(function (tr) {
      tr.addEventListener('click', function () { var l = byId[tr.dataset.id]; if (l) { map.fitBounds(l.getBounds().pad(0.6)); l.openPopup(); window.scrollTo({ top: 0, behavior: 'smooth' }); } });
    });
  }

  function zonesTable(gj, lay) {
    var tb = document.querySelector('#st-zones tbody'); if (!tb) return;
    var byId = {}; lay.eachLayer(function (l) { byId[l.feature.properties.ZONE] = l; });
    var feats = gj.features.slice().sort(function (a, b) { return a.properties.ZONE - b.properties.ZONE; });
    tb.innerHTML = feats.map(function (f) {
      var p = f.properties;
      return '<tr data-id="' + esc(p.ZONE) + '"><td><b>' + esc(p.ZONE) + '</b></td><td>' + fmt(p.AREA_HA, 2) + '</td><td>' + fmt(p.MEAN_SL) + '</td><td>' + fmt(p.MAX_P, 2) +
        '</td><td>' + fmt(p.MEAN_PRIOR, 2) + '</td><td>' + esc(p.LAYER) + '</td><td>' + esc(p.OCC_IN) + '</td></tr>';
    }).join('') || '<tr><td colspan="7" class="muted">No source zone: no unit is more likely than not above the threshold.</td></tr>';
    tb.querySelectorAll('tr[data-id]').forEach(function (tr) {
      tr.addEventListener('click', function () { var l = byId[tr.dataset.id]; if (l) { map.fitBounds(l.getBounds().pad(0.6)); l.openPopup(); window.scrollTo({ top: 0, behavior: 'smooth' }); } });
    });
  }

  var marker = null;
  map.on('click', function (e) { runQuery(e.latlng); });
  function runQuery(latlng) {
    var e = { latlng: latlng }, q = document.getElementById('ap-query');
    fetch(QUERY + '?lat=' + e.latlng.lat + '&lon=' + e.latlng.lng).then(function (r) { return r.json(); }).then(function (d) {
      if (marker) map.removeLayer(marker);
      marker = L.circleMarker(e.latlng, { radius: 6, color: '#000', weight: 2, fill: false }).addTo(map);
      if (!d.inside) { q.innerHTML = 'Outside the modelled property (E ' + d.x + ', N ' + d.y + ').'; return; }
      if (d.labels) {          // Source-Pathway-Trap: every map value at the cell
        var keys = Object.keys(d.labels).filter(function (k) { return d.outputs[k] != null; });
        q.innerHTML = '<b>Cell ' + d.cell_id + '</b> (row ' + d.row + ', col ' + d.col + ')<br>E ' + d.x + ', N ' + d.y +
          '<table class="ap-qtable">' + keys.map(function (k) { return '<tr><td>' + esc(d.labels[k]) + '</td><td>' + (k === 'zones' ? (d.outputs[k] > 0 ? 'zone ' + d.outputs[k] : '-') : fmt(d.outputs[k], /concentration|p95|dispersion/.test(k) ? 4 : 3)) + '</td></tr>'; }).join('') + '</table>';
        q.classList.remove('muted'); return;
      }
      var o = d.outputs, h = '<b>Cell ' + d.cell_id + '</b> (row ' + d.row + ', col ' + d.col + ')<br>E ' + d.x + ', N ' + d.y +
        '<table class="ap-qtable"><tr><td>Class</td><td><span class="ap-sw" style="background:' + CLASS[d.prospect_class] + '"></span><b>' + d.prospect_class + '</b></td></tr>' +
        '<tr><td>Prospectivity</td><td>' + fmt(o.prospectivity) + '</td></tr><tr><td>Model disagreement</td><td>' + fmt(o.agreement_sd) + '</td></tr>' +
        '<tr><td>CV spread</td><td>' + fmt(o.cv_sd) + '</td></tr><tr><td>Novelty</td><td>' + fmt(o.novelty) + '</td></tr>' +
        '<tr><td>Extrapolation</td><td>' + fmt(o.extrapolation, 2) + '</td></tr>' + (o.wofe_posterior != null ? '<tr><td>WofE posterior</td><td>' + fmt(o.wofe_posterior, 4) + '</td></tr>' : '') + '</table>';
      var cands = Object.keys(d.candidates || {}).sort(function (a, b) { return d.candidates[b] - d.candidates[a]; });
      h += '<details><summary>Candidates (' + cands.length + ')</summary><table class="ap-qtable">' + cands.map(function (k) { return '<tr><td>' + esc(k.replace('_', ':')) + '</td><td>' + fmt(d.candidates[k]) + '</td></tr>'; }).join('') + '</table></details>';
      h += '<details><summary>Input layers (' + Object.keys(d.inputs || {}).length + ')</summary><table class="ap-qtable">' + Object.keys(d.inputs || {}).map(function (k) { return '<tr><td>' + esc(k) + '</td><td>' + fmt(d.inputs[k], 3) + '</td></tr>'; }).join('') + '</table></details>';
      q.innerHTML = h; q.classList.remove('muted');
    });
  }
})();
