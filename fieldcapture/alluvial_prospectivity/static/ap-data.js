// Data page: preview every uploaded layer on a Leaflet map (WGS84 previews written at upload time).
(function () {
  var el = document.getElementById('ap-data-map');
  if (!el || !window.L) return;
  var map = L.map(el, { preferCanvas: true });
  var base = { 'Blank': L.layerGroup(), 'OpenStreetMap (needs internet)': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; OpenStreetMap' }) };
  base['Blank'].addTo(map);
  var overlays = {}, all = L.featureGroup();
  var colors = { geology: '#8c6d31', contours: '#996633', streams: '#1f78b4', structures: '#e31a1c', boundary: '#000000',
                 extra: '#6a3d9a', pits: '#a50026', geochem: '#ff7f00', zones: '#d62728' };
  var pending = (window.AP_LAYERS || []).length;
  function done() { if (--pending <= 0) { if (all.getLayers().length) map.fitBounds(all.getBounds().pad(0.05)); else map.setView([5, -59], 6); } }
  if (!pending) map.setView([5, -59], 6);
  (window.AP_LAYERS || []).forEach(function (l) {
    var title = (l.role === 'target' ? 'Target: ' : 'Input: ') + l.name;
    if (l.kind === 'raster') {
      fetch(l.bounds).then(function (r) { return r.ok ? r.json() : null; }).then(function (b) {
        if (b) { var o = L.imageOverlay(l.png, b.bounds, { opacity: 0.75 }); overlays[title] = o; all.addLayer(L.rectangle(b.bounds, { opacity: 0, fill: false })); ctl.addOverlay(o, title); }
      }).finally(done);
    } else {
      fetch(l.geojson).then(function (r) { return r.ok ? r.json() : null; }).then(function (g) {
        if (!g) return;
        var c = colors[l.slot] || '#333';
        var o = L.geoJSON(g, {
          style: function () { return { color: c, weight: l.geometry === 'Polygon' ? 1 : 1.2, fillOpacity: l.slot === 'geology' ? 0.15 : 0.05 }; },
          pointToLayer: function (f, ll) { return L.circleMarker(ll, { radius: 4, color: '#000', weight: 0.6, fillColor: c, fillOpacity: 0.9 }); },
          onEachFeature: function (f, lay) {
            var p = f.properties || {}, rows = Object.keys(p).slice(0, 8).map(function (k) { return '<tr><td>' + k + '</td><td>' + p[k] + '</td></tr>'; }).join('');
            lay.bindPopup('<b>' + l.name + '</b><table class="ap-qtable">' + rows + '</table>');
          }
        });
        overlays[title] = o; if (l.slot !== 'contours') o.addTo(map); all.addLayer(o); ctl.addOverlay(o, title);
      }).finally(done);
    }
  });
  var ctl = L.control.layers(base, {}, { collapsed: true }).addTo(map);
  L.control.scale({ imperial: false }).addTo(map);
})();
