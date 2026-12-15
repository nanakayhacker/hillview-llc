// Validation dashboard: Plotly charts drawn from the run's results.json.
(function () {
  var root = document.getElementById('ap-val'); if (!root || !window.Plotly) return;
  var KIND = { opt: '#1f77b4', tuned: '#17becf', base: '#8c8c8c', ens: '#2ca02c', knowledge: '#9467bd' };
  var PAL = ['#a50026', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#7f7f7f'];
  var cfg = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };
  function lay(o) {
    return Object.assign({ margin: { l: 55, r: 15, t: 34, b: 45 }, font: { size: 11, family: 'Segoe UI, Roboto, Helvetica, Arial, sans-serif' },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: '#fff', xaxis: { gridcolor: '#eee', zeroline: false }, yaxis: { gridcolor: '#eee', zeroline: false },
      legend: { orientation: 'h', y: -0.22, font: { size: 10 } } }, o);
  }
  fetch(root.dataset.results).then(function (r) { return r.json(); }).then(function (R) {
    var dg = R.diagnostics, board = R.leaderboard, labelOf = {};
    board.forEach(function (b) { labelOf[b.cand] = b.label; });
    var metricSel = document.getElementById('ap-metric');

    function drawBoard() {
      var m = metricSel.value, rows = board.slice().sort(function (a, b) { return (a[m] == null) - (b[m] == null) || b[m] - a[m]; }).reverse();
      Plotly.react('ch-board', [{ type: 'bar', orientation: 'h', y: rows.map(function (b) { return b.label; }), x: rows.map(function (b) { return b[m]; }),
        error_x: { type: 'data', array: rows.map(function (b) { return b[m + ' sd'] || 0; }), color: '#555', thickness: 1 },
        marker: { color: rows.map(function (b) { return b.cand === R.winner ? '#d4af37' : KIND[b.kind] || '#999'; }) },
        hovertemplate: '%{y}: %{x:.3f}<extra></extra>' }],
        lay({ title: { text: m + ' by candidate (mean ± SD over outer folds; gold = selected)', font: { size: 12 } }, margin: { l: 230, r: 15, t: 34, b: 40 } }), cfg);
      // per-fold strip plot
      var fm = R.fold_metrics || [], order = board.map(function (b) { return b.cand; });
      var traces = order.slice(0, 16).map(function (c, i) {
        var pts = fm.filter(function (x) { return x.cand === c; });
        return { type: 'box', name: labelOf[c], y: pts.map(function (x) { return x[m]; }), boxpoints: 'all', jitter: 0.4, pointpos: 0,
          marker: { color: c === R.winner ? '#d4af37' : (KIND[(board[i] || {}).kind] || '#999'), size: 5 }, line: { width: 1 },
          text: pts.map(function (x) { return 'repeat ' + (x.rep + 1) + ', fold ' + (x.fold + 1) + (x.algo ? ', ' + x.algo : ''); }), hovertemplate: '%{text}: %{y:.3f}<extra></extra>' };
      });
      Plotly.react('ch-folds', traces, lay({ title: { text: m + ' on every outer fold (top 16 candidates)', font: { size: 12 } }, showlegend: false,
        xaxis: { tickangle: -35, tickfont: { size: 9 } }, margin: { l: 50, r: 10, t: 34, b: 120 } }), cfg);
    }
    metricSel.addEventListener('change', drawBoard); drawBoard();

    // curves
    var cc = dg.candidate_curves || {}, sel = document.getElementById('ap-curvecands');
    Object.keys(cc).forEach(function (c, i) { var o = document.createElement('option'); o.value = c; o.textContent = labelOf[c] || c; o.selected = i < 3 || c === R.winner; sel.appendChild(o); });
    function drawCurves() {
      var picked = Array.prototype.filter.call(sel.options, function (o) { return o.selected; }).map(function (o) { return o.value; });
      var roc = [{ x: [0, 1], y: [0, 1], mode: 'lines', line: { dash: 'dot', color: '#aaa' }, showlegend: false, hoverinfo: 'skip' }], pr = [], rate = [{ x: [0, 100], y: [0, 100], mode: 'lines', line: { dash: 'dot', color: '#aaa' }, showlegend: false, hoverinfo: 'skip' }];
      picked.forEach(function (c, i) {
        var v = cc[c], col = PAL[i % PAL.length], w = c === R.winner ? 3 : 1.6, nm = labelOf[c] || c;
        roc.push({ x: v.roc.fpr, y: v.roc.tpr, mode: 'lines', name: nm, line: { color: col, width: w } });
        pr.push({ x: v.pr.recall, y: v.pr.precision, mode: 'lines', name: nm, line: { color: col, width: w }, showlegend: false });
        rate.push({ x: v.rate.area.map(function (a) { return 100 * a; }), y: v.rate.captured.map(function (a) { return 100 * a; }), mode: 'lines', name: nm + ' (AUC ' + v.rate.auc.toFixed(2) + ')', line: { color: col, width: w }, showlegend: false });
      });
      if (dg.success_rate) rate.push({ x: dg.success_rate.area.map(function (a) { return 100 * a; }), y: dg.success_rate.captured.map(function (a) { return 100 * a; }), mode: 'lines', name: 'Success rate (final model)', line: { color: '#000', dash: 'dash', width: 1.5 } });
      Plotly.react('ch-roc', roc, lay({ title: { text: 'ROC (out-of-fold)', font: { size: 12 } }, xaxis: { title: 'False positive rate', gridcolor: '#eee' }, yaxis: { title: 'True positive rate', gridcolor: '#eee' } }), cfg);
      Plotly.react('ch-pr', pr, lay({ title: { text: 'Precision-recall (out-of-fold)', font: { size: 12 } }, xaxis: { title: 'Recall', gridcolor: '#eee' }, yaxis: { title: 'Precision', gridcolor: '#eee', range: [0, 1.02] } }), cfg);
      Plotly.react('ch-rate', rate, lay({ title: { text: 'Prediction-rate curves', font: { size: 12 } }, xaxis: { title: '% of area classified prospective', gridcolor: '#eee' }, yaxis: { title: '% of held-out positives captured', gridcolor: '#eee' } }), cfg);
    }
    sel.addEventListener('change', drawCurves); drawCurves();

    // convergence
    var conv = dg.convergence || {}, ct = Object.keys(conv).map(function (k, i) {
      return { y: conv[k].mean, x: conv[k].mean.map(function (_, j) { return j + 1; }), mode: 'lines', name: k, line: { color: PAL[i + 1], width: 2 } };
    });
    Plotly.newPlot('ch-conv', ct, lay({ xaxis: { title: 'Evaluation', gridcolor: '#eee' }, yaxis: { title: 'Best inner fitness', gridcolor: '#eee' } }), cfg);

    // overfitting: train vs out-of-fold
    var gb = board.filter(function (b) { return b['train PR-AUC'] != null; });
    Plotly.newPlot('ch-gap', [
      { type: 'scatter', mode: 'markers', x: gb.map(function (b) { return b['PR-AUC']; }), y: gb.map(function (b) { return b['train PR-AUC']; }), text: gb.map(function (b) { return b.label.replace(' (untuned)', '').replace('-tuned search', '*'); }),
        textposition: 'top center', textfont: { size: 8 }, marker: { size: 9, color: gb.map(function (b) { return KIND[b.kind] || '#999'; }) }, name: 'train vs test', hovertemplate: '%{text}: test %{x:.3f}, train %{y:.3f}<extra></extra>' },
      { type: 'scatter', mode: 'markers', x: gb.filter(function (b) { return b.kind === 'opt' || b.kind === 'tuned'; }).map(function (b) { return b['PR-AUC']; }), y: gb.filter(function (b) { return b.kind === 'opt' || b.kind === 'tuned'; }).map(function (b) { return b.inner; }),
        marker: { symbol: 'diamond-open', size: 11, color: '#d62728' }, name: 'inner score (tuned)' },
      { x: [0, 1], y: [0, 1], mode: 'lines', line: { dash: 'dot', color: '#aaa' }, showlegend: false, hoverinfo: 'skip' }],
      lay({ xaxis: { title: 'Out-of-fold PR-AUC', gridcolor: '#eee' }, yaxis: { title: 'Training / inner PR-AUC', gridcolor: '#eee' } }), cfg);

    // dynamic search
    var ac = dg.algorithm_choice || {}, ak = Object.keys(ac).sort(function (a, b) { return ac[b] - ac[a]; });
    Plotly.newPlot('ch-algos', [{ type: 'bar', x: ak, y: ak.map(function (k) { return ac[k]; }), marker: { color: '#1f77b4' } }],
      lay({ title: { text: 'Algorithms chosen by the searches', font: { size: 12 } }, yaxis: { title: 'Tuned models', gridcolor: '#eee' }, xaxis: { tickangle: -35 } }), cfg);
    var lf = dg.layer_selection || {}, lk = Object.keys(lf).sort(function (a, b) { return lf[b] - lf[a]; });
    Plotly.newPlot('ch-layers', [{ type: 'bar', x: lk, y: lk.map(function (k) { return 100 * lf[k]; }), marker: { color: '#2ca02c' } }],
      lay({ title: { text: 'Input layers kept (% of tuned models)', font: { size: 12 } }, xaxis: { tickangle: -60, tickfont: { size: 9 } }, margin: { l: 45, r: 10, t: 34, b: 95 } }), cfg);
    var is = dg.input_sets || {};
    Plotly.newPlot('ch-inputs', [{ type: 'pie', labels: Object.keys(is), values: Object.keys(is).map(function (k) { return is[k]; }), hole: 0.45,
      marker: { colors: ['#1f77b4', '#ff7f0e', '#2ca02c'] }, textinfo: 'label+value' }],
      lay({ title: { text: 'Input sets chosen (WofE features used in ' + (dg.wofe_used || 0) + ' models)', font: { size: 12 } }, showlegend: false }), cfg);

    // importance
    var imp = ((dg.importance || {}).rows || []).slice(0, 20).reverse();
    if (imp.length) Plotly.newPlot('ch-imp', [{ type: 'bar', orientation: 'h', y: imp.map(function (r) { return r.feature; }), x: imp.map(function (r) { return r.mean_drop; }),
      error_x: { type: 'data', array: imp.map(function (r) { return r.sd; }), thickness: 1 }, marker: { color: imp.map(function (r) { return r.mean_drop > 0 ? '#1f77b4' : '#bbb'; }) } }],
      lay({ title: { text: 'Drop in test PR-AUC when shuffled (' + (dg.importance.algo || '') + ')', font: { size: 12 } }, margin: { l: 170, r: 15, t: 34, b: 40 } }), cfg);

    // response curves
    var rc = dg.response || {}, rk = Object.keys(rc), rt = [], rl = lay({ showlegend: false, margin: { l: 40, r: 10, t: 30, b: 30 }, title: { text: 'Mean final percentile across each layer\'s range', font: { size: 12 } } });
    var cols = 2, rows = Math.ceil(rk.length / cols);
    rl.grid = { rows: rows, columns: cols, pattern: 'independent', ygap: 0.45 };
    rk.forEach(function (k, i) {
      var ax = i === 0 ? '' : String(i + 1);
      rt.push({ x: rc[k].x, y: rc[k].mean_pct, mode: 'lines', line: { color: '#a50026', width: 2 }, xaxis: 'x' + ax, yaxis: 'y' + ax, name: k, hovertemplate: k + ' %{x:.3g}: %{y:.2f}<extra></extra>' });
      rl['xaxis' + ax] = { title: { text: k, font: { size: 10 }, standoff: 2 }, tickfont: { size: 8 }, gridcolor: '#eee' };
      rl['yaxis' + ax] = { range: [0, 1], tickfont: { size: 8 }, gridcolor: '#eee' };
    });
    if (rk.length) Plotly.newPlot('ch-resp', rt, rl, cfg);

    // WofE contact buffers
    var cb = dg.contact_buffers || [];
    if (cb.length) Plotly.newPlot('ch-contacts', [
      { x: cb.map(function (r) { return r.buffer_m; }), y: cb.map(function (r) { return r.C; }), mode: 'lines+markers', name: 'Contrast C', line: { color: '#7a0177' } },
      { x: cb.map(function (r) { return r.buffer_m; }), y: cb.map(function (r) { return r.studC; }), mode: 'lines+markers', name: 'Studentised C', line: { color: '#1f77b4', dash: 'dash' }, yaxis: 'y2' }],
      lay({ title: { text: 'WofE contrast vs contact buffer', font: { size: 12 } }, xaxis: { type: 'log', title: 'Buffer (m)', gridcolor: '#eee' }, yaxis: { title: 'C', gridcolor: '#eee' },
        yaxis2: { title: 'Studentised C', overlaying: 'y', side: 'right' } }), cfg);
  });
})();
