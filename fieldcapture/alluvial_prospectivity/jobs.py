"""Background run manager: one modelling run at a time (queued), with progress, log and cancellation."""
from __future__ import annotations

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import ingest
from .engine import pipeline
from .engine.optimizers import Cancelled


class JobManager:
    def __init__(self, store, max_parallel_runs=1):
        self.store = store
        self.pool = ThreadPoolExecutor(max_parallel_runs, thread_name_prefix=f"{getattr(store, 'mode', 'ap')}-run")
        self.cancel_flags: dict[str, threading.Event] = {}
        self.lock = threading.Lock()
        self.registry = {}                  # app.extensions: lets a finished hard-rock run reach the tracing module

    def submit(self, proj: dict) -> dict:
        chk = ingest.check_project(proj)
        if not chk['ready']:
            raise ValueError('; '.join(chk['errors']))
        from . import selftest
        problems = selftest.preflight()
        if problems:
            raise ValueError('the installation is not ready -- ' + ' | '.join(problems))
        run = self.store.new_run(proj)
        ev = threading.Event()
        with self.lock:
            self.cancel_flags[run['id']] = ev
        self.pool.submit(self._run, proj, run, chk['epsg'], ev)
        return run

    def _finish_st(self, pid, rid, res, epsg, t0, log):
        """Summary of a Source-Pathway-Trap run: zones, follow-up sites, and how the best layer predicts held-out
        samples against inverse-distance interpolation (stated as measured: better, comparable or worse)."""
        L = res.get('layers') or []
        best = min(L, key=lambda x: x['cv']['rmse_log10']) if L else None
        summary = dict(zones=len(res.get('zones') or []), followup=len(res.get('followup') or []),
                       layers=[dict(name=x['name'], data_type=x['data_type'], model=x['chosen_label'],
                                    rmse=x['cv']['rmse_log10'], rmse_idw=x['idw']['rmse_log10'],
                                    p_idw=x['idw'].get('p_vs_model'), units_above=x['units_above'], units=x['units'])
                               for x in L],
                       best_layer=best['name'] if best else None, rmse=best['cv']['rmse_log10'] if best else None,
                       rmse_idw=best['idw']['rmse_log10'] if best else None,
                       prior=(res.get('prior') or {}).get('source'), validation=res.get('validation'),
                       bundle=(res.get('outputs') or {}).get('bundle'), minutes=round((time.time() - t0) / 60, 1), epsg=epsg)
        h = res.get('hybrid') or {}
        if h.get('cv'):
            summary['hybrid'] = dict(score=h['cv']['hybrid']['pooled'], data=h['cv']['data']['pooled'], idw=h['cv']['idw']['pooled'],
                                     verdict=h.get('verdict'), optimiser=h['final']['optimiser'], blocks=h['final']['blocks'],
                                     objective=h.get('objective'))
        elif h.get('skipped'):
            summary['hybrid'] = dict(skipped=h['skipped'])
        a = res.get('aggregator') or {}
        if a.get('class_area'):
            ca = a['class_area']
            summary['aggregator'] = dict(concordant_km2=round(ca.get('Concordant high', 0) + ca.get('Concordant medium-high', 0), 3),
                                         high_km2=ca.get('Concordant high'), occurrences=a.get('occurrences'),
                                         occ_concordant=a.get('occ_concordant'), halo_m=(a.get('halo') or {}).get('width'),
                                         heldout_ratio=(a.get('heldout') or {}).get('ratio'))
        elif a.get('skipped'):
            summary['aggregator'] = dict(skipped=a['skipped'])
        self.store.update_run(pid, rid, status='done', progress=1.0, stage='Finished', summary=summary,
                              finished=time.strftime('%Y-%m-%d %H:%M:%S'), stage_times=res.get('stage_times'))
        log(f'Finished in {summary["minutes"]} min: {summary["zones"]} source zone(s), {summary["followup"]} follow-up site(s).')

    def _send_to_st(self, pid, rid, run_now, log):
        """Hard-rock -> Source-Pathway-Trap, as the run's parameters ask. A failure here never fails the run."""
        ext = self.registry.get('source_pathway_trap')
        if not ext:
            log('Send to Source-Pathway-Trap: the tracing module is not mounted.'); return
        try:
            from . import transfer
            st, rep = transfer.hr_to_st(self.store, pid, rid, ext['store'], log=log)
            self.store.update_run(pid, rid, st_link=dict(pid=st['id'], name=st['name'], ready=rep['ready'],
                                                         errors=rep['errors']))
            if run_now:
                if rep['ready']:
                    r2 = ext['jobs'].submit(st)
                    self.store.update_run(pid, rid, st_link=dict(pid=st['id'], name=st['name'], ready=True, rid=r2['id']))
                    log(f'Source-Pathway-Trap run {r2["id"]} queued for "{st["name"]}".')
                else:
                    log('Source-Pathway-Trap run not started: ' + '; '.join(rep['errors']))
        except Exception as e:  # noqa: BLE001
            log(f'Send to Source-Pathway-Trap failed: {type(e).__name__}: {e}')

    def cancel(self, pid, rid):
        ev = self.cancel_flags.get(rid)
        if ev:
            ev.set()
            self.store.update_run(pid, rid, stage='Cancelling...')
            return True
        return False

    def is_active(self, rid):
        ev = self.cancel_flags.get(rid)
        return ev is not None and not ev.is_set()

    def _run(self, proj, run, epsg, ev):
        pid, rid = proj['id'], run['id']
        rdir = self.store.rdir(pid, rid)
        logf = open(rdir / 'log.txt', 'a', encoding='utf-8')
        last = [0.0, None]

        def log(*a):
            line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
            logf.write(line + '\n'); logf.flush()

        def progress(stage, frac, msg=None):
            now = time.time()
            if now - last[0] < 0.7 and frac < 1 and stage == last[1]:
                return
            last[0], last[1] = now, stage
            label = dict(stage_labels).get(stage, stage or '')
            self.store.update_run(pid, rid, progress=round(float(frac), 4), stage=label, stage_key=stage,
                                  detail=msg or '')
        mode = getattr(self.store, 'mode', 'alluvial')
        if mode == 'sourcetrap':
            from .sourcetrap import pipeline as engine
        else:
            engine = pipeline
        stage_labels = engine.STAGES_LABEL
        t0 = time.time()
        self.store.update_run(pid, rid, status='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
        log(f'Run {rid} for project "{proj["name"]}" (EPSG:{epsg}).')
        try:
            from . import catalog
            # defaults first, so a project saved by an older version still gets every parameter of its mode
            params = {**catalog.default_params(mode), **(run['params'] or {}), 'mode': mode}
            res = engine.run(rdir, run['layers'], params, epsg, self.store.pdir(pid), proj['name'],
                             progress=progress, log=log, cancel=ev.is_set, run_id=rid)
            if mode == 'sourcetrap':
                self._finish_st(pid, rid, res, epsg, t0, log)
                return
            win = next(r for r in res['leaderboard'] if r['cand'] == res['winner'])
            summary = dict(winner=res['winner'], winner_label=res['winner_label'], metric=res['selection_metric'],
                           pr_auc=win['PR-AUC'], roc_auc=win['ROC-AUC'], capture10=win['Capture@10%'],
                           candidates=len(res['leaderboard']), targets=res['outputs'].get('targets'),
                           bundle=res['outputs'].get('bundle'), minutes=round((time.time() - t0) / 60, 1), epsg=epsg,
                           algorithm=(res['finals'].get(res['winner'], {}).get('cfg') or {}).get('algo'))
            self.store.update_run(pid, rid, status='done', progress=1.0, stage='Finished', summary=summary,
                                  finished=time.strftime('%Y-%m-%d %H:%M:%S'), stage_times=res.get('stage_times'))
            log(f'Finished in {summary["minutes"]} min. Winner: {summary["winner_label"]}.')
            if mode == 'hardrock' and params.get('st_transfer') in ('transfer', 'transfer and run'):
                self._send_to_st(pid, rid, params['st_transfer'] == 'transfer and run', log)
        except Cancelled:
            self.store.update_run(pid, rid, status='cancelled', stage='Cancelled', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
            log('Cancelled by the user.')
        except Exception as e:
            from .selftest import explain
            log('ERROR: ' + ''.join(traceback.format_exception(e)))
            msg = explain(f'{type(e).__name__}: {e}')
            if msg != f'{type(e).__name__}: {e}':
                log('HOW TO FIX: ' + msg.split(' -- ', 1)[1])
            self.store.update_run(pid, rid, status='failed', stage='Failed', error=msg,
                                  finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        finally:
            logf.close()
            with self.lock:
                self.cancel_flags.pop(rid, None)
