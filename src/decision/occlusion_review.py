"""Bounded facing-side evidence for a stationary shot. Never populate direct tracks."""
from math import isfinite
from time import perf_counter

from src.decision.attack_strategy import resolve_attack_range
from src.decision.v09 import command


class OcclusionReview:
    def __init__(self, cfg, probe, policy, tolerance):
        for key in ('budget_ms', 'pad_px', 'match_px', 'max_gap_sec', 'clear_sec'):
            v = cfg.get(key)
            if type(v) not in (int, float) or not isfinite(v) or v <= 0:
                raise ValueError(f'Invalid occlusion_review.{key}')
        if type(cfg.get('candidate_limit')) is not int or cfg['candidate_limit'] <= 0:
            raise ValueError('Invalid occlusion_review.candidate_limit')
        if cfg['clear_sec'] <= cfg['max_gap_sec'] or cfg['budget_ms'] >= policy.cfg.grace*1000:
            raise ValueError('Invalid occlusion_review timing')
        self.cfg, self.probe, self.policy, self.tolerance = cfg, probe, policy, tolerance
        self.last = None
        self.consumed = False
        self.last_cast = float('-inf')

    def sent(self, row, at):
        self.last_cast = at
        if row.get('inference', {}).get('evidence') == 'occluded':
            self.consumed = True

    def step(self, row, frame, captured, offset, clock, *, reserve=0.):
        c, p = self.cfg, self.policy
        ref, side = row.get('platform'), row.get('facing')
        if (frame is None or not ref or side not in ('left', 'right') or not row.get('position')
                or row.get('phase') != 'combat' or row.get('camera', {}).get('view') not in ('stable', 'shift')
                or row.get('reason') not in ('explore', 'empty', 'await_spawn', 'edge_guard', 'narrow_support')
                or any(row.get(k) for k in ('supply', 'hungry', 'travel', 'combat_lock', 'head_only',
                                            'camera_rebuilding', 'edge_reached'))
                or row.get('action') == 'attack' or row.get('inference', {}).get('adopted')
                or row.get('atlas', {}).get('status', 'ok') != 'ok'):
            self.last = None
            return
        if self.last and captured-self.last[0] > c['clear_sec']:
            self.last = None
        if self.last is None and captured-self.last_cast > c['clear_sec']:
            self.consumed = False
        if not self.consumed and captured-self.last_cast <= c['clear_sec']:
            return
        age = clock()-captured
        if age < 0 or age+c['budget_ms']/1000 >= p.cfg.grace:
            return
        if age + c['budget_ms']/1000 + reserve >= p.cfg.grace:
            row['occlusion_review'] = dict(reject='travel_budget', reserve_ms=round(reserve*1000, 2))
            return
        attack_range = resolve_attack_range(p)
        x, y = row['position']
        end = x + (-1 if side == 'left' else 1)*attack_range.reach
        pad, feet = c['pad_px'], ref['feet']
        roi = (min(x,end)-pad, feet-2*pad, max(x,end)+pad, feet+pad)
        start = perf_counter()
        hits = self.probe.match_occluded(frame, roi=roi, budget_ms=c['budget_ms'],
                                         candidate_limit=c['candidate_limit'])
        elapsed = (perf_counter()-start)*1000
        trace = row['occlusion_review'] = dict(ms=round(elapsed, 2), hits=len(hits))
        if elapsed > c['budget_ms'] or clock()-captured >= p.cfg.grace:
            trace['reject'] = 'budget'
            self.last = None
            return
        origin_offset = getattr(p, 'origin_offset', attack_range.origin_offset)
        options = []
        for h in hits:
            l, t, r, b = h['box']
            tx, ty = (l+r)/2, (t+b)/2
            dx, dy = tx-x, ty-y+origin_offset
            if (not ref['left'] < tx < ref['right'] or abs(b-feet) > self.tolerance
                    or (dx < 0) != (side == 'left')
                    or not attack_range.in_horizontal(dx, pad=pad)
                    or not attack_range.allows_floor(feet, b)
                    or not attack_range.contains(dx, dy)):
                continue
            wx, wy = tx-offset[0], ty-offset[1]
            if getattr(p, 'surface', None) and p.surface.classify(wx-dx, wy-dy, wx, wy, p.terrain['clearance_px'], 0) != 'normal':
                continue
            if getattr(p, 'terrain', None) and p.feedback.near(h['species'], wx, b-offset[1]):
                continue
            options.append((abs(dx), h, tx, ty, dx, dy, wx, b-offset[1]))
        if not options:
            return
        _, hit, tx, ty, dx, dy, wx, foot = min(options, key=lambda a: a[0])
        species = hit['species']
        trace.update(box=hit['box'], species=species, score=round(hit['raw_score'], 3))
        prev = self.last
        self.last = (captured, side, species, wx, foot)
        if (not attack_range.in_horizontal(dx) or self.consumed or not prev or not 0 < captured-prev[0] <= c['max_gap_sec']
                or prev[1:3] != (side, species) or abs(prev[3]-wx) > c['match_px']
                or abs(prev[4]-foot) > self.tolerance):
            return
        row.update(command('attack', 'local_attack', side), stationary=True, combat_lock=True,
                   eligible=True, target_species=species, target_dx=dx, target_dy=dy)
        row['inference'].update(adopted=True, evidence='occluded', target_track_id=None,
                                target_species=species, target_pos=[tx, ty], target_dx=dx, target_dy=dy)
        trace['confirmed'] = True
