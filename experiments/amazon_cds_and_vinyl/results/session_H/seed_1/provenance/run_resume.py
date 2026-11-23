"""Supervise the explicitly requested checkpoint continuation, not a fresh fit."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import run_assigned as base

R = base.ROOT
SOURCE = R / 'attempts/attempt-01/recbole_ckpt/SASRec-Nov-16-2026_06-09-23.pth'

def main():
    with (R / 'runner.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads(base.STATUS.read_text())
        if old['state'] == 'completed':
            return
        state = dict(old, state='prepared', attempt=3, continuation=True,
                     started_utc=base.now(), runner_pid=os.getpid(), child_pid=None,
                     resume_checkpoint=str(SOURCE), resume_from_epoch=20,
                     previous_attempts=['interrupted', 'interrupted'])
        state.pop('termination_cause', None)
        state.pop('interruption_detected_utc', None)
        state.pop('finished_utc', None)
        state['last_completed_epoch'] = 19
        original_save = base.save
        def save(s):
            progress = R / 'resume-progress.json'
            if progress.exists():
                s['last_completed_epoch'] = json.loads(progress.read_text())['last_completed_epoch']
            s['final_test_csv_available'] = base.RESULT.exists()
            s['topk_available'] = (base.RUN / 'topk.csv').exists()
            original_save(s)
            session = Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_H/training-status.json')
            value = {'session': 'H', 'dataset': 'amazon_cds_and_vinyl', 'runs': {'SASRec': s},
                     'completed_backbones': int(s['state'] == 'completed')}
            tmp = session.with_suffix('.tmp')
            tmp.write_text(json.dumps(value, indent=2) + '\n')
            tmp.replace(session)
        base.save = save
        base.ENV['H_RESUME_CHECKPOINT'] = str(SOURCE)
        save(state)
        try:
            base.verify_inputs()
            assert base.sha(base.RUN / 'train_edited.csv') == state['train_edited_sha256']
            plan = {'source': str(SOURCE), 'sha256': base.sha(SOURCE), 'checkpoint_epoch': 19,
                    'next_epoch': 20, 'optimizer_restore': True, 'cur_step_restore': True,
                    'rng_state_available': False, 'original_fixed_code_unchanged': True,
                    'latest_snapshot_frequency': 'every completed epoch; after early-stopping update on validation epochs'}
            (R / 'resume-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
            subprocess.run([str(base.PY), str(R / 'refresh_resumed_results.py')], check=True)
            cmd = [str(base.PY), str(R / 'resume_backbone.py'), '--data', str(base.DATA),
                   '--run', str(base.RUN), '--backbone', 'SASRec', '--seed', '1', '--topk', '50',
                   '--config', str(base.CODE / 'config/sasrec.yaml'), '--device', 'cpu',
                   '--epochs', '300', '--eval_step', '5', '--stopping_step', '4']
            rc = base.execute(cmd, 'training', state)
            if rc:
                state.update(state='failed', failed_stage='training', finished_utc=base.now())
            else:
                cmd = [str(base.PY), str(base.CODE / 'src/evaluate.py'), '--data', str(base.DATA),
                       '--run', str(base.RUN), '--results', str(base.RESULT), '--ks', '10', '20', '50']
                rc = base.execute(cmd, 'evaluation', state)
                state.update(state='completed' if rc == 0 else 'failed', finished_utc=base.now())
                if rc:
                    state['failed_stage'] = 'evaluation'
            base.verify_inputs()
        except BaseException as exc:
            traceback.print_exc()
            state.update(state='failed', error=repr(exc), finished_utc=base.now())
        save(state)
        if state['state'] != 'completed':
            (R / 'interruption-alert.json').write_text(json.dumps(state, indent=2) + '\n')
        try:
            subprocess.run([str(base.PY), str(R / 'refresh_resumed_results.py')], check=True)
            base.bundle()
        except Exception:
            traceback.print_exc()
        print(json.dumps(state, indent=2), flush=True)

if __name__ == '__main__':
    main()
