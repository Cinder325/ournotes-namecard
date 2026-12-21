"""Offline lifecycle regressions; never start HTTP, a child process or a device."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from editor.executor import atomic_json
from editor.plan import digest
from namecard_studio.engine import Jobs


def workspace_tempdir():
    base = ROOT/"outputs/test-workspaces"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="studio-lifecycle-", dir=base)


class StudioLifecycleTests(unittest.TestCase):
    def make_job(self, root, **fields):
        with patch('namecard_studio.engine.process_alive', return_value=False):
            jobs = Jobs(root)
        state = jobs.upload(io.BytesIO(b'local picture'), 13, 'picture.png')
        if fields:
            state = jobs.update(state['id'], **fields)
        return jobs, state['id']

    def test_dead_execution_preserves_scene_and_archives_only_matching_lock(self):
        with workspace_tempdir() as d, patch('subprocess.Popen') as proc:
            root = Path(d)
            session = root/'outputs/sessions/test-card'
            session.mkdir(parents=True)
            scene = session/'state.json'
            scene.write_bytes(b'{"inflight":{"phase":"transform"},"completed":0}')
            old_scene = scene.read_bytes()
            jobs, job = self.make_job(root, status='executing', owner_pid=111,
                worker_pid=222, execution_session='outputs/sessions/test-card',
                execution_attempted=True, approval={'receipt': 'keep'}, frames=[{'preview': 'keep.png'}])
            locks = root/'outputs/locks'
            locks.mkdir()
            matching = locks/'test.lock'
            payload = {'session': str(session.resolve()), 'pid': 222}
            atomic_json(matching, payload)
            other = locks/'other.lock'
            atomic_json(other, {'session': str(root/'other-session'), 'pid': 333})
            with patch('namecard_studio.engine.process_alive', return_value=False):
                restored = Jobs(root)
            state = restored.state(job)
            self.assertEqual(state['status'], 'interrupted')
            self.assertEqual(state['interrupted_from'], 'executing')
            self.assertTrue(state['execution_attempted'])
            self.assertEqual(state['approval'], {'receipt': 'keep'})
            self.assertEqual(state['frames'], [{'preview': 'keep.png'}])
            self.assertEqual(scene.read_bytes(), old_scene)
            self.assertFalse((session/'STOP').exists())
            self.assertFalse(matching.exists())
            self.assertTrue(other.is_file())
            archived = list((locks/'stale').glob('test_*.json'))
            self.assertEqual(len(archived), 1)
            self.assertEqual(json.loads(archived[0].read_text('utf8')), payload)
            self.assertIsNone(restored.active)
            proc.assert_not_called()

    def test_live_or_unqueryable_owner_is_never_declared_interrupted(self):
        for alive in (True, None):
            with self.subTest(alive=alive), workspace_tempdir() as d:
                root = Path(d)
                jobs, job = self.make_job(root, status='planning', owner_pid=111)
                before = (jobs.folder(job)/'state.json').read_bytes()
                with patch('namecard_studio.engine.process_alive', return_value=alive) as query:
                    Jobs(root)
                self.assertEqual((jobs.folder(job)/'state.json').read_bytes(), before)
                query.assert_called_once_with(111)

    def test_live_or_unqueryable_worker_preserves_execution_and_lock(self):
        for alive in (True, None):
            with self.subTest(alive=alive), workspace_tempdir() as d:
                root = Path(d)
                session = root/'outputs/sessions/in-progress'
                session.mkdir(parents=True)
                jobs, job = self.make_job(root, status='executing', owner_pid=111,
                    worker_pid=222, execution_session='outputs/sessions/in-progress')
                lock = root/'outputs/locks/editor.lock'
                lock.parent.mkdir()
                atomic_json(lock, {'session': str(session.resolve()), 'pid': 222})
                before = (jobs.folder(job)/'state.json').read_bytes()
                with patch('namecard_studio.engine.process_alive', side_effect=lambda pid: False if pid == 111 else alive):
                    Jobs(root)
                self.assertEqual((jobs.folder(job)/'state.json').read_bytes(), before)
                self.assertTrue(lock.is_file())

    def test_dead_planning_is_interrupted_once_without_restarting_work(self):
        with workspace_tempdir() as d, patch('subprocess.Popen') as proc:
            root = Path(d)
            jobs, job = self.make_job(root, status='planning', owner_pid=111, revision=2)
            with patch('namecard_studio.engine.process_alive', return_value=False):
                first = Jobs(root)
                before = (first.folder(job)/'state.json').read_bytes()
                second = Jobs(root)
            self.assertEqual(second.state(job)['status'], 'interrupted')
            self.assertEqual((second.folder(job)/'state.json').read_bytes(), before)
            self.assertIsNone(second.active)
            proc.assert_not_called()

    def test_fork_copies_only_source_and_keeps_interrupted_execution_unchanged(self):
        with workspace_tempdir() as d, patch('subprocess.Popen') as proc:
            jobs, old = self.make_job(Path(d), status='interrupted', revision=4,
                execution_attempted=True, execution_session='outputs/sessions/keep',
                approval={'receipt': 'keep'}, manifest='old.json')
            before = (jobs.folder(old)/'state.json').read_bytes()
            new = jobs.fork(old)
            self.assertNotEqual(new['id'], old)
            self.assertEqual(new['status'], 'uploaded')
            self.assertEqual(new['revision'], 0)
            self.assertEqual(new['parent_job'], old)
            self.assertEqual(new['parent_revision'], 4)
            self.assertNotIn('approval', new)
            self.assertNotIn('execution_attempted', new)
            self.assertNotIn('execution_session', new)
            self.assertEqual(new['source_sha256'], jobs.state(old)['source_sha256'])
            self.assertEqual((jobs.folder(new['id'])/new['source']).read_bytes(), b'local picture')
            self.assertEqual((jobs.folder(old)/'state.json').read_bytes(), before)
            self.assertIsNone(jobs.active)
            proc.assert_not_called()

    def test_fork_refuses_while_any_job_is_active(self):
        with workspace_tempdir() as d:
            jobs, job = self.make_job(Path(d))
            jobs.active = job
            with self.assertRaisesRegex(ValueError, '后台任务'):
                jobs.fork(job)
            self.assertEqual(len(list(jobs.store.glob('*/state.json'))), 1)

    def receipt_preview(self, root, capacity=None, frame_count=1):
        jobs, job = self.make_job(root)
        folder = jobs.folder(job)
        for sub in ('data', 'profiles', 'layouts'):
            (root/sub).mkdir(exist_ok=True)
        files = {
            'data/inventory.json': b'{}',
            'data/editor-execution-profile.json': b'{}',
            'data/catalog.json': b'catalog',
            'profiles/local.json': b'{}',
            'data/original.webp': b'original source bytes',
        }
        for name, content in files.items():
            (root/name).write_bytes(content)
        rows = []
        for index in range(frame_count):
            layout = root/f'layouts/{index}.json'
            preview = folder/f'preview{index}.png'
            layout.write_text('{}', encoding='utf8')
            preview.write_bytes(b'preview')
            rows.append({'layout': str(layout.relative_to(root)), 'layout_sha256': digest(layout),
                'preview': preview.name, 'preview_sha256': digest(preview),
                'validation': {'stock_used': {'text': 1}, 'assets': {'text': {
                    'source': 'data/original.webp', 'sha256': digest(root/'data/original.webp'),
                    'capacity': capacity}}}})
        manifest = {'frames': rows, 'device': {'file': 'local.json'},
            'inventory_file': 'data/inventory.json', 'inventory_sha256': digest(root/'data/inventory.json'),
            'profile_sha256': digest(root/'data/editor-execution-profile.json'),
            'device_config_sha256': digest(root/'profiles/local.json'),
            'supporting_files': {'data/catalog.json': digest(root/'data/catalog.json')}}
        atomic_json(folder/'manifest.json', manifest)
        sha = digest(folder/'manifest.json')
        jobs.update(job, status='preview_ready', manifest='manifest.json', manifest_sha256=sha)
        return jobs, job, sha

    def test_busy_studio_port_cannot_serve_two_versions(self):
        from studio import StudioServer
        with workspace_tempdir() as d:
            jobs=Jobs(d)
            with StudioServer(('127.0.0.1',0),jobs) as first:
                with self.assertRaises(OSError):
                    with StudioServer(first.server_address,jobs):pass
                with StudioServer(('127.0.0.1',0),jobs) as other:
                    self.assertNotEqual(first.server_port,other.server_port)

    def test_offline_frames_can_exceed_page_range_and_90(self):
        with workspace_tempdir() as d:
            root=Path(d)
            jobs,job,sha=self.receipt_preview(root,frame_count=91)
            target={'profile':'local.json','sets':[1,10]}
            with patch('namecard_studio.engine.ROOT',root),patch('subprocess.Popen') as proc:
                with self.assertRaisesRegex(ValueError,'90'):jobs.approve(job,sha,list(range(91)),target)
                with self.assertRaisesRegex(ValueError,'Set'):jobs.approve(job,sha,list(range(90)),dict(target,sets=[2,10]))
                result=jobs.approve(job,sha,list(range(90)),target)
                self.assertEqual(len(result['approval']['indices']),90)
                proc.assert_not_called()

    def test_resume_reuses_approved_session_requires_explicit_current_confirmation(self):
        with workspace_tempdir() as d:
            root=Path(d)
            jobs,job,sha=self.receipt_preview(root)
            target={'profile':'local.json','sets':[2,4]}
            with patch('namecard_studio.engine.ROOT',root),patch('threading.Thread') as thread:
                jobs.approve(job,sha,[0],target)
                running=jobs.execute(job,sha,[0],target)
                folder=root/running['execution_session'];child=folder/'card_000'
                child.mkdir(parents=True)
                atomic_json(folder/'session.json',{'studio_binding':{'sets':[2,4],'manifest_sha256':sha,
                    'device_config_sha256':digest(root/'profiles/local.json')},'jobs':['card_000']})
                atomic_json(folder/'state.json',dict(status='stopped',index=0,phase='placing',route=[[2,3]],saved=[]))
                atomic_json(child/'state.json',dict(completed=[{}]*18,inflight=dict(phase='transform')))
                jobs.stop(job);jobs.active=None
                jobs.update(job,status='stopped',execution_stage='prepared',session_sha256=digest(folder/'session.json'))
                restored=Jobs(root)
                self.assertIn(job,[s['id'] for s in restored.recoveries()])
                cp=restored.status(job)['checkpoint'];stamp=cp['updated']
                self.assertEqual((cp['saved'],cp['page'],cp['slot'],cp['layers'],cp['action']),(0,2,4,18,'transform'))
                for args in ((sha,[0],target,stamp-1),(sha,[0],dict(target,sets=[2,5]),stamp),
                             (sha,[],target,stamp),('wrong',[0],target,stamp)):
                    with self.assertRaises(ValueError):restored.resume(job,*args)
                thread.reset_mock()
                resumed=restored.resume(job,sha,[0],target,stamp)
                self.assertEqual(resumed['execution_session'],running['execution_session'])
                self.assertEqual(resumed['status'],'executing')
                self.assertEqual(thread.call_args.kwargs['args'][1].keywords['permit'],digest(folder/'STOP'))
                with self.assertRaises(ValueError):restored.resume(job,sha,[0],target,stamp)
                self.assertEqual(thread.call_count,1)

    def test_page_range_and_profile_locked_at_approval(self):
        with workspace_tempdir() as d:
            root=Path(d)
            jobs,job,sha=self.receipt_preview(root)
            with patch('namecard_studio.engine.ROOT',root),patch('subprocess.Popen') as proc:
                target={'profile':'local.json','sets':[3,8]}
                for pair in ([0,1],[4,3],[1,11],[True,2],[1.5,2],None):
                    with self.assertRaises(ValueError):jobs.approve(job,sha,[0],dict(target,sets=pair))
                with self.assertRaises(ValueError):jobs.approve(job,sha,[0],dict(target,profile='other.json'))
                self.assertEqual(jobs.approve(job,sha,[0],target)['approval']['sets'],[3,8])
                for changed in (None,dict(target,sets=[2,9]),dict(target,profile='other.json')):
                    with self.assertRaises(ValueError):jobs.execute(job,sha,[0],changed)
                proc.assert_not_called()

    def test_retry_only_on_proved_capacity_shortage(self):
        for uncertain in (False,True):
            with workspace_tempdir() as d:
                root=Path(d)
                jobs,job,sha=self.receipt_preview(root)
                with patch('namecard_studio.engine.ROOT',root),patch('subprocess.run') as prepare,patch('subprocess.Popen') as proc,patch('threading.Thread'):
                    target={'profile':'local.json','sets':[1,1]}
                    jobs.approve(job,sha,[0],target)
                    state=jobs.execute(job,sha,[0],target)
                    session=root/state['execution_session'];session.mkdir(parents=True)
                    atomic_json(session/'state.json',dict(index=0,status='stopped',phase='insufficient',saved=[]))
                    if uncertain:(session/'navigation.jsonl').touch()
                    prepare.return_value.returncode=0
                    proc.return_value.wait.return_value=1
                    proc.return_value.pid=123
                    proc.return_value.stdout=['STUDIO_FAILURE '+json.dumps(dict(type='CapacityError',message='no room'))]
                    with patch('namecard_studio.engine.logging.exception'):
                        jobs.worker(job,jobs.run_execution)
                    result=jobs.state(job)
                    self.assertEqual(result['execution_attempted'],uncertain)
                    if uncertain:
                        self.assertEqual(result['status'],'failed')
                        with self.assertRaises(ValueError):jobs.execute(job,sha,[0],target)
                    else:
                        self.assertIsNone(result['approval'])
                        self.assertEqual(result['status'],'preview_ready')
                        target['sets']=[1,3]
                        new=jobs.approve(job,sha,[0],target)
                        self.assertIsNone(new['error'])
                        retry=jobs.execute(job,sha,[0],target)
                        self.assertNotEqual(retry['execution_session'],state['execution_session'])

    def test_receipt_approval_is_idempotent_does_not_recompile_or_start_execution(self):
        with workspace_tempdir() as d:
            root = Path(d)
            jobs, job, sha = self.receipt_preview(root)
            with patch('namecard_studio.engine.ROOT', root), patch('namecard_studio.engine.compile_layout') as compile_, patch('subprocess.Popen') as proc:
                first = jobs.approve(job, sha, [0])
                second = jobs.approve(job, sha, [0])
            self.assertEqual(first, second)
            self.assertEqual(first['status'], 'approved')
            self.assertEqual(len(first['logs']), 2)
            self.assertNotIn('execution_attempted', first)
            self.assertIsNone(jobs.active)
            compile_.assert_not_called()
            proc.assert_not_called()

    def test_receipt_rejects_asset_or_supporting_file_changes(self):
        for name, message in (('data/original.webp', '素材原图'), ('data/catalog.json', '素材或使用规则')):
            with self.subTest(file=name), workspace_tempdir() as d:
                root = Path(d)
                jobs, job, sha = self.receipt_preview(root)
                (root/name).write_bytes(b'changed')
                with patch('namecard_studio.engine.ROOT', root), patch('namecard_studio.engine.compile_layout') as compile_:
                    with self.assertRaisesRegex(ValueError, message):
                        jobs.approve(job, sha, [0])
                compile_.assert_not_called()
                self.assertEqual(jobs.state(job)['status'], 'preview_ready')

    def test_receipt_checks_shared_finite_stock_across_selected_frames(self):
        with workspace_tempdir() as d:
            root = Path(d)
            jobs, job, sha = self.receipt_preview(root, capacity=1, frame_count=2)
            with patch('namecard_studio.engine.ROOT', root), patch('namecard_studio.engine.compile_layout') as compile_:
                with self.assertRaisesRegex(ValueError, 'Finite stock exceeded across cards'):
                    jobs.approve(job, sha, [0, 1])
                self.assertEqual(jobs.approve(job, sha, [0])['status'], 'approved')
            compile_.assert_not_called()


if __name__ == '__main__':
    unittest.main()
