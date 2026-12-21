import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from editor.executor import PlacementExecutor,atomic_json,duplicate_is_safe
from editor.device import EditorDevice
from editor.vision import EditorVision
from editor.session import CardPageVision,CardSession
from editor.plan import digest,validate_batch_stock
from collage.assets import Asset


class CardSessionTests(unittest.TestCase):
    def test_two_cards_are_created_saved_and_returned_in_order(self):
        self.run_two_cards(False)

    def test_save_that_stays_in_editor_returns_before_next_card(self):
        self.run_two_cards(True)

    def test_insufficient_batch_space_stops_before_creating_any_card(self):
        with self.assertRaisesRegex(RuntimeError,'no new card created'):self.run_two_cards(False,1)

    def test_bad_templates_stop_at_home_before_new_or_any_editor_input(self):
        with tempfile.TemporaryDirectory() as directory,patch('editor.session.ROOT',Path(directory)):
            root=Path(directory)
            def image(name,size):
                path=root/(name+'.png')
                path.write_bytes(cv2.imencode('.png',np.full(size,120,np.uint8))[1].tobytes())
                return str(path)
            tile=image('tile',(10,20));plus=image('plus',(27,27));handle=image('handle',(40,40))
            bad=root/'broken.png';bad.write_bytes(b'not a png')
            anchor={'file':tile,'roi':[10,10,20,10]}
            missing=str(root/'missing.png')
            for failure in ('home','plus_alt','save','handle','handle_size','toolbar_alt','panel','zoom','text','ready'):
                with self.subTest(failure=failure):
                    folder=root/failure;folder.mkdir();job=folder/'card';job.mkdir()
                    page={'home_anchors':[anchor,anchor],'plus_template':plus,'slots':[[0,0,236,133]],
                          'save_anchor':anchor,'save_point':[1175,588]}
                    handles={k:{'file':handle,'center_offset':[20,20]} for k in ('duplicate','delete','scale','rotate')}
                    profile={'canvas':[232,94,816,459],'handles':handles,'panel_anchor':anchor,'anchors':[anchor,anchor]}
                    transport={'anchors':[anchor,anchor]}
                    if failure=='home':page['home_anchors']=[anchor,dict(anchor,file=missing)]
                    if failure=='plus_alt':page['plus_alternatives']=[missing]
                    if failure=='save':page['save_anchor']=dict(anchor,file=plus)
                    if failure=='handle':del handles['scale']
                    if failure=='handle_size':handles['rotate']['file']=tile
                    if failure=='toolbar_alt':transport['anchors']=[anchor,dict(anchor,alternatives=[missing])]
                    if failure=='panel':profile['panel_anchor']=dict(anchor,file=str(bad))
                    if failure=='text':transport['stamp_text_anchors']=[anchor,dict(anchor,file=missing)]
                    if failure=='ready':
                        transport['anchors'].append({'file':image('fast_zoomminus',(30,30)),'roi':[764,24,30,30]})
                    kind='background' if failure in ('zoom','ready') else 'stamp'
                    plan={'assets':{'x':{'kind':kind,'category':2}},
                          'layers':[{'uid':'one','asset_key':'x','width':1.,'x':.5,'y':.5,'angle':90}]}
                    atomic_json(job/'plan.json',plan);atomic_json(job/'profile.json',profile)
                    key=job.relative_to(root).as_posix()
                    spec={'jobs':[key],'job_fingerprints':{key:{'plan':digest(job/'plan.json'),'profile':digest(job/'profile.json')}}}
                    atomic_json(folder/'session.json',spec)
                    s=object.__new__(CardSession);s.folder=folder;s.spec=spec;s.profile=page
                    s.device=Mock();s.device.settings={'editor_transport':transport};s.device.anchors=transport['anchors']
                    s.device.screenshot.return_value=np.zeros((720,1280,3),np.uint8)
                    s.vision=CardPageVision(page);s.wait_home=Mock(return_value=s.device.screenshot.return_value)
                    s.vision.new_slot=Mock(return_value={'index':0,'point':[100,100]})
                    s.validate_job=Mock(return_value=(plan,profile))
                    s.assets_for_plan=Mock(return_value={'x':Mock(kind=kind,rgba=np.ones((20,40,4)))})
                    if failure=='ready':
                        s.device.controller.post_click.side_effect=RuntimeError('mock New')
                        with self.assertRaisesRegex(RuntimeError,'mock New'):s.run()
                        s.device.controller.post_click.assert_called_once_with(100,100)
                        self.assertEqual(s.state['phase'],'new_intent')
                        continue
                    with self.assertRaisesRegex(ValueError,'template'):s.run()
                    self.assertEqual(s.state['phase'],'home')
                    s.device.controller.post_click.assert_not_called();s.device.perform.assert_not_called()
                    self.assertFalse((folder/'navigation.jsonl').exists())
                    if failure=='panel':
                        executor=PlacementExecutor(s.device,plan,s.assets_for_plan(plan),profile,job)
                        with self.assertRaisesRegex(ValueError,'layer-panel'):executor.run()
                        self.assertFalse((job/'state.json').exists())
                        s.device.perform.assert_not_called()

    def test_scan_before_creation_and_cross_page_save(self):
        self.run_two_cards(True,multi=True)

    def test_scan_rejects_insufficient_or_changed_grid(self):
        from editor.session import CapacityError,validate_route
        s=object.__new__(CardSession)
        s.sets=[2,4];s.state={};s.checkpoint=Mock();s.select_page=Mock(side_effect=lambda page:page)
        s.checked_slot=Mock(side_effect=lambda page:{2:None,3:{'index':8},4:{'index':7}}[page])
        self.assertEqual(s.scan_pages(3),[[3,8],[4,7],[4,8]])
        with self.assertRaises(CapacityError):s.scan_pages(4)
        for route in ([[3,8],[3,8]],[[3,8],[5,0]],[[3,1],[3,3]]):
            with self.assertRaises(RuntimeError):validate_route([2,4],dict(route=route,index=0,phase='home',saved=[]),2)
        s.device=Mock();s.vision=Mock();s.vision.new_slot.side_effect=[{'index':1},{'index':2}]
        with self.assertRaises(RuntimeError):CardSession.checked_slot(s,0)
        s.device.controller.post_click.assert_not_called()

    def test_navigation_refuses_wrong_label_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            s=object.__new__(CardSession);s.folder=Path(directory)
            s.vision=Mock();s.device=Mock()
            s.vision.current_page.return_value=2
            s.vision.set_reader.set_number.return_value=7
            with self.assertRaisesRegex(RuntimeError,'目标标签'):s.select_page(3)
            (s.folder/'STOP').touch()
            with self.assertRaisesRegex(RuntimeError,'STOP'):s.select_page(3)
            s.device.controller.post_click.assert_not_called()

    def run_two_cards(self,save_stays,slots=9,multi=False):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'session';folder.mkdir();jobs=[]
            source=root/'layout.json';source.write_text('{}');inv=root/'inventory.json';inv.write_text('{}')
            layer={'uid':'one','asset_key':'x','x':.5,'y':.5,'width':.1,'angle':0}
            for i in range(2):
                j=folder/f'card_{i:03d}';j.mkdir();jobs.append(j.relative_to(root).as_posix())
                plan={'account_label':'test','layout_file':str(source),'layout_sha256':digest(source),
                      'inventory_file':str(inv),'inventory_sha256':digest(inv),'assets':{},'layers':[layer]}
                atomic_json(j/'plan.json',plan);atomic_json(j/'profile.json',{'canvas':[232,94,816,459]})
            spec={'jobs':jobs,'job_fingerprints':{j:{'plan':digest(root/j/'plan.json'),'profile':digest(root/j/'profile.json')} for j in jobs}}
            atomic_json(folder/'session.json',spec)
            s=object.__new__(CardSession);s.folder=folder;s.spec=spec;s.profile={'save_point':[1175,588],'save_anchor':{},'slots':[[]]*slots}
            s.device=Mock();s.device.settings={'account_label':'test'}
            frame=np.full((720,1280,3),120,np.uint8);s.device.screenshot.return_value=frame;s.device.settled.return_value=frame
            s.device.recognized.return_value=True;s.vision=Mock();s.vision.is_home.return_value=True
            s.vision.match.return_value=True;s.vision.verify_saved.return_value={'ok':True}
            events=[];saved=[0];surface=['home']
            s.device.recognized.side_effect=lambda frame:surface[0]=='editor'
            if multi:
                s.sets=[7,8];s.vision.expected_set=7
                s.vision.current_page.side_effect=lambda frame:s.vision.expected_set
                s.vision.set_reader.set_number.side_effect=lambda frame,roi:8 if roi[1]>325 else 7
            def slot(f):
                index=saved[0]
                if multi:index=8 if s.vision.expected_set==7 else 0
                return {'index':index,'point':[825,387],'roi':[707,320,236,133]}
            s.vision.new_slot.side_effect=slot
            def click(x,y):
                if x==320 and multi:
                    result=Mock();result.wait.return_value.succeeded=True;return result
                events.append('save' if y==588 else ('exit' if [x,y]==[65,40] else 'new'))
                if y==588:saved[0]+=1;surface[0]='editor' if save_stays else 'home'
                elif [x,y]==[65,40]:surface[0]='home'
                else:surface[0]='editor'
                result=Mock();result.wait.return_value.succeeded=True;return result
            s.device.controller.post_click.side_effect=click
            rgba=np.ones((20,40,4),np.float32);rgba[:,:,:3]=[1,.5,0]
            asset=Asset('x','x','stamp',None,rgba,np.array([1,.5,0]),True,(40,20),(0,0,40,20),'none')
            s.assets_for_plan=lambda plan:{'x':asset}
            class FakeExecutor:
                def __init__(self,device,plan,assets,profile,job):
                    self.folder=job;self.state=None;self.vision=Mock();self.vision.selection.return_value=None
                def run(self,*a):
                    events.append('place');self.state={'status':'completed_unsaved','inflight':None,
                        'plan_sha256':digest(self.folder/'plan.json'),'completed':[{'uid':'one','asset_key':'x'}]}
                    self.checkpoint();return self.state
                def checkpoint(self):atomic_json(self.folder/'state.json',self.state)
                def count(self):return 1,frame
                def compare_prefix(self,*a):return {'rgb_mae':0}
            with patch('editor.session.ROOT',root),patch('editor.session.PlacementExecutor',FakeExecutor),patch('editor.session.EditorVision') as vision:
                vision.return_value.is_blank.return_value=True
                result=s.run()
            if multi:
                self.assertEqual(result['route'],[[7,8],[8,0]])
                self.assertEqual([r['slot']['set'] for r in result['saved']],[7,8])
            self.assertEqual(events,(['new','place','save','exit'] if save_stays else ['new','place','save'])*2)
            self.assertEqual(result['status'],'completed');self.assertEqual(result['index'],2)
            self.assertEqual(len(result['saved']),2);self.assertTrue((folder/'final_home.png').exists())
            self.assertEqual(json.loads((root/jobs[1]/'state.json').read_text())['status'],'saved_verified')

    def test_toolbar_overlap_cannot_be_clicked_as_duplicate(self):
        self.assertFalse(duplicate_is_safe({'handles':{'duplicate':[424,23]}}))
        self.assertFalse(duplicate_is_safe(None))
        self.assertTrue(duplicate_is_safe({'handles':{'duplicate':[460,200]}}))
        device=object.__new__(EditorDevice);device.screenshot=Mock(return_value=np.zeros((720,1280,3),np.uint8))
        device.recognized=Mock(return_value=True);device.controller=Mock()
        with self.assertRaisesRegex(ValueError,'excluded'):device.perform('tap',[424,23])
        device.controller.post_click.assert_not_called()

    def test_finite_inventory_is_shared_by_all_saved_cards(self):
        def p(n,cap):return {'stock_used':{'x':n},'assets':{'x':{'capacity':cap}}}
        with self.assertRaisesRegex(ValueError,'across cards'):validate_batch_stock([p(2,3),p(2,3)])
        self.assertEqual(validate_batch_stock([p(200,None),p(200,None)]),{'x':400})
        with self.assertRaisesRegex(ValueError,'Inconsistent'):validate_batch_stock([p(1,3),p(1,4)])

    def test_two_hidden_handles_need_rigid_translation_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            v,f,hint=self.make_partial_fixture(directory)
            f[285:325,636:676]=120
            self.assertIsNone(v.selection(f,hint))
            hint['source']='measured_before_translation'
            read=v.selection(f,hint);self.assertIsNotNone(read)
            self.assertEqual(set(read['inferred_handles']),{'scale','delete'})
            self.assertIn('prior size/angle retained',read['evidence'])
            hint['handles']['duplicate'][0]+=7
            self.assertIsNone(v.selection(f,hint))

    def test_second_row_square_padding_is_kept_in_template_search(self):
        rng=np.random.default_rng(21)
        template=rng.integers(0,255,(103,103,3),np.uint8)
        f=np.full((720,1280,3),100,np.uint8);f[584:687,526:629]=template
        t=cv2.GaussianBlur(template.astype(np.float32),(3,3),.7)
        e=object.__new__(PlacementExecutor);e.matcher=Mock()
        e.matcher.variants=[('wanted',t,np.ones((103,103),np.uint8))]
        e.matcher.identify.return_value={'asset_key':'wanted'}
        e.plan={'assets':{'wanted':{'category':2}}}
        hit=e.locate_stamp('wanted',f)
        self.assertIsNotNone(hit);np.testing.assert_allclose(hit['center'],[577.5,635.5],atol=1)

    def make_partial_fixture(self,directory):
        rng=np.random.default_rng(45);profile={'handles':{}};templates={}
        for name in ('duplicate','delete','scale','rotate'):
            t=rng.integers(30,240,(40,40,3),np.uint8);templates[name]=t
            path=Path(directory)/(name+'.png');ok,b=cv2.imencode('.png',t);self.assertTrue(ok);path.write_bytes(b.tobytes())
            profile['handles'][name]={'file':str(path),'center_offset':[20,20],'threshold':.95}
        points={'duplicate':[507,528],'delete':[656,305],'rotate':[840,427],'scale':[691,650]}
        f=np.full((720,1280,3),120,np.uint8)
        for name,(x,y) in points.items():
            if name!='scale':f[y-20:y+20,x-20:x+20]=templates[name]
        return EditorVision(profile),f,{'handles':points}

    def test_hidden_corner_requires_prior_prediction_and_three_matching_corners(self):
        with tempfile.TemporaryDirectory() as directory:
            v,f,hint=self.make_partial_fixture(directory)
            self.assertIsNone(v.selection(f))
            read=v.selection(f,hint);self.assertIsNotNone(read)
            self.assertEqual(read['inferred_handle'],'scale')
            np.testing.assert_allclose(read['handles']['scale'],[691,650],atol=.01)
            bad={'handles':{k:[x+20,y] for k,(x,y) in hint['handles'].items()}}
            self.assertIsNone(v.selection(f,bad))
            f[285:325,636:676]=120
            self.assertIsNone(v.selection(f,hint))

    def transform_fixture(self,folder,cropped=False):
        e=object.__new__(PlacementExecutor);e.folder=folder
        e.profile={'canvas':[232,94,816,459],'crop_only_evidence':cropped}
        e.calibrations={'x':{'source_sha256':'abc','width_ratio':1.,'offset_per_width':[0.,0.]}}
        selection={'center':[640.,323.5],'outer_width':136.,'angle':0.}
        actual=e.read_pose('x',selection)
        e.plan={'assets':{'x':{'sha256':'abc'}},'layers':[{'uid':'test','asset_key':'x',**actual}]}
        atomic_json(folder/'plan.json',e.plan)
        frame=np.full((720,1280,3),120,np.uint8)
        reference=frame[94:553,232:1048] if cropped else frame
        for name,im in [('stopped',reference),('review',reference),('mask',np.full((459,816),255,np.uint8))]:
            (folder/(name+'.png')).write_bytes(cv2.imencode('.png',im)[1].tobytes())
        review={'uid':'test','screenshot':'review.png','mask':'mask.png'}
        if cropped:review.update(live_layer_count=1,actual_selection=selection)
        else:review.update(count=1,actual=actual)
        pending={'uid':'test','index':0,'phase':'transform'}
        atomic_json(folder/'state.json',{'plan_sha256':digest(folder/'plan.json'),'inflight':pending,
                    'completed':[],'status':'stopped','error':'original failure','transform_review':review})
        e.device=Mock();e.device.settings={};e.device.screenshot.return_value=frame
        e.count=Mock(return_value=(1,frame));e.vision=Mock();e.selected=Mock(return_value=selection)
        e.transform=Mock(return_value=(frame,actual));e.add_from_inventory=Mock();e.act=Mock(return_value=frame)
        e.compare_prefix=Mock(return_value={})
        e.assets={'x':Asset('x','x','stamp',None,np.ones((20,40,4),np.float32),np.ones(3),True,(40,20),(0,0,40,20),'none')}
        return e

    def test_recovery_failure_preserves_transform_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);e=self.transform_fixture(folder)
            e.selected.side_effect=RuntimeError('hidden')
            with self.assertRaisesRegex(RuntimeError,'hidden'):e.run(True,True)
            stopped=json.loads((folder/'state.json').read_text())
            self.assertEqual(stopped['inflight']['phase'],'transform')

    def test_unreviewed_or_mismatched_transform_never_uses_stopped_image(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);e=self.transform_fixture(folder)
            original=(folder/'state.json').read_bytes()
            for change in ('absent','uid','index','count','pose','stopped','mask','empty_mask','hash'):
                with self.subTest(change=change):
                    state=json.loads(original);review=state['transform_review']
                    if change=='absent':del state['transform_review']
                    if change=='uid':review['uid']='other'
                    if change=='index':state['inflight']['index']=1
                    if change=='count':review['count']=2
                    if change=='pose':del review['actual']
                    if change=='stopped':review['screenshot']='stopped.png'
                    if change=='mask':review['mask']='missing.png'
                    if change=='empty_mask':
                        review['mask']='empty.png'
                        (folder/'empty.png').write_bytes(cv2.imencode('.png',np.zeros((459,816),np.uint8))[1].tobytes())
                    if change=='hash':review['screenshot_sha256']='incorrect'
                    atomic_json(folder/'state.json',state)
                    with self.assertRaisesRegex(RuntimeError,'transform|Transform'):e.run(True,True)
                    e.count.assert_not_called();e.device.screenshot.assert_not_called()
                    e.add_from_inventory.assert_not_called();e.transform.assert_not_called();e.act.assert_not_called()

    def test_rejected_scene_never_becomes_the_next_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);e=self.transform_fixture(folder)
            original={name:digest(folder/name) for name in ('stopped.png','review.png','mask.png')}
            changed=np.zeros((720,1280,3),np.uint8)
            e.count.return_value=(1,changed);e.device.screenshot.return_value=changed
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError,'artwork differs'):e.run(True,True)
                self.assertEqual(original,{name:digest(folder/name) for name in original})
                self.assertEqual(e.state['prior_errors'][0],'original failure')
            e.count.return_value=(1,np.full_like(changed,120))
            e.selected.return_value['center']=[700.,323.5]
            with self.assertRaisesRegex(RuntimeError,'pose'):e.run(True,True)
            (folder/'review.png').write_bytes(cv2.imencode('.png',changed)[1].tobytes())
            with self.assertRaisesRegex(RuntimeError,'screenshot changed'):e.run(True,True)
            e.add_from_inventory.assert_not_called();e.transform.assert_not_called();e.act.assert_not_called()

    def test_reviewed_full_and_cropped_transform_resume_without_readding(self):
        for cropped in (False,True):
            with self.subTest(cropped=cropped),tempfile.TemporaryDirectory() as directory:
                folder=Path(directory);e=self.transform_fixture(folder,cropped)
                state=e.run(True,True)
                self.assertEqual(state['status'],'completed_unsaved')
                self.assertEqual([r['uid'] for r in state['completed']],['test'])
                review=state['completed_transform_reviews'][0]
                for field in ('screenshot','mask'):self.assertEqual(review[field+'_sha256'],digest(folder/review[field]))
                e.transform.assert_called_once();e.add_from_inventory.assert_not_called()
                e.act.assert_called_once_with('tap',[1065,500])

    def test_completed_prefix_resumes_without_transform_review_or_new_card_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);e=self.transform_fixture(folder)
            state=json.loads((folder/'state.json').read_text())
            state.pop('transform_review')
            state.update(inflight=None,completed=[{'uid':'test','asset_key':'x'}],last_screenshot='review.png')
            atomic_json(folder/'state.json',state)
            self.assertEqual(e.run(True)['status'],'completed_unsaved')
            e.vision.check_new_card_templates.assert_not_called()
            e.add_from_inventory.assert_not_called();e.transform.assert_not_called()

    def test_uncertain_save_is_not_clicked_again_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);atomic_json(folder/'session.json',{})
            atomic_json(folder/'state.json',{'session_sha256':digest(folder/'session.json'),'phase':'save_intent'})
            session=object.__new__(CardSession);session.folder=folder;session.spec={'jobs':[]};session.device=Mock()
            with self.assertRaisesRegex(RuntimeError,'uncertain'):session.run(True)
            session.device.controller.post_click.assert_not_called()

    def test_saved_thumbnail_check_rejects_changed_prior_card_and_wrong_art(self):
        profile={'slots':[[10,10,236,133],[260,10,236,133]],'home_anchors':[]}
        v=object.__new__(CardPageVision);v.profile=profile;v.is_home=Mock(return_value=True)
        before=np.full((720,1280,3),255,np.uint8);after=before.copy()
        expected=np.ones((459,816,3),np.float32);expected[160:300,250:560]=[1,.55,0]
        thumbnail=cv2.resize(expected,(236,133),interpolation=cv2.INTER_AREA)
        after[10:143,260:496]=np.uint8(thumbnail[:,:,::-1]*255)
        slot={'index':1,'roi':profile['slots'][1]}
        self.assertLess(v.verify_saved(before,after,slot,expected)['saved_thumbnail_mae'],.004)
        wrong=before.copy()
        with self.assertRaisesRegex(RuntimeError,'thumbnail differs'):v.verify_saved(before,wrong,slot,expected)
        after[35:100,35:210]=0
        with self.assertRaisesRegex(RuntimeError,'Existing card'):v.verify_saved(before,after,slot,expected)

    def test_saved_cards_can_reorder_but_every_old_card_is_preserved(self):
        slots=[[10,10,236,133],[260,10,236,133],[510,10,236,133]]
        v=object.__new__(CardPageVision);v.profile={'slots':slots};v.is_home=Mock(return_value=True)
        before=np.full((720,1280,3),255,np.uint8);after=before.copy()
        red=np.ones((133,236,3),np.uint8)*255;red[30:100,45:190]=[0,0,220]
        blue=np.ones_like(red)*255;blue[45:90,65:170]=[220,0,0]
        before[10:143,10:246]=red;before[10:143,260:496]=blue
        after[10:143,510:746]=red;after[10:143,260:496]=blue
        expected=np.ones((459,816,3),np.float32);expected[140:340,200:640]=[1,.6,0]
        after[10:143,10:246]=np.uint8(cv2.resize(expected,(236,133))[:,:,::-1]*255)
        proof=v.verify_saved(before,after,{'index':2},expected)
        self.assertEqual(proof['saved_index'],0)
        self.assertEqual([p['new_index'] for p in proof['old_card_assignment']],[2,1])

    def test_saving_waits_for_thumbnail_without_repeating_navigation(self):
        s=object.__new__(CardSession);s.vision=Mock();s.device=Mock()
        first=np.zeros((2,2,3),np.uint8);loaded=np.ones_like(first)
        s.device.screenshot.return_value=loaded
        s.vision.verify_saved.side_effect=[RuntimeError('thumbnail still loading'),{'ok':True}]
        with patch('editor.session.time.sleep'):
            frame,proof=s.wait_saved(first,{'index':0},None,first)
        np.testing.assert_array_equal(frame,loaded);self.assertTrue(proof['ok'])
        s.device.controller.post_click.assert_not_called()


if __name__=='__main__':unittest.main()
