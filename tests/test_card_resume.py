"""Offline interruption tests. All sessions, device settings and art are synthetic."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import place_cards
from collage.assets import Asset
from collage.render import Renderer
from editor.executor import PlacementExecutor,atomic_json
from editor.plan import check_card_count,digest,studio_handoff
from editor.session import CardSession,CardPageVision,CapacityError,saved_session_receipt,validate_route


def read(path):return json.loads(path.read_text('utf8'))


CANVAS=[232,94,816,459]
SLOTS=[[447+260*(i%3),167+153*(i//3),236,133] for i in range(9)]
ADD=[520,530]


def selection(cx=640,cy=323.5):
    return {'center':[cx,cy],'outer_width':196.,'outer_height':136.,'angle':0.,
            'handles':{name:[cx+dx,cy+dy] for name,dx,dy in
                       [('duplicate',-98,-68),('delete',98,-68),('scale',-98,68),('rotate',98,68)]}}


class OfflinePage(CardPageVision):
    def __init__(self,profile,ocr_bundle):
        super().__init__(profile,ocr_bundle)
        self.set_reader=Mock()
        self.set_reader.set_number.side_effect=lambda f,r:int(f[0,0,1])+round((r[1]+15-341.5)/74.75)

    def check_new_card_templates(self):pass
    def match(self,frame,anchor):return True
    def current_page(self,f):return int(f[0,0,1]) if f[0,0,0]==1 else None
    def is_home(self,f):return self.current_page(f)==self.expected_set

    def new_slot(self,f,**kw):
        if not self.is_home(f):raise RuntimeError('wrong Set')
        i=int(f[0,0,2])
        if i==9:return None
        x,y,w,h=SLOTS[i]
        return {'index':i,'roi':SLOTS[i],'point':[x+w//2,y+h//2]}


class OfflineDevice:
    def __init__(self,assets):
        self.renderer=Renderer(assets,816,459);self.controller=Mock()
        self.controller.post_click.side_effect=self.navigate
        self.page=1;self.cards={1:[],2:[]};self.layers=None;self.selected=None
        self.events=[];self.hook=lambda event:None;self.count_delta=0

    def __enter__(self):return self
    def __exit__(self,*args):pass

    def event(self,action):
        self.events.append(action)
        self.hook(action)

    def navigate(self,x,y):
        if x==320:
            self.page+=round((y-341.5)/74.75);self.event('switch')
        elif [x,y]==[1175,588]:
            assert self.layers is not None
            self.cards[self.page].append(self.renderer.render(self.layers))
            self.layers=None;self.selected=None;self.event('save')
        else:
            assert self.layers is None and len(self.cards[self.page])<9
            self.layers=[];self.event('new')
        result=Mock();result.wait.return_value.succeeded=True;return result

    def screenshot(self):
        f=np.full((720,1280,3),120,np.uint8)
        if self.layers is None:
            f[0,0]=[1,self.page,len(self.cards[self.page])]
            for (x,y,w,h),image in zip(SLOTS,self.cards[self.page]):
                f[y:y+h,x:x+w]=np.uint8(cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)[:,:,::-1]*255)
        else:
            f[0,0]=[2,0,0]
            f[94:553,232:1048]=np.uint8(self.renderer.render(self.layers)[:,:,::-1]*255)
        return f

    settled=screenshot
    def recognized(self,f):return f[0,0,0]==2

    def perform(self,kind,points,duration):
        assert self.layers is not None
        if kind=='drag':
            dx,dy=np.subtract(points[2:],points[:2])
            self.selected=selection(*np.add(self.selected['center'],[dx,dy]));event='move'
        elif points==ADD:
            self.selected=selection();self.layers.append({});event='add'
        elif points==[1065,500]:
            self.selected=None;self.event('clear');return
        else:
            assert kind=='tap' and points==self.selected['handles']['duplicate']
            self.selected=selection(*np.add(self.selected['center'],13));self.layers.append({});event='copy'
        x,y=self.selected['center']
        self.layers[-1]={'asset_key':'ink','x':(x-232)/816,'y':(y-94)/459,'width':160/816,'angle':0}
        self.event(event)

    def count(self):
        assert self.layers is not None
        self.event('count')
        return len(self.layers)+self.count_delta,self.screenshot()


class CardResumeTests(unittest.TestCase):
    def setUp(self):
        stack=contextlib.ExitStack();self.addCleanup(stack.close)
        self.root=root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        (root/'data').mkdir()
        self.config=root/'device.json'
        settings={'account_label':'offline','address':'fixture','adb_path':sys.executable}
        atomic_json(self.config,settings)
        self.page=root/'data/card-session-profile.json'
        atomic_json(self.page,{'expected_set':1,'slots':SLOTS,'home_anchors':[{},{}],'plus_template':'fake',
                               'save_anchor':{},'save_point':[1175,588]})
        art=root/'ink';art.write_bytes(b'fixture')
        self.asset={'source':'ink','sha256':digest(art),'capacity':None,'kind':'stamp'}
        self.profile={'anchors':[],'canvas':CANVAS,'layer_limit':200,'asset_calibrations':{'ink':{
            'source_sha256':digest(art),'width_ratio':1.,'offset_per_width':[0,0],'default_selection':selection()}}}
        atomic_json(root/'data/editor-execution-profile.json',self.profile)
        rgba=np.ones((100,160,4),np.float32);rgba[:,:,:3]=[1,.25,0]
        assets={'ink':Asset('ink','ink','stamp',None,rgba,np.array([1,.25,0]),True,(160,100),(0,0,160,100),'fixture')}
        self.device=d=OfflineDevice(assets);d.settings=settings
        self.vision=vision=Mock()
        vision.is_blank.side_effect=lambda f:bool(np.all(f[94:553,232:1048]==255))
        vision.selection.side_effect=lambda f,*args:d.selected
        for module in ('editor.session','place_cards'):stack.enter_context(patch(module+'.ROOT',root))
        for module in ('editor.session','editor.executor'):stack.enter_context(patch(module+'.EditorVision',return_value=vision))
        stack.enter_context(patch('editor.session.CardPageVision',OfflinePage))
        self.connect=stack.enter_context(patch('place_cards.EditorDevice',return_value=d))
        stack.enter_context(patch('place_cards.assets_for_plan',return_value=assets))
        stack.enter_context(patch('editor.session.time.sleep'))
        stack.enter_context(patch.object(PlacementExecutor,'count',lambda e:d.count()))
        stack.enter_context(patch.object(PlacementExecutor,'add_from_inventory',lambda e,k,f:e.add_once('add_intent',ADD)))
        self.inventory=root/'inventory';self.inventory.write_bytes(b'stock')
        self.job='a'*32;self.studio=root/'outputs/studio'/self.job
        self.name='studio_'+self.job+'_001'
        self.session=root/'outputs/sessions'/self.name
        self.child=self.session/'card_000';self.stop=self.session/'STOP'

    def prepare(self,cards=1,layers=1):
        root=self.root;work=self.studio/'run_001';work.mkdir(parents=True)
        frames=[];plans=[]
        for i in range(cards):
            layout=work/f'{i}.json';preview=work/f'{i}.png';preview.write_bytes(b'preview')
            data={'account_label':'offline','studio_job':self.job,
                  'layers':[{'uid':f'L{j}','asset_key':'ink','x':.5+.2*j,'y':.5,'angle':0,'width':160/816} for j in range(layers)]}
            atomic_json(layout,data)
            plan={**data,'schema':'ournotes.execution-plan/1','canvas':CANVAS,'layer_limit':200,
                  'layout_file':str(layout),'layout_sha256':digest(layout),'inventory_file':str(self.inventory),
                  'inventory_sha256':digest(self.inventory),'assets':{'ink':self.asset},'stock_used':{'ink':layers}}
            frames.append({'layout':str(layout.relative_to(root)),'layout_sha256':digest(layout),
                           'validation':{'assets':plan['assets']},'preview':str(preview.relative_to(self.studio)),
                           'preview_sha256':digest(preview)})
            plans.append(plan)
        manifest=work/'manifest.json';device={'file':self.config.name}
        atomic_json(manifest,{'frames':frames,'device_config_sha256':digest(self.config),'device':device,
                              'profile_sha256':digest(root/'data/editor-execution-profile.json'),'inventory_sha256':digest(self.inventory)})
        approval={'indices':list(range(cards)),'manifest_sha256':digest(manifest),'sets':[1,2],'device':device,'profile':self.config.name}
        atomic_json(self.studio/'state.json',{'approval':approval,'status':'executing','execution_session':'outputs/sessions/'+self.name,
                'manifest_sha256':digest(manifest),'revision':1,'execution_attempted':True})
        with patch('place_cards.compile_layout',side_effect=[(p,None) for p in plans]),contextlib.redirect_stdout(io.StringIO()),\
                patch('sys.argv',['place_cards','prepare',*[p['layout_file'] for p in plans],
                                  '--inventory',str(self.inventory),'--name',self.name]):
            place_cards.main()

    def invoke(self,command='continue',*,error=None,extra=()):
        args=['place_cards',command,str(self.session),'--config',str(self.config),*extra]
        output=io.StringIO()
        with patch('sys.argv',args),contextlib.redirect_stdout(output),contextlib.redirect_stderr(io.StringIO()):
            if error:
                with self.assertRaises(SystemExit) as exc:place_cards.cli()
                self.assertEqual(exc.exception.code,1)
                failure=next(line for line in output.getvalue().splitlines() if line.startswith('STUDIO_FAILURE '))
                detail=json.loads(failure.split(' ',1)[1]);self.assertRegex(detail['message'],error)
                return detail
            place_cards.main()
        result=json.loads(output.getvalue().splitlines()[-1])
        self.assertTrue(result['returned_to_card_page'])
        return result

    def interrupt(self,action):
        def hook(event):
            if event==action:raise OSError('simulated lost acknowledgement')
        self.device.hook=hook
        failure=self.invoke('run',error='simulated')
        self.device.hook=lambda event:None
        return failure

    def test_confirmed_new_draft_and_uncertain_add_never_repeat_taps(self):
        self.prepare()
        self.assertEqual(self.interrupt('new')['phase'],'new_intent')
        self.invoke('resume',error='uncertain')
        def lose_add(event):
            if event=='add':raise OSError('lost Add')
        self.device.hook=lose_add
        self.assertEqual(self.invoke(error='lost Add')['action'],'add_intent')
        self.device.hook=lambda event:None
        result=self.invoke()
        self.assertEqual(result['saved_cards'],1)
        for event in ('new','add','save'):self.assertEqual(self.device.events.count(event),1)
        self.assertEqual(read(self.child/'state.json')['completed'][0]['recovery']['prior_phase'],'add_intent')

    def test_interrupted_copy_and_hard_exit_during_transform_reuse_the_same_layer(self):
        self.prepare(layers=2)
        self.assertEqual(self.interrupt('copy')['action'],'duplicate_intent')
        def lose_motion(event):
            if event=='move':raise OSError('lost gesture')
        self.device.hook=lose_motion
        self.assertEqual(self.invoke(error='lost gesture')['action'],'transform')
        self.device.hook=lambda event:None
        # Simulate process death without exception handling or a stop image.
        for folder in (self.session,self.child):
            state=read(folder/'state.json');state.update(status='running');state.pop('error',None)
            atomic_json(folder/'state.json',state)
        (self.child/'stopped.png').write_bytes(b'diagnostic only')
        self.assertEqual(self.invoke()['saved_cards'],1)
        done=read(self.child/'state.json')['completed']
        self.assertEqual([p['uid'] for p in done],['L0','L1'])
        self.assertEqual(done[-1]['recovery']['count'],2)
        for event in ('new','add','copy','save'):self.assertEqual(self.device.events.count(event),1)

    def test_mismatched_counter_or_stop_refuses_to_continue(self):
        self.prepare();self.interrupt('add')
        self.device.count_delta=1
        self.invoke(error='layer count')
        self.assertEqual(self.device.events.count('add'),1)
        self.stop.write_text('paused again')
        self.device.count_delta=0
        before=list(self.device.events)
        self.invoke(error='STOP',extra=('--stop-sha256','absent'))
        self.assertEqual(self.device.events,before)
        self.assertEqual(self.invoke(extra=('--stop-sha256',digest(self.stop)))['saved_cards'],1)
        self.assertEqual(self.device.events.count('add'),1)

    def test_save_ack_lost_on_home_settles_once_without_input(self):
        self.prepare();self.interrupt('save')
        events=list(self.device.events)
        self.assertEqual(self.invoke()['status'],'completed')
        self.assertEqual(self.device.events,events)
        proof=read(self.session/'state.json')['saved'][0]['reconciliation']
        self.assertEqual(proof['device_inputs_sent'],0)
        self.assertEqual(saved_session_receipt(self.root,self.session)['saved_cards'],1)

    def test_resume_preserves_saved_prefix_and_refuses_changed_slot(self):
        self.prepare(cards=2)
        record=CardSession.record_saved
        def pause_after_first(session,*args,**kwargs):
            saved=record(session,*args,**kwargs)
            self.stop.write_text('pause between cards')
            return saved
        with patch.object(CardSession,'record_saved',pause_after_first):
            self.invoke('run',error='STOP')
        self.assertEqual(read(self.session/'state.json')['index'],1)
        self.device.cards[1].append(self.device.cards[1][0].copy())
        permit=('--stop-sha256',digest(self.stop))
        self.invoke(extra=permit,error='占用|空位')
        self.assertEqual(self.device.events.count('new'),1)
        self.device.cards[1].pop()
        self.assertEqual(self.invoke(extra=permit)['saved_cards'],2)
        self.assertEqual([p['slot']['index'] for p in read(self.session/'state.json')['saved']],[0,1])
        for event in ('new','add','save'):self.assertEqual(self.device.events.count(event),2)

    def test_one_spare_for_two_cards_is_refused_before_new(self):
        self.prepare(cards=2)
        occupied=np.zeros((28,48,3),np.float32)
        self.device.cards={1:[occupied]*8,2:[occupied]*9}
        self.invoke('run',error='确认 1 个')
        self.assertFalse(set(self.device.events).intersection({'new','add','save'}))
        self.assertEqual(read(self.session/'state.json')['phase'],'insufficient')
