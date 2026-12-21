"""Offline sequential new-namecard jobs with explicit save-and-return flow."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from device import load_settings
from editor.device import EditorDevice
from editor.session import CardSession,stop_signature
from editor.executor import atomic_json
from editor.plan import compile_layout,digest,validate_batch_stock,studio_handoff,check_card_count
from place_layout import assets_for_plan
from editor.locks import editor_lock

def failure_detail(exc,folder=None):
    import traceback
    source=None
    for entry in traceback.extract_tb(exc.__traceback__):
        path=Path(entry.filename).resolve()
        if ROOT in path.parents:
            source=f'{path.relative_to(ROOT).as_posix()}:{entry.lineno} {entry.name}'
    detail={'type':type(exc).__name__,'source':source,'message':str(exc)[:700]}
    if folder is not None and ROOT in folder.parents:
        try:
            state=json.loads((folder/'state.json').read_text('utf8'))
            i=state['index']
            detail.update(phase=state['phase'],saved=len(state['saved']))
            route=state.get('route',[])
            if i<len(route):detail.update(set=route[i][0],card=i+1)
            elif state.get('scan_set'):detail['set']=state['scan_set']
            if state['phase'] not in ('scanning','insufficient') and i>=0 and (not route or i<len(route)):
                detail['card']=i+1
                child=json.loads((folder/f'card_{i:03d}'/'state.json').read_text('utf8'))
                op=child.get('inflight') or {}
                if type(op.get('index')) is int:
                    detail.update(layer=op['index']+1,uid=op.get('uid'),action=op.get('phase'))
                else:detail['verified_layers']=len(child.get('completed',[]))
        except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError):pass
    return detail


def main():
    p=argparse.ArgumentParser(description='Create new cards sequentially, save each, return to original card page')
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('layouts',nargs='+',type=Path);a.add_argument('--inventory',required=True,type=Path)
    a.add_argument('--name',required=True);a.add_argument('--page-profile',type=Path,default=ROOT/'data/card-session-profile.json')
    for command in ('run','resume','continue','reconcile-saved'):
        a=sub.add_parser(command);a.add_argument('session',type=Path);a.add_argument('--config',required=True,type=Path)
        if command=='resume':a.add_argument('--recover-current',action='store_true')
        if command=='continue':
            a.add_argument('--stop-sha256',help='STOP digest at explicit user confirmation, or "absent" if none')
    args=p.parse_args()
    if args.command=='prepare':
        if not args.name.replace('_','').replace('-','').isalnum():p.error('Invalid name')
        check_card_count(len(args.layouts))
        profile=json.loads((ROOT/'data/editor-execution-profile.json').read_text(encoding='utf-8'))
        plans=[compile_layout(ROOT,l,args.inventory,profile)[0] for l in args.layouts]
        # Multiple cards coexist: finite inventory must cover the entire batch.
        validate_batch_stock(plans)
        pagepath=args.page_profile.resolve()
        if ROOT not in pagepath.parents:raise ValueError('Page profile must stay in project')
        binding=studio_handoff(ROOT,plans,args.name,pagepath)
        folder=ROOT/'outputs/sessions'/args.name;folder.mkdir(parents=True,exist_ok=False);jobs=[]
        for i,plan in enumerate(plans):
            job=folder/f'card_{i:03d}';job.mkdir();atomic_json(job/'plan.json',plan);atomic_json(job/'profile.json',profile)
            jobs.append(job.relative_to(ROOT).as_posix())
        atomic_json(folder/'session.json',{'schema':'ournotes.card-session/1','jobs':jobs,
                    'studio_binding':binding,
                    'job_fingerprints':{j:{'plan':digest(ROOT/j/'plan.json'),'profile':digest(ROOT/j/'profile.json')} for j in jobs},
                    'page_profile':str(pagepath.relative_to(ROOT)),'page_profile_sha256':digest(pagepath)})
        print(folder,flush=True);return
    folder=args.session.resolve()
    if ROOT not in folder.parents:raise ValueError('Session outside project')
    binding=json.loads((folder/'session.json').read_text('utf-8')).get('studio_binding')
    config_sha=digest(args.config)
    if binding and config_sha!=binding['device_config_sha256']:
        raise ValueError('设备配置与确认时不一致，未连接模拟器')
    settings=load_settings(args.config)
    with editor_lock(ROOT,settings['address'],{'session':str(folder)}):
        if digest(args.config)!=config_sha:raise ValueError('取得编辑器锁时设备配置已改变')
        if args.command=='continue':
            permit=stop_signature(folder/'STOP')
            if args.stop_sha256 is not None and args.stop_sha256!=(permit or {}).get('sha256','absent'):
                raise RuntimeError('确认继续后 STOP 已改变，已保留新的暂停请求')
        profile=json.loads((ROOT/'data/editor-execution-profile.json').read_text(encoding='utf-8'))
        with EditorDevice(settings,profile['anchors']) as d:
            session=CardSession(d,folder,assets_for_plan)
            session.config_sha256=config_sha
            if args.command=='continue':state=session.continue_session(permit)
            elif args.command=='reconcile-saved':state=session.reconcile_saved_home()
            else:state=session.run(args.command=='resume',getattr(args,'recover_current',False))
            print(json.dumps({'status':state['status'],'saved_cards':len(state['saved']),'returned_to_card_page':True}),flush=True)

def cli():
    try:main()
    except (Exception,KeyboardInterrupt) as e:
        folder=Path(sys.argv[2]).resolve() if len(sys.argv)>2 and sys.argv[1] in ('run','resume','continue','reconcile-saved') else None
        print('STUDIO_FAILURE '+json.dumps(failure_detail(e,folder),ensure_ascii=False),flush=True)
        print(f'连续名片任务已停止：{e}',file=sys.stderr)
        sys.exit(130 if isinstance(e,KeyboardInterrupt) else 1)


if __name__=='__main__':cli()
