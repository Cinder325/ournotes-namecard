"""Prepare or execute an ordered offline collage layout with MaaFramework."""
import argparse,json,os,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from device import load_settings
from editor.plan import compile_layout,digest
from editor.executor import PlacementExecutor,atomic_json
from editor.device import EditorDevice
from editor.locks import editor_lock


def main():
    p=argparse.ArgumentParser(description='Offline namecard placement; never auto-saves a card')
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare',help='Validate and freeze a job; no device connection')
    prepare.add_argument('layout',type=Path);prepare.add_argument('--inventory',required=True,type=Path)
    prepare.add_argument('--name',required=True);prepare.add_argument('--max-layers',type=int)
    prepare.add_argument('--profile',type=Path,default=ROOT/'data/editor-execution-profile.json')
    for command in ('run','resume'):
        s=sub.add_parser(command);s.add_argument('job',type=Path);s.add_argument('--config',type=Path,required=True)
        if command=='resume':s.add_argument('--recover-current',action='store_true',help='Reconcile a stopped transform against its screenshot; never repeats adding a layer')
    args=p.parse_args()
    if args.command=='prepare':
        if not args.name.replace('_','').replace('-','').isalnum():p.error('Invalid job name')
        profile=json.loads(args.profile.read_text(encoding='utf-8'))
        plan,assets=compile_layout(ROOT,args.layout,args.inventory,profile,args.max_layers)
        if 'studio_job' in plan:raise ValueError('工作台布局请在原任务里确认并实装')
        folder=ROOT/'outputs/jobs'/args.name
        folder.mkdir(parents=True,exist_ok=False)
        atomic_json(folder/'plan.json',plan);atomic_json(folder/'profile.json',profile)
        from collage.render import Renderer,save_rgb
        save_rgb(folder/'planned_canvas.png',Renderer(assets,816,459).render(plan['layers']))
        print(json.dumps({'job':str(folder),'layers':len(plan['layers']),'account':plan['account_label'],
                          'device_accessed':False,'next':f'place_layout.py run "{folder}" --config profiles/local.json'},ensure_ascii=False),flush=True)
        return
    folder=args.job.resolve()
    if ROOT.resolve() not in folder.parents:raise ValueError('Execution job must remain inside this project')
    plan=json.loads((folder/'plan.json').read_text(encoding='utf-8'))
    profile=json.loads((folder/'profile.json').read_text(encoding='utf-8'))
    settings=load_settings(args.config)
    if settings['account_label']!=plan['account_label']:raise ValueError('Device account label differs from plan')
    for path,expected in [(plan['layout_file'],plan['layout_sha256']),(plan['inventory_file'],plan['inventory_sha256'])]:
        if digest(path)!=expected:raise ValueError('Layout or inventory changed; prepare a new job')
    for asset in plan['assets'].values():
        if digest(ROOT/asset['source'])!=asset['sha256']:raise ValueError('Original artwork changed since planning')
    with editor_lock(ROOT,settings['address'],{'job':str(folder)}):
        with EditorDevice(settings,profile['anchors']) as device:
            state=PlacementExecutor(device,plan,assets_for_plan(plan),profile,folder).run(args.command=='resume',getattr(args,'recover_current',False))
            print(json.dumps({'status':state['status'],'verified':len(state['completed']),'job':str(folder),'saved_to_game':False},ensure_ascii=False),flush=True)


def assets_for_plan(plan):
    from collage.assets import load_library
    capfile=ROOT/'data/material-capabilities.json'
    caps=json.loads(capfile.read_text(encoding='utf-8')) if capfile.exists() else {}
    assets,_=load_library(ROOT,plan['inventory_file'],plan['usage_rules']['table_policies'],caps.get('background_objects'))
    return assets


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('已停止；请查看任务目录里的截图和 state.json，再决定恢复。',file=sys.stderr);sys.exit(130)
    except Exception as exc:
        print(f'名片摆放已停止：{exc}',file=sys.stderr);sys.exit(1)
