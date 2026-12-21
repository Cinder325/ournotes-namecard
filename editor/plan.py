"""Validate and freeze an ordered execution plan without touching a device."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,math
from collage.assets import load_library,validate_stock
from collage.budget import check_declared_budget


MAX_CARDS=90


def check_card_count(count):
    if type(count) is not int or not 1<=count<=MAX_CARDS:
        raise ValueError(f'单次实装数量必须在 1～{MAX_CARDS} 张之间')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_batch_stock(plans):
    """Saved cards coexist, so limited materials are shared across all frames."""
    total={};capacity={}
    for plan in plans:
        for key,n in plan['stock_used'].items():
            bound=plan['assets'][key]['capacity']
            if key in capacity and capacity[key]!=bound:raise ValueError('Inconsistent inventory snapshots across cards')
            total[key]=total.get(key,0)+n;capacity[key]=bound
    for key,n in total.items():
        if capacity[key] is not None and n>capacity[key]:raise ValueError(f'Finite stock exceeded across cards: {key}')
    return total


def set_range(value):
    if (not isinstance(value,list) or len(value)!=2 or any(type(v) is not int for v in value)
            or not 1<=value[0]<=value[1]<=10):
        raise ValueError('请选择有效的 Set 范围，起止页必须在 1～10 之间且起页不大于末页')
    return list(value)


def studio_handoff(root, plans, session_name, pagepath, *, continuing=False):
    """A studio layout becomes a session only after its two UI confirmations."""
    check_card_count(len(plans))
    jobs=[p.get('studio_job') for p in plans]
    if not any(jobs):
        return None  # Standalone plans produced by the command-line planner.
    job=jobs[0]
    if (not isinstance(job,str) or len(set(jobs))!=1 or len(job)!=32
            or any(c not in '0123456789abcdef' for c in job)):
        raise ValueError('请从同一工作台预览选择名片')
    folder=root/'outputs/studio'/job
    state=json.loads((folder/'state.json').read_text('utf8'))
    approved=state.get('approval')
    allowed=('executing','interrupted','stopped','failed') if continuing else ('executing',)
    if (state.get('status') not in allowed or not approved or not state.get('execution_attempted')
            or state.get('execution_session')!='outputs/sessions/'+session_name
            or session_name!=f"studio_{job}_{state['revision']:03d}"+(f"_p{state['scan_attempt']}" if state.get("scan_attempt") else "")):
        raise ValueError('请先在工作台确认所选预览，再点击实装')
    path=folder/f"run_{state['revision']:03d}"/'manifest.json'
    sha=digest(path)
    if sha!=approved['manifest_sha256'] or sha!=state['manifest_sha256']:
        raise ValueError('预览已改变，请重新生成')
    manifest=json.loads(path.read_text('utf8'))
    indices=approved['indices']
    if (not isinstance(indices,list) or any(type(i) is not int or not 0<=i<len(manifest['frames']) for i in indices)
            or indices!=sorted(set(indices))):
        raise ValueError('已确认的画面编号或顺序无效')
    selected=[manifest['frames'][i] for i in indices]
    if (len(selected)!=len(plans) or pagepath!=(root/'data/card-session-profile.json').resolve()
            or digest(root/'data/editor-execution-profile.json')!=manifest['profile_sha256']):
        raise ValueError('名片数量或校准数据与确认时不一致')
    for plan,row in zip(plans,selected,strict=True):
        if (plan['layout_sha256']!=row['layout_sha256'] or plan['inventory_sha256']!=manifest['inventory_sha256']
                or ('layout' in row and (root/row['layout']).resolve()!=Path(plan['layout_file']).resolve())
                or plan['assets']!=row['validation']['assets'] or digest(folder/row['preview'])!=row['preview_sha256']):
            raise ValueError('布局、顺序、素材或选中预览已改变，停止准备')
    for p,value in manifest.get('supporting_files',{}).items():
        if digest(root/p)!=value:raise ValueError('请重新检查素材与名片页配置')
    binding={'manifest_sha256':sha,'device_config_sha256':manifest['device_config_sha256']}
    if 'sets' in approved:
        binding['sets']=set_range(approved['sets'])
        if (approved.get('device')!=manifest['device']
                or approved.get('profile')!=manifest['device']['file']):
            raise ValueError('实装目标与已确认的设备或数量不一致')
    return binding


def compile_layout(root,layout_path,inventory_path,profile,max_layers=None):
    root=Path(root);layout_path=Path(layout_path);inventory_path=Path(inventory_path)
    layout=json.loads(layout_path.read_text(encoding='utf-8'))
    if layout.get('schema')!='ournotes.collage-layout/1':raise ValueError('Unsupported layout schema')
    layers=deepcopy(layout.get('layers',[]))
    if not layers:raise ValueError('Layout has no layers')
    if layout.get('quality_review',{}).get('status')=='rejected':
        raise ValueError('Offline quality review rejected this candidate; retain it for diagnosis only')
    canvas=layout.get('canvas',{})
    if not canvas.get('height') or abs(float(canvas.get('width',0))/canvas['height']-16/9)>.005:
        raise ValueError('Layout must use the verified 16:9 canvas')
    limit=min(int(profile['layer_limit']),int(max_layers or profile['layer_limit']))
    if not 1<=len(layers)<=limit:raise ValueError(f'Layout has {len(layers)} layers; verified editor limit is {limit}. Replan with fewer layers.')
    if 'budget_policy' in layout:
        policy=check_declared_budget(layers,layout['budget_policy'])
        if policy['maximum_layers']>limit:raise ValueError('Layout budget exceeds the allowed execution limit')
    if len({p['uid'] for p in layers})!=len(layers):raise ValueError('Duplicate layer UIDs')
    z=[p.get('z',i) for i,p in enumerate(layers)]
    if any(isinstance(n,bool) or not isinstance(n,(int,float)) or not math.isfinite(n) for n in z) or any(a>=b for a,b in zip(z,z[1:])):
        raise ValueError('Layers must already be in unique bottom-to-top z order')
    if any(report.get('candidate_status')=='rejected_by_guardrails' for report in (
        layout.get('focal_repair',{}).get('report',{}).get('quality_guardrails',{}),
        layout.get('metrics',{}).get('focus_refinement',{}).get('quality_guardrails',{}))):
        raise ValueError('The focal repair was rejected; select an accepted base layout')
    rules=json.loads((root/'profiles/usage.example.json').read_text(encoding='utf-8'))
    capfile=root/'data/material-capabilities.json'
    caps=json.loads(capfile.read_text(encoding='utf-8')) if capfile.exists() else {}
    # Validate the current inventory on every compile, but decode only the
    # original artwork referenced by this frame.
    assets,scope=load_library(root,inventory_path,rules['table_policies'],caps.get('background_objects'),
                              keys={layer['asset_key'] for layer in layers})
    if scope['account_label']!=layout['account_label']:raise ValueError('Layout and inventory account differ')
    uses=validate_stock(layers,assets)
    if any(abs(float(x)-1)>1e-6 for x in layout['canvas'].get('background_rgb',[1,1,1])):
        raise ValueError('Only the verified white editor base is currently supported')
    for layer in layers:
        if any(isinstance(layer.get(k),bool) or not isinstance(layer.get(k),(float,int)) or not math.isfinite(layer[k]) for k in ('x','y','width','angle')):
            raise ValueError('Nonfinite or invalid layer geometry')
        if not 0<=layer['x']<=1 or not 0<=layer['y']<=1 or not .001<=layer['width']<=1:
            raise ValueError('Layer position or width out of bounds')
        bound=profile.get('measured_size_bounds',{}).get(layer['asset_key'])
        if bound and layer['width']<bound['minimum_width']:
            raise ValueError(f'Layer smaller than measured game limit: {layer["uid"]}, {layer["asset_key"]}')
        if assets[layer['asset_key']].kind not in profile.get('supported_kinds',['stamp']):
            raise ValueError(f'Uncalibrated material type: {assets[layer["asset_key"]].kind}')
        if assets[layer['asset_key']].kind=='background' and layer['asset_key'] not in profile.get('verified_background_keys',[]):
            raise ValueError('Background identity has not passed actual placement calibration')
    catalog=json.loads((root/'data/catalog.json').read_text(encoding='utf-8'))
    metadata={a['asset_key']:a for a in catalog['assets']}
    if 'budget_policy' in layout:
        from collage.render import Renderer
        visible=Renderer(assets,816,459).visibility(layers)
        if any(row['visible_fraction']<=1e-8 for row in visible):raise ValueError('Fully hidden layers cannot count toward the 95% budget floor')
    return {'schema':'ournotes.execution-plan/1','layout_file':str(layout_path.resolve()),'layout_sha256':digest(layout_path),
            'inventory_file':str(inventory_path.resolve()),'inventory_sha256':digest(inventory_path),
            'account_label':layout['account_label'],'canvas':profile['canvas'],'layer_limit':int(profile['layer_limit']),
            'layers':layers,'stock_used':uses,'usage_rules':rules,'execution_budget':limit,
            'assets':{key:{'source':assets[key].source,'sha256':digest(root/assets[key].source),
                           'category':metadata[key].get('category'),'kind':assets[key].kind,
                           'capacity':assets[key].capacity,'name':assets[key].name} for key in uses},
            **({'studio_job':layout['studio_job']} if 'studio_job' in layout else {}),
            'no_automatic_save':True},assets
