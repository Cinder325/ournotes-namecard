"""R00: quality first within a hard cap; retain explicit legacy 95% receipts."""


def layer_floor(maximum):
    if type(maximum) is not int or not 1<=maximum<=200:raise ValueError('图层预算必须为1到200的整数')
    return (maximum*95+99)//100


def validate_budget(layers,maximum,minimum_ratio=0.):
    legacy_floor=layer_floor(maximum);actual=len(layers)
    if type(minimum_ratio) not in (int,float) or minimum_ratio not in (0.,.95):raise ValueError('Invalid budget minimum ratio')
    minimum=legacy_floor if minimum_ratio==.95 else 1
    if actual>maximum:raise ValueError(f'实际{actual}层超过预算{maximum}层')
    if actual<minimum:
        if minimum_ratio==.95:raise ValueError(f'仅找到{actual}层有效摆放，未达到历史预算{maximum}的95%下限（{minimum}层）')
        raise ValueError('没有有效图层，请调整图片或素材')
    policy={'maximum_layers':maximum,'minimum_layers':minimum,'minimum_layer_ratio':float(minimum_ratio),'actual_layers':actual}
    if minimum_ratio==0:policy.update(strategy='quality_first',preferred_layers=maximum)
    return policy


def check_declared_budget(layers,policy):
    if not isinstance(policy,dict):raise ValueError('Invalid layer budget declaration')
    if any(type(policy.get(k)) is not int for k in ('maximum_layers','minimum_layers','actual_layers')):raise ValueError('Invalid layer budget counts')
    maximum=policy.get('maximum_layers');expected=validate_budget(layers,maximum,policy.get('minimum_layer_ratio',.95))
    if any(policy.get(k)!=v for k,v in expected.items()):raise ValueError('布局的图层预算声明不一致')
    return expected
