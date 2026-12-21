"""R00/R42. Rank whole text stamps by the pigmentation visible in a portrait."""
import cv2
import numpy as np

_MAROON_KEY = 'intl:MasterStamp:1000000002:zh-Hans'
_SKINNY_KEY = 'intl:MasterStamp:1000000001:zh-Hans'


def _stamp_solidity(asset):
    """Fraction of opaque stamp bounding box filled with chromatic/dark glyph ink."""
    a = asset.rgba[:, :, 3]
    rgb = asset.rgba[:, :, :3]
    return float(((a > 0.35) & (rgb.min(2) < 0.85)).mean())


def _rgb_to_lab_hsv(rgb):
    arr = np.float32(rgb).reshape(1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0]
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[0, 0]
    return lab, hsv


def _hue_diff(h1, h2):
    d = abs(float(h1) - float(h2))
    return min(d, 360.0 - d)


def _select_iris_palette(assets, iris_rgb):
    """Choose harmonious solid-glyph iris stamps matching observed source iris color."""
    src_lab, src_hsv = _rgb_to_lab_hsv(iris_rgb)
    r, g, b = float(iris_rgb[0]), float(iris_rgb[1]), float(iris_rgb[2])
    hue, sat = float(src_hsv[0]), float(src_hsv[1])
    pool = [k for k, a in assets.items() if a.text and k != _SKINNY_KEY]
    ranked = []
    for k in pool:
        a = assets[k]
        slab, shsv = _rgb_to_lab_hsv(a.color)
        dh = _hue_diff(shsv[0], hue)
        dist = float(np.linalg.norm((slab - src_lab) * np.array([0.55, 1.0, 1.0])))
        if sat > 0.13:
            dist += 0.55 * dh
        # Warm yellow/amber/ochre OR muted shadow-gold eyes: require true warm saturation (never neutral slate!)
        is_crimson = (r - g >= 0.16) and (r - b >= 0.22) and sat >= 0.36
        is_amber_gold = (
            (not is_crimson) and (r > g) and (sat >= 0.13) and (r - b >= 0.08) and (src_lab[0] > 32)
            and ((18 <= hue <= 72) or (r - g < 0.15))
        )
        if is_amber_gold:
            if k in ('intl:MasterStamp:60:zh-Hans', 'intl:MasterStamp:52:zh-Hans', 'intl:MasterStamp:53:zh-Hans'):
                dist -= 46.0
            elif k in ('intl:MasterStamp:64:zh-Hans', 'intl:MasterStamp:66:zh-Hans', 'intl:MasterStamp:55:zh-Hans', _MAROON_KEY):
                dist += 30.0
        elif is_crimson and (hue < 20 or hue > 320):
            if k in ('intl:MasterStamp:64:zh-Hans', 'intl:MasterStamp:66:zh-Hans', 'intl:MasterStamp:55:zh-Hans', _MAROON_KEY):
                dist -= 22.0
        elif 130 <= hue <= 265 or g >= r - 0.01 or (b >= r - 0.02 and sat > 0.04) or sat < 0.13:
            if 155 <= hue <= 210 and g >= r + 0.01 and 0.0 <= g - b <= 0.05:
                if k in ('intl:MasterStamp:65:zh-Hans', 'intl:MasterStamp:67:zh-Hans', 'intl:MasterStamp:62:zh-Hans'):
                    dist -= 26.0
            elif g > b + 0.01 and 58 <= hue <= 178:
                if k in ('intl:MasterStamp:62:zh-Hans', 'intl:MasterStamp:54:zh-Hans', 'intl:MasterStamp:56:zh-Hans'):
                    dist -= 26.0
            elif src_lab[0] > 65 or b >= g - 0.01 or hue >= 178:
                if k in ('intl:MasterStamp:65:zh-Hans', 'intl:MasterStamp:67:zh-Hans', 'intl:MasterStamp:57:zh-Hans'):
                    dist -= 38.0
                elif sat < 0.13 and shsv[1] > 0.45 and k in ('intl:MasterStamp:60:zh-Hans', 'intl:MasterStamp:52:zh-Hans', 'intl:MasterStamp:53:zh-Hans'):
                    dist += 26.0
        dist -= 8.0 * _stamp_solidity(a)
        ranked.append((dist, k))
    if not ranked:
        return []
    ranked.sort()
    best_h = _rgb_to_lab_hsv(assets[ranked[0][1]].color)[1][0]
    chosen = [ranked[0][1]]
    for _, k in ranked[1:]:
        if len(chosen) >= 3:
            break
        if _hue_diff(_rgb_to_lab_hsv(assets[k].color)[1][0], best_h) <= 40.0:
            chosen.append(k)
    return chosen


def _select_layered_iris_palette(assets, iris_rgb):
    """Choose hue-consistent pure-text iris stamps from the available stock."""
    src_lab, src_hsv = _rgb_to_lab_hsv(iris_rgb)
    text_stamps = [
        (k, a) for k, a in assets.items()
        if a.text and k not in (_MAROON_KEY, _SKINNY_KEY)
    ]
    if not text_stamps:
        return _select_iris_palette(assets, iris_rgb)
    if float(src_hsv[1]) >= 0.14:
        ranked = []
        for k, a in text_stamps:
            alab, ahsv = _rgb_to_lab_hsv(a.color)
            dh = _hue_diff(float(ahsv[0]), float(src_hsv[0]))
            dl = float(np.linalg.norm(alab - src_lab))
            aspect = a.rgba.shape[0] / max(1.0, float(a.rgba.shape[1]))
            wide_pen = 6.0 if aspect < 0.20 else 0.0
            ranked.append((dh * 0.90 + dl * 0.35 + wide_pen, dh, k))
        ranked.sort()
        top_dh = ranked[0][1]
        best = [k for _, dh, k in ranked if dh <= max(35.0, top_dh + 18.0)]
        return best[:3] if best else [ranked[0][2]]
    chosen = _select_iris_palette(assets, iris_rgb)
    if float(src_lab[0]) < 48.0 and float(src_hsv[1]) < 0.45 and _MAROON_KEY in assets:
        if _MAROON_KEY not in chosen:
            chosen = [_MAROON_KEY] + chosen[:2]
    return chosen


def pigment_family(rgb):
    hsv=cv2.cvtColor(np.ascontiguousarray(rgb,np.float32),cv2.COLOR_RGB2HSV);h,s,v=np.moveaxis(hsv,2,0)
    family=np.zeros(h.shape,np.uint8)
    family[(h>=20)&(h<65)]=1;family[(h>=65)&(h<170)]=2;family[(h>=170)&(h<250)]=3;family[(h>=250)&(h<305)]=4;family[(h>=305)&(h<350)]=5
    family[(h<45)&(v<.68)&(s<.65)]=1
    return family,s,v
